/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The transfer layer (gprs/device/transfer.hpp): staged and locked.
// What the locked mode rests on, measured on one node (results/hybrid/step7/transfers):
// - cudaHostRegister and cudaHostUnregister do not run side by side, and a kernel launch or a
//   copy of another thread waits for the one that is running. So the calling thread locks a
//   unit of an array itself, right before it issues the copy of that unit, while the copy of
//   the unit before is on its way; and the unlocking runs on a helper when the results have
//   arrived and the caller is in host work.
// - One copy must lie inside one locked range: a download is cut at the borders of the units.
// - A write into a page that does not exist creates it faster on several threads than
//   MADV_POPULATE_WRITE does.

#include "runtime.hpp"

#include <gprs/assert.hpp>
#include <gprs/device/transfer.hpp>
#include <gprs/memory.hpp>
#include <gprs/trace.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#include <unistd.h>

namespace gprs {
namespace device {

namespace {

constexpr size_t mib         = (size_t)1 << 20;
constexpr size_t page_bytes  = 4096;
constexpr size_t piece_bytes = 4 * mib;   // one staging block, and one piece of an upload
constexpr size_t chunk_bytes = 64 * mib;  // one unit of page creation and of locking
// The first array of this size makes the staging ring; with a ring, arrays from staged_from
// on go through it. Below, an upload is the driver's.
constexpr size_t ring_from   = 32 * mib;
constexpr size_t staged_from = 1 * mib;
// A block that the host writes gets its pages from the helpers from this size on: below it
// the threads cost more than the pages (the 240: a state block of 4 to 16 MiB lost 0.5 ms).
constexpr size_t block_from = 16 * mib;

// queued: a helper makes its pages; pages: they exist; locked; failed: the runtime refused
// the lock, and the unit is pageable; done: unlocked, or left as it was at a release.
enum class chunk_state_t : uint8_t { queued, pages, locked, failed, done };

struct chunk_t {
  char* begin;
  size_t bytes;
  chunk_state_t state;
};

// One write per page that changes no byte, so that the page exists afterwards: a compare and
// swap of the byte with itself. The owner of the array may write it meanwhile. With `stop`
// the loop looks at it once per huge page and ends early when it is set; `delay` is
// state_options_t::transfer_page_delay. Returns the bytes whose pages it made.
size_t create_pages_in_place(char* begin,
                             size_t bytes,
                             const std::atomic<bool>* stop = nullptr,
                             int32_t delay                 = 0)
{
  size_t done = 0;
  while (done < bytes) {
    if (delay > 0) { usleep(delay); }
    if (stop != nullptr && stop->load(std::memory_order_relaxed)) { break; }
    size_t step = std::min(bytes - done, huge_page_bytes);
    for (char* p = begin + done; p < begin + done + step; p += page_bytes) {
      char seen = 0;
      __atomic_compare_exchange_n(p, &seen, seen, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    }
    done += step;
  }
  return done;
}

// A unit of make_pages(): [begin, begin + n) of a block of the library. No unit: begin null.
struct unit_t {
  char* begin = nullptr;
  size_t n    = 0;
};

class link_t final : public transfer_t, public unmap_watcher_t {
 public:
  link_t(void* stream, int device) : main_((cudaStream_t)stream), device_(device)
  {
    add_unmap_watcher(*this);
  }

  ~link_t() override
  {
    transfer_report_t unused;
    finish(unused);
    remove_unmap_watcher(*this);
  }

  void begin(const state_options_t& options) override
  {
    if (active_) { return; }
    // automatic: shared where it is built and the device shares the memory of the host.
    mode_ =
      options.transfer == transfer_mode_t::automatic ? transfer_mode_t::locked : options.transfer;
    if (!transfer_mode_built(mode_)) {
      fprintf(stderr, "gprs device: the transfer mode shared is not built\n");
      abort();
    }
    unsigned machine = std::thread::hardware_concurrency();
    threads_     = std::max(1, std::min(options.transfer_threads, (int32_t)std::max(1u, machine)));
    huge_        = options.huge_pages;
    page_delay_  = options.transfer_page_delay;
    parts_       = mode_ == transfer_mode_t::locked ? options.transfer_parts : 0;
    report_      = transfer_report_t();
    report_.mode = mode_;
    active_      = true;
    trace::event(trace::call_begun, (void*)(uintptr_t)mode_, (size_t)threads_);
  }

  transfer_mode_t mode() const override { return active_ ? mode_ : transfer_mode_t::staged; }

  void finish(transfer_report_t& report) override
  {
    if (!active_) { return; }
    clock_type::time_point begin = clock_type::now();
    trace::event(trace::call_ending, nullptr, (size_t)started_);
    if (started_) {
      {
        std::unique_lock<std::mutex> lock(m_);
        releasing_ = true;
        queue_unlock();
        done_cv_.wait(lock, [&] {
          return making_ == 0 && touching_ == 0 && locked_ == 0 && !unlocking_ &&
                 uploads_pending_ == 0 && tickets_pending_ == 0 && urgent_.empty() &&
                 later_.empty() && units_.empty();
        });
        stop_ = true;
        work_cv_.notify_all();
      }
      for (std::thread& helper : helpers_) {
        helper.join();
      }
      helpers_.clear();
      for (cudaStream_t stream : up_) {
        GPRS_CUDA_CHECK(cudaStreamSynchronize(stream));
        GPRS_CUDA_CHECK(cudaStreamDestroy(stream));
      }
      up_.clear();
      GPRS_CUDA_CHECK(cudaStreamSynchronize(down_));
      GPRS_CUDA_CHECK(cudaStreamDestroy(down_));
      GPRS_CUDA_CHECK(cudaEventDestroy(final_));
      if (ring_ != nullptr) {
        GPRS_CUDA_CHECK(cudaHostUnregister(ring_));
        trace::event(trace::ring_freed, ring_, ring_bytes_);
        ring_memory().deallocate(ring_, ring_bytes_);
        ring_ = nullptr;
      }
      chunks_.clear();
      by_begin_.clear();
      tickets_.clear();
      started_     = false;
      releasing_   = false;
      stop_        = false;
      ring_failed_ = false;
    }
    report_.seconds_finish = seconds_since(begin);
    report                 = report_;
    active_                = false;
    trace::event(trace::call_ended, nullptr, 0);
  }

  bool same_memory() const override { return false; }

  void upload(void* block, const void* host, size_t bytes) override
  {
    if (bytes == 0) { return; }
    clock_type::time_point begin = clock_type::now();
    report_.bytes_up += (int64_t)bytes;
    bool ring = active_ && (parts_ & transfer_part::ring);
    if (ring && ring_ == nullptr && !ring_failed_ && bytes >= ring_from) { make_ring(); }
    if (ring && ring_ != nullptr && bytes >= staged_from) {
      std::lock_guard<std::mutex> lock(m_);
      for (size_t at = 0; at < bytes; at += piece_bytes) {
        size_t n         = std::min(piece_bytes, bytes - at);
        char* to         = (char*)block + at;
        const char* from = (const char*)host + at;
        urgent_.push_back([this, to, from, n](int worker) { stage(worker, to, from, n); });
        ++uploads_pending_;
      }
      report_.bytes_up_staged += (int64_t)bytes;
      work_cv_.notify_all();
    } else {
      GPRS_CUDA_CHECK(cudaMemcpyAsync(block, host, bytes, cudaMemcpyHostToDevice, main_));
    }
    report_.seconds_up += seconds_since(begin);
  }

  void wait_uploads() override
  {
    if (!started_) { return; }
    clock_type::time_point begin = clock_type::now();
    {
      std::unique_lock<std::mutex> lock(m_);
      done_cv_.wait(lock, [&] { return uploads_pending_ == 0; });
    }
    for (cudaStream_t stream : up_) {
      GPRS_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    report_.seconds_up += seconds_since(begin);
  }

  void expect(void* host, size_t bytes, bool touched) override
  {
    if (!active_ || !(parts_ & transfer_part::expect) || bytes < transfer_large_bytes) { return; }
    trace::event(trace::array_expected, host, bytes);
    start_helpers();
    uintptr_t first = ((uintptr_t)host + page_bytes - 1) / page_bytes * page_bytes;
    uintptr_t last  = ((uintptr_t)host + bytes) / page_bytes * page_bytes;
    std::lock_guard<std::mutex> lock(m_);
    if (releasing_) { return; }
    for (uintptr_t at = first; at < last; at += chunk_bytes) {
      size_t n  = std::min(chunk_bytes, (size_t)(last - at));
      int index = (int)chunks_.size();
      gprs_assert(!overlaps(at, n));
      chunks_.push_back({(char*)at, n, touched ? chunk_state_t::pages : chunk_state_t::queued});
      by_begin_[at] = index;
      if (!touched) {
        ++making_;
        later_.push_back([this, index, at, n](int) { make_pages(index, (char*)at, n); });
      }
    }
    work_cv_.notify_all();
  }

  void make_pages(void* host, size_t bytes) override
  {
    if (!active_ || !(parts_ & transfer_part::block) || bytes < block_from) { return; }
    trace::event(trace::pages_asked, host, bytes);
    start_helpers();
    uintptr_t first = ((uintptr_t)host + page_bytes - 1) / page_bytes * page_bytes;
    uintptr_t last  = ((uintptr_t)host + bytes) / page_bytes * page_bytes;
    std::lock_guard<std::mutex> lock(m_);
    for (uintptr_t at = first; at < last; at += chunk_bytes) {
      ++touching_;
      units_.push_back({(char*)at, std::min(chunk_bytes, (size_t)(last - at))});
    }
    work_cv_.notify_all();
  }

  // The resource is about to return [base, base + bytes) to the system: the units of
  // make_pages() in it that wait are dropped, and those that a helper has end at their next
  // huge page. The caller of make_pages() promised that the block stays; this holds the
  // promise for it, and reports who broke it.
  void before_unmap(void* base, size_t bytes) noexcept override
  {
    std::unique_lock<std::mutex> lock(m_);
    if (touching_ == 0) { return; }
    char* low  = (char*)base;
    char* high = low + bytes;
    auto meets = [&](const unit_t& u) {
      return u.begin != nullptr && u.begin < high && u.begin + u.n > low;
    };
    int64_t cut = 0;
    for (auto unit = units_.begin(); unit != units_.end();) {
      if (meets(*unit)) {
        unit = units_.erase(unit);
        ++cut;
      } else {
        ++unit;
      }
    }
    touching_ -= cut;
    cut += std::count_if(running_.begin(), running_.end(), meets);
    if (cut == 0) { return; }
    report_.units_cut += cut;
    ++stoppers_;
    stop_units_.store(true);
    done_cv_.wait(lock, [&] { return std::none_of(running_.begin(), running_.end(), meets); });
    if (--stoppers_ == 0) { stop_units_.store(false); }
    done_cv_.notify_all();
    lock.unlock();
    trace::event(trace::units_cut, base, (size_t)cut);
#if defined(GPRS_ASSERT) && GPRS_ASSERT
    bool always = true;
#else
    bool always = false;
#endif
    trace::write_backtrace(
      "gprs device: a block was unmapped while helpers made its pages; the unmapping call", always);
  }

  void fetch(void* host, const void* device, size_t bytes) override
  {
    if (bytes == 0) { return; }
    clock_type::time_point begin = clock_type::now();
    report_.bytes_down += (int64_t)bytes;
    if (!started_) {
      GPRS_CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, main_));
      report_.seconds_down += seconds_since(begin);
      return;
    }
    // The copies run on a stream of their own, behind what the stream of the context holds
    // now, so that kernels launched after this call run beside them.
    cudaStream_t stream = (parts_ & transfer_part::stream) ? down_ : main_;
    if (stream == down_) {
      GPRS_CUDA_CHECK(cudaEventRecord(final_, main_));
      GPRS_CUDA_CHECK(cudaStreamWaitEvent(down_, final_, 0));
    }
    char* at         = (char*)host;
    char* end        = at + bytes;
    const char* from = (const char*)device;
    auto copy        = [&](char* to, size_t n) {
      GPRS_CUDA_CHECK(
        cudaMemcpyAsync(to, from + (to - (char*)host), n, cudaMemcpyDeviceToHost, stream));
    };
    double waited = 0., locking = 0.;
    std::unique_lock<std::mutex> lock(m_);
    auto next = by_begin_.upper_bound((uintptr_t)at);
    if (next != by_begin_.begin()) {
      auto before      = std::prev(next);
      const chunk_t& c = chunks_[before->second];
      if (c.begin + c.bytes > at) { next = before; }
    }
    // One copy lies inside one locked range or outside all of them. A unit is locked here,
    // while the copy of the unit before it is on its way.
    while (at < end && next != by_begin_.end() && (char*)next->first < end) {
      int index     = next->second;
      chunk_t chunk = chunks_[index];
      if (chunk.begin > at) {
        lock.unlock();
        copy(at, chunk.begin - at);
        lock.lock();
        at = chunk.begin;
      }
      clock_type::time_point wait_begin = clock_type::now();
      done_cv_.wait(lock, [&] { return chunks_[index].state != chunk_state_t::queued; });
      waited += seconds_since(wait_begin);
      bool locked  = chunks_[index].state == chunk_state_t::locked;
      bool to_lock = chunks_[index].state == chunk_state_t::pages && !releasing_;
      lock.unlock();
      if (to_lock) {
        clock_type::time_point lock_begin = clock_type::now();
        locked = cudaHostRegister(chunk.begin, chunk.bytes, cudaHostRegisterDefault) == cudaSuccess;
        if (!locked) { cudaGetLastError(); }
        trace::event(trace::unit_locked, chunk.begin, locked ? chunk.bytes : 0);
        locking += seconds_since(lock_begin);
        std::lock_guard<std::mutex> state(m_);
        chunks_[index].state = locked ? chunk_state_t::locked : chunk_state_t::failed;
        if (locked) {
          ++locked_;
          report_.bytes_locked += (int64_t)chunk.bytes;
        }
      }
      char* to = std::min(end, chunk.begin + chunk.bytes);
      copy(at, to - at);
      if (locked) { report_.bytes_down_locked += (int64_t)(to - at); }
      at = to;
      lock.lock();
      ++next;
    }
    lock.unlock();
    if (at < end) { copy(at, end - at); }
    report_.seconds_wait += waited;
    report_.seconds_lock += locking;
    report_.seconds_down += seconds_since(begin);
  }

  void wait_results() override
  {
    clock_type::time_point begin = clock_type::now();
    if (started_) { GPRS_CUDA_CHECK(cudaStreamSynchronize(down_)); }
    GPRS_CUDA_CHECK(cudaStreamSynchronize(main_));
    report_.seconds_down += seconds_since(begin);
  }

  void read(void* host, const void* device, size_t bytes) override
  {
    GPRS_CUDA_CHECK(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
  }

  void release_locks(bool wait) override
  {
    if (!started_) { return; }
    trace::event(trace::locks_released, nullptr, (size_t)wait);
    std::unique_lock<std::mutex> lock(m_);
    releasing_ = true;
    queue_unlock();
    if (!wait) { return; }
    // No unit of make_pages() goes on: those that wait are dropped, the others end early.
    touching_ -= (int64_t)units_.size();
    units_.clear();
    ++stoppers_;
    stop_units_.store(true);
    done_cv_.wait(lock,
                  [&] { return making_ == 0 && touching_ == 0 && locked_ == 0 && !unlocking_; });
    if (--stoppers_ == 0) { stop_units_.store(false); }
    // The arrays may be freed now, and their addresses may come again.
    chunks_.clear();
    by_begin_.clear();
    releasing_ = false;
  }

  bool helps() const override { return active_ && (parts_ & transfer_part::early); }

  int hand_over(std::function<void()> work) override
  {
    if (!helps()) {
      work();
      return -1;
    }
    start_helpers();
    std::lock_guard<std::mutex> lock(m_);
    int ticket = (int)tickets_.size();
    tickets_.push_back(0);
    ++tickets_pending_;
    later_.push_back([this, ticket, work = std::move(work)](int) {
      clock_type::time_point begin = clock_type::now();
      work();
      std::lock_guard<std::mutex> done(m_);
      report_.seconds_work += seconds_since(begin);
      tickets_[ticket] = 1;
      --tickets_pending_;
      done_cv_.notify_all();
    });
    work_cv_.notify_one();
    return ticket;
  }

  void wait_for(int ticket) override
  {
    if (ticket < 0) { return; }
    clock_type::time_point begin = clock_type::now();
    std::unique_lock<std::mutex> lock(m_);
    done_cv_.wait(lock, [&] { return tickets_[ticket] != 0; });
    report_.seconds_wait += seconds_since(begin);
  }

 private:
  memory_resource_t& ring_memory() { return huge_ ? huge_page_host_memory() : plain_host_memory(); }

  // The pages of [begin, begin + n), which starts on a page, outside the chunks: a chunk has
  // its own task, and no helper writes into a chunk whose copy may be on its way. Ends early
  // when the units are stopped. Returns the bytes whose pages it made.
  size_t create_pages_between(char* begin, size_t n)
  {
    std::vector<std::pair<char*, char*>> taken;
    {
      std::lock_guard<std::mutex> lock(m_);
      for (const chunk_t& c : chunks_) {
        if (c.begin < begin + n && c.begin + c.bytes > begin) {
          taken.push_back({c.begin, c.begin + c.bytes});
        }
      }
    }
    std::sort(taken.begin(), taken.end());
    char* at    = begin;
    size_t made = 0;
    for (const std::pair<char*, char*>& chunk : taken) {
      if (chunk.first > at) {
        made += create_pages_in_place(at, chunk.first - at, &stop_units_, page_delay_);
      }
      at = std::max(at, chunk.second);
    }
    if (at < begin + n) {
      made += create_pages_in_place(at, begin + n - at, &stop_units_, page_delay_);
    }
    return made;
  }

  // Under the mutex: whether [at, at + n) meets a chunk.
  bool overlaps(uintptr_t at, size_t n) const
  {
    auto next = by_begin_.lower_bound(at);
    if (next != by_begin_.end() && next->first < at + n) { return true; }
    if (next == by_begin_.begin()) { return false; }
    const chunk_t& before = chunks_[std::prev(next)->second];
    return (uintptr_t)before.begin + before.bytes > at;
  }

  // The helper threads and the streams of the layer: at the first large array of a call.
  void start_helpers()
  {
    if (started_) { return; }
    clock_type::time_point begin = clock_type::now();
    up_.resize(threads_);
    for (cudaStream_t& stream : up_) {
      GPRS_CUDA_CHECK(cudaStreamCreate(&stream));
    }
    GPRS_CUDA_CHECK(cudaStreamCreate(&down_));
    GPRS_CUDA_CHECK(cudaEventCreateWithFlags(&final_, cudaEventDisableTiming));
    turn_.assign(threads_, 0);
    running_.assign(threads_, unit_t());
    for (int worker = 0; worker < threads_; ++worker) {
      helpers_.emplace_back([this, worker] { helper(worker); });
    }
    started_        = true;
    report_.threads = threads_;
    report_.seconds_setup += seconds_since(begin);
  }

  // Two blocks per helper: one is filled while the other one is on its way. The helpers make
  // the pages, then the ring is locked once.
  void make_ring()
  {
    start_helpers();
    clock_type::time_point begin = clock_type::now();
    ring_bytes_                  = 2 * piece_bytes * (size_t)threads_;
    ring_                        = (char*)ring_memory().allocate(ring_bytes_);
    if (ring_ != nullptr) {
      std::unique_lock<std::mutex> lock(m_);
      int pending = threads_;
      for (int k = 0; k < threads_; ++k) {
        urgent_.push_back([this, k, &pending](int) {
          create_pages_in_place(ring_ + 2 * piece_bytes * (size_t)k, 2 * piece_bytes);
          std::lock_guard<std::mutex> done(m_);
          if (--pending == 0) { done_cv_.notify_all(); }
        });
      }
      work_cv_.notify_all();
      done_cv_.wait(lock, [&] { return pending == 0; });
      lock.unlock();
      if (cudaHostRegister(ring_, ring_bytes_, cudaHostRegisterDefault) != cudaSuccess) {
        cudaGetLastError();
        ring_memory().deallocate(ring_, ring_bytes_);
        ring_ = nullptr;
      }
    }
    ring_failed_ = ring_ == nullptr;
    trace::event(trace::ring_made, ring_, ring_bytes_);
    if (ring_ != nullptr) { report_.bytes_locked += (int64_t)ring_bytes_; }
    report_.seconds_setup += seconds_since(begin);
  }

  void stage(int worker, char* to, const char* from, size_t n)
  {
    clock_type::time_point begin = clock_type::now();
    char* block                  = ring_ + (2 * (size_t)worker + turn_[worker]) * piece_bytes;
    memcpy(block, from, n);
    // The piece before this one has left the other block, which the next piece fills.
    GPRS_CUDA_CHECK(cudaStreamSynchronize(up_[worker]));
    GPRS_CUDA_CHECK(cudaMemcpyAsync(to, block, n, cudaMemcpyHostToDevice, up_[worker]));
    turn_[worker] ^= 1;
    std::lock_guard<std::mutex> lock(m_);
    report_.seconds_stage += seconds_since(begin);
    if (--uploads_pending_ == 0) { done_cv_.notify_all(); }
  }

  void make_pages(int index, char* begin, size_t bytes)
  {
    clock_type::time_point start = clock_type::now();
    bool skip;
    {
      std::lock_guard<std::mutex> lock(m_);
      skip = releasing_;
    }
    if (!skip) { create_pages_in_place(begin, bytes); }
    std::lock_guard<std::mutex> lock(m_);
    if (!skip) {
      report_.seconds_pages += seconds_since(start);
      report_.bytes_prepared += (int64_t)bytes;
    }
    chunks_[index].state = skip ? chunk_state_t::done : chunk_state_t::pages;
    --making_;
    done_cv_.notify_all();
  }

  // Under the mutex: a helper unlocks what is locked, once.
  void queue_unlock()
  {
    if (unlocking_ || locked_ == 0) { return; }
    unlocking_ = true;
    later_.push_back([this](int) { unlock_all(); });
    work_cv_.notify_one();
  }

  void unlock_all()
  {
    std::unique_lock<std::mutex> lock(m_);
    for (size_t index = 0; index < chunks_.size(); ++index) {
      if (chunks_[index].state != chunk_state_t::locked) { continue; }
      char* begin = chunks_[index].begin;
      lock.unlock();
      clock_type::time_point start = clock_type::now();
      GPRS_CUDA_CHECK(cudaHostUnregister(begin));
      trace::event(trace::unit_unlocked, begin, 0);
      double seconds = seconds_since(start);
      lock.lock();
      report_.seconds_unlock += seconds;
      chunks_[index].state = chunk_state_t::done;
      --locked_;
    }
    unlocking_ = false;
    done_cv_.notify_all();
  }

  void helper(int worker)
  {
    GPRS_CUDA_CHECK(cudaSetDevice(device_));
    std::unique_lock<std::mutex> lock(m_);
    for (;;) {
      work_cv_.wait(
        lock, [&] { return stop_ || !urgent_.empty() || !later_.empty() || !units_.empty(); });
      if (!urgent_.empty() || !later_.empty()) {
        std::deque<std::function<void(int)>>& queue = !urgent_.empty() ? urgent_ : later_;
        std::function<void(int)> task               = std::move(queue.front());
        queue.pop_front();
        lock.unlock();
        task(worker);
        lock.lock();
      } else if (!units_.empty()) {
        // The pages of make_pages(): when nothing else waits.
        unit_t unit = units_.front();
        units_.pop_front();
        running_[worker] = unit;
        lock.unlock();
        clock_type::time_point start = clock_type::now();
        trace::event(trace::unit_begun, unit.begin, unit.n);
        size_t made = create_pages_between(unit.begin, unit.n);
        trace::event(trace::unit_ended, unit.begin, made);
        double seconds = seconds_since(start);
        lock.lock();
        report_.seconds_pages += seconds;
        report_.bytes_prepared += (int64_t)made;
        running_[worker] = unit_t();
        --touching_;
      } else {
        break;
      }
      done_cv_.notify_all();
    }
  }

  cudaStream_t main_;
  int device_;
  bool active_          = false;
  transfer_mode_t mode_ = transfer_mode_t::staged;
  int threads_          = 1;
  bool huge_            = false;
  int32_t page_delay_   = 0;
  uint32_t parts_       = 0;
  transfer_report_t report_;

  // The helpers of a call.
  bool started_ = false;
  std::vector<std::thread> helpers_;
  std::vector<cudaStream_t> up_;  // one per helper, for its staged pieces
  cudaStream_t down_ = nullptr;
  cudaEvent_t final_ = nullptr;
  char* ring_        = nullptr;
  size_t ring_bytes_ = 0;
  bool ring_failed_  = false;
  std::vector<int> turn_;  // per helper: which of its two blocks comes next

  std::mutex m_;
  std::condition_variable work_cv_;              // the helpers: a task came
  std::condition_variable done_cv_;              // the calling thread: something ended
  std::deque<std::function<void(int)>> urgent_;  // pieces of uploads
  std::deque<std::function<void(int)>> later_;   // pages, handed-over work, the unlocking
  std::deque<unit_t> units_;     // the pages of make_pages(): when nothing else waits
  std::vector<unit_t> running_;  // per helper: the unit it has
  int64_t uploads_pending_ = 0;
  std::deque<chunk_t> chunks_;
  std::map<uintptr_t, int> by_begin_;
  int64_t making_   = 0;  // chunks whose pages a helper still makes
  int64_t touching_ = 0;  // units of make_pages() that wait or that a helper has
  // Set while a release or an unmap waits for the units: a helper ends its unit early.
  std::atomic<bool> stop_units_{false};
  int stoppers_   = 0;
  int64_t locked_ = 0;
  bool unlocking_ = false;
  bool releasing_ = false;
  bool stop_      = false;
  std::vector<char> tickets_;
  int64_t tickets_pending_ = 0;
};

}  // namespace

bool transfer_mode_built(transfer_mode_t mode) { return mode != transfer_mode_t::shared; }

transfer_t* new_transfer(void* stream, int device) { return new link_t(stream, device); }

}  // namespace device
}  // namespace gprs
