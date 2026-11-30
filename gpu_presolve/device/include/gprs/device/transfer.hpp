/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The transfer layer: the one place where an array crosses between host and device memory.
// The device phase, the state build and the filter download ask it for the device view of a
// host array and for the host view of a device result, and never copy themselves. How the
// bytes cross is the mode of the call (state_options_t::transfer, gprs/presolve.hpp):
//   staged  pageable host arrays; the driver copies through its own buffer. The form before
//           the layer, the fallback, and the reference for equal results.
//   locked  for a discrete GPU. Uploads: helper threads copy pieces of the caller's array into
//           a small ring of page-locked blocks, and every filled block goes out at the rate
//           of the link while the next one is filled. Downloads: the pages of the host array
//           are created by helper threads as early as the caller knows the array (expect);
//           the calling thread page-locks the array in place, unit by unit, right before it
//           issues the copy of each unit on a stream of its own (fetch), so that a lock
//           overlaps the copy of the unit before it and holds up no kernel launch; a helper
//           unlocks beside the host's work (release_locks). Arrays below a few MiB cross as
//           in staged, and the threads and the ring exist only in a call that has a large
//           array.
//   shared  host and device read one memory (coherent memory over NVLink-C2C, one physical
//           memory): the device view of a host array is the array, and a device result that
//           was written through the view of a host array (image_memory_t::attach) is in place.
//           Not built: begin() ends the process with a message. It plugs in as a third
//           implementation of this interface with same_memory() true, upload() and expect()
//           empty and fetch() a host copy for a result that is not in place.
// Nothing of a call is held before begin() or after finish(): threads, streams, staging blocks
// and locks are made and given back inside the call. No result depends on the mode or on the
// number of helper threads.

#pragma once

#include <gprs/presolve.hpp>

#include <cstddef>
#include <functional>

namespace gprs {
namespace device {

// Arrays from this size on are worth a helper thread (expect, hand_over): below it an array
// crosses as in staged, and a caller sizes it itself.
constexpr size_t transfer_large_bytes = (size_t)4 << 20;

class transfer_t {
 public:
  virtual ~transfer_t() = default;

  // Starts the layer for one presolve call with the mode, the helper threads and the huge
  // pages of `options`; nothing when the call has started it already.
  virtual void begin(const state_options_t& options) = 0;
  // staged or locked for a call that began; staged outside a call.
  virtual transfer_mode_t mode() const = 0;
  // Ends the layer for the call: every helper has ended, nothing is locked, the staging
  // blocks are gone. `report` gets the counters of the call. Nothing without begin().
  virtual void finish(transfer_report_t& report) = 0;

  // ---- A host array as the device sees it ----
  // True where the device reads host memory: the device view of a host array is the array.
  virtual bool same_memory() const = 0;
  // Fills the device block `block` with the host array; device_view() below is the call for
  // users. The array must stay as it is until wait_uploads() returns.
  virtual void upload(void* block, const void* host, size_t bytes) = 0;
  // Every upload so far is on the device.
  virtual void wait_uploads() = 0;

  // ---- A device result as the host sees it ----
  // The host array [host, host + bytes) will take a device result: its pages are made
  // beside the call, as early as the caller knows the array, and fetch() locks it. `touched`:
  // the pages exist. The array stays allocated until release_locks(true) or finish(). May be
  // called by a helper (hand_over). Optional: fetch() works without it.
  virtual void expect(void* host, size_t bytes, bool touched = false) = 0;
  // A block of the library that the host is about to write (the block of the state): its
  // pages are made beside the call, without a change of a byte, and nothing is locked. The
  // block stays mapped until release_locks(true) or finish().
  virtual void make_pages(void* host, size_t bytes) = 0;
  // The bytes of the device result [device, device + bytes) arrive in the host array; they
  // are there when wait_results() returns. Ordered behind everything that was launched on
  // the stream of the context before the call.
  virtual void fetch(void* host, const void* device, size_t bytes) = 0;
  virtual void wait_results()                                      = 0;
  // A few cells of the device, at once (a status word, a counter): behind everything that was
  // launched before.
  virtual void read(void* host, const void* device, size_t bytes) = 0;
  // The results of the call have arrived: what expect() locked is unlocked, beside the call,
  // or before the function returns with `wait` (for arrays that are freed next).
  virtual void release_locks(bool wait) = 0;

  // ---- Helper threads ----
  // True when helper threads take work (locked): a caller then hands the sizing of a large
  // result array over as early as it knows a bound of its size.
  virtual bool helps() const = 0;
  // Runs `work` on a helper thread, or at once without helps(). Returns a ticket.
  virtual int hand_over(std::function<void()> work) = 0;
  virtual void wait_for(int ticket)                 = 0;
};

// The device view of the host array [host, host + bytes): the array itself where host and
// device share memory, otherwise a device block from take(bytes) that the layer fills. Null
// for an array without a byte and when take() has no memory.
template <typename take_t>
const void* device_view(transfer_t& link, const void* host, size_t bytes, take_t&& take)
{
  if (bytes == 0) { return nullptr; }
  if (link.same_memory()) { return host; }
  void* block = take(bytes);
  if (block != nullptr) { link.upload(block, host, bytes); }
  return block;
}

// Whether this library has the mode (automatic counts as built).
bool transfer_mode_built(transfer_mode_t mode);

}  // namespace device
}  // namespace gprs
