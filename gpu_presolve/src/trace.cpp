/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/trace.hpp>

#include <cstdio>
#include <cstring>
#include <ctime>
#include <initializer_list>

#if defined(__linux__)
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace gprs {
namespace trace {

std::atomic<bool> enabled{false};

namespace {

struct entry_t {
  uint64_t nanoseconds;
  uint32_t kind;
  uint32_t thread;
  uintptr_t a, b;
};

constexpr uint64_t kept = 16384;
entry_t entries[kept];
std::atomic<uint64_t> next{0};

uint64_t now()
{
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

uint32_t thread_number()
{
#if defined(__linux__)
  return (uint32_t)syscall(SYS_gettid);
#else
  return 0;
#endif
}

}  // namespace

void add(kind_t kind, uintptr_t a, uintptr_t b) noexcept
{
  entry_t& e    = entries[next.fetch_add(1, std::memory_order_relaxed) % kept];
  e.nanoseconds = now();
  e.kind        = kind;
  e.thread      = thread_number();
  e.a           = a;
  e.b           = b;
}

#if defined(__linux__)

namespace {

const char* const names[kind_count] = {"block_mapped",
                                       "block_unmapped",
                                       "call_begun",
                                       "call_ending",
                                       "call_ended",
                                       "pages_asked",
                                       "unit_begun",
                                       "unit_ended",
                                       "units_cut",
                                       "array_expected",
                                       "unit_locked",
                                       "unit_unlocked",
                                       "locks_released",
                                       "ring_made",
                                       "ring_freed"};

}  // namespace

void write_events(int fd) noexcept
{
  uint64_t end = next.load(std::memory_order_relaxed);
  for (uint64_t k = end > kept ? end - kept : 0; k < end; ++k) {
    const entry_t& e = entries[k % kept];
    dprintf(fd,
            "%llu.%09llu %-14s tid %u a 0x%llx b 0x%llx\n",
            (unsigned long long)(e.nanoseconds / 1000000000ull),
            (unsigned long long)(e.nanoseconds % 1000000000ull),
            e.kind < kind_count ? names[e.kind] : "?",
            e.thread,
            (unsigned long long)e.a,
            (unsigned long long)e.b);
  }
}

void write_backtrace(const char* what, bool always) noexcept
{
  if (!always && !enabled.load(std::memory_order_relaxed)) { return; }
  void* frames[48];
  int n = backtrace(frames, 48);
  dprintf(2, "%s (tid %u)\n", what, thread_number());
  backtrace_symbols_fd(frames, n, 2);
}

namespace {

char report_prefix[512];

void on_signal(int number, siginfo_t* info, void*)
{
  void* frames[64];
  int n      = backtrace(frames, 64);
  int fds[2] = {2, -1};
  if (report_prefix[0] != 0) {
    char path[600];
    snprintf(path, sizeof(path), "%s.%d", report_prefix, (int)getpid());
    fds[1] = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  }
  for (int fd : fds) {
    if (fd < 0) { continue; }
    uint64_t t = now();
    dprintf(fd,
            "GPRS_CRASH signal %d code %d addr %p tid %u pid %d at %llu.%09llu\n",
            number,
            info->si_code,
            info->si_addr,
            thread_number(),
            (int)getpid(),
            (unsigned long long)(t / 1000000000ull),
            (unsigned long long)(t % 1000000000ull));
    backtrace_symbols_fd(frames, n, fd);
    dprintf(fd, "EVENTS\n");
    write_events(fd);
    dprintf(fd, "MAPS\n");
    int maps = open("/proc/self/maps", O_RDONLY);
    if (maps >= 0) {
      char buffer[4096];
      ssize_t got;
      while ((got = read(maps, buffer, sizeof(buffer))) > 0) {
        if (write(fd, buffer, (size_t)got) < 0) { break; }
      }
      close(maps);
    }
    dprintf(fd, "END\n");
  }
  if (fds[1] >= 0) { close(fds[1]); }
  // The handler is gone (SA_RESETHAND): the instruction faults again, or abort() raises
  // again, and the signal ends the process as without the report.
}

}  // namespace

void report_crashes(const char* prefix)
{
  snprintf(report_prefix, sizeof(report_prefix), "%s", prefix);
  // The first call of backtrace() loads a library: not in the handler.
  void* frame[1];
  backtrace(frame, 1);
  struct sigaction action;
  memset(&action, 0, sizeof(action));
  action.sa_sigaction = on_signal;
  action.sa_flags     = SA_SIGINFO | SA_RESETHAND;
  sigemptyset(&action.sa_mask);
  for (int number : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE}) {
    sigaction(number, &action, nullptr);
  }
  enabled.store(true);
}

#else

void write_events(int) noexcept {}

void write_backtrace(const char*, bool) noexcept {}

void report_crashes(const char*) { enabled.store(true); }

#endif

}  // namespace trace
}  // namespace gprs
