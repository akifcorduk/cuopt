/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// A short record of what the memory resources and the transfer layer of a device did, for the
// report of a crash. Off unless a tool switches it on (report_crashes), and then one store per
// event: the last events of the process are kept, and no result depends on them.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace gprs {
namespace trace {

// The two numbers of an event are an address and a size in bytes, where nothing else is said.
enum kind_t : uint32_t {
  block_mapped,    // huge_page_host_memory(): a mapping from the system
  block_unmapped,  // and back to it
  call_begun,      // transfer layer: begin(); the mode, the helper threads
  call_ending,     // finish() entered
  call_ended,      // finish() left
  pages_asked,     // make_pages(): the block
  unit_begun,      // a helper starts the pages of a unit of that block
  unit_ended,      // and has ended; the bytes whose pages it made
  units_cut,       // an unmap met units of its block; the base, the number of units
  array_expected,  // expect(): the array
  unit_locked,     // cudaHostRegister of a unit of an expected array
  unit_unlocked,   // cudaHostUnregister; the address
  locks_released,  // release_locks(); 0, whether it waits
  ring_made,       // the staging ring
  ring_freed,
  kind_count
};

extern std::atomic<bool> enabled;

void add(kind_t kind, uintptr_t a, uintptr_t b) noexcept;

inline void event(kind_t kind, const void* a, size_t b) noexcept
{
  if (enabled.load(std::memory_order_relaxed)) { add(kind, (uintptr_t)a, (uintptr_t)b); }
}

// The kept events to the file descriptor, oldest first. May be called by a signal handler.
void write_events(int fd) noexcept;

// `what` and a backtrace of the calling thread to stderr: when the events are on, or `always`.
// Nothing where the system has no backtrace().
void write_backtrace(const char* what, bool always) noexcept;

// Switches the events on and makes SIGSEGV, SIGBUS, SIGABRT and SIGFPE write a report before
// the signal ends the process as it would have: the signal with its code and address, a
// backtrace of the thread, the events and the mappings of the process, to stderr and to the
// file "<prefix>.<pid>" (no file for an empty prefix). Linux only; elsewhere the events are
// switched on and nothing more.
void report_crashes(const char* prefix);

}  // namespace trace
}  // namespace gprs
