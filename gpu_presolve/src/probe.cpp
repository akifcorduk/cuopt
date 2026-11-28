/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gprs/probe.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gprs {

namespace {

// Index of the value of the variable among `values`, plus one; 0 when it is not set. A value
// that is not one of them ends the process: a misspelt switch must not run as the base.
int32_t choice(const char* name, const char* const* values, int32_t count)
{
  const char* text = std::getenv(name);
  if (text == nullptr || text[0] == '\0' || std::strcmp(text, "off") == 0) { return 0; }
  for (int32_t k = 0; k < count; ++k) {
    if (std::strcmp(text, values[k]) == 0) { return k + 1; }
  }
  std::fprintf(stderr, "%s=%s: not a value of this switch\n", name, text);
  std::exit(2);
}

probe_t read_probe()
{
  static const char* const activities[] = {"lazy", "lazyrow"};
  static const char* const lists[]      = {"scan", "sort"};
  static const char* const row_sums[]   = {"lanes"};
  static const char* const storage[]    = {"sorted"};
  static const char* const report[]     = {"1"};
  probe_t p;
  p.activities = choice("GPRS_PROBE_ACT", activities, 2);
  p.lists      = choice("GPRS_PROBE_LISTS", lists, 2);
  p.row_sums   = choice("GPRS_PROBE_ROWSUMS", row_sums, 1);
  p.storage    = choice("GPRS_PROBE_STORAGE", storage, 1);
  p.report     = choice("GPRS_PROBE_REPORT", report, 1) != 0;
  return p;
}

}  // namespace

const probe_t probe_switches = read_probe();

}  // namespace gprs
