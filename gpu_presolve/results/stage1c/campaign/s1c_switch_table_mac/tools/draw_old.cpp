/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The draw of tools/gprs_fuzz.cpp as it was at commit 20f600536, read from that file itself:
// OLD_FUZZ is the path of the file in a tree of that commit (git archive), included here with
// its main renamed, so that its table and its draw_switches are the ones compared.

#define main gprs_fuzz_main_of_20f600536
#include OLD_FUZZ
#undef main

#include <string>

// The names that the seed drew with the tool of commit 20f600536, separated by commas.
std::string old_draw(uint64_t seed)
{
  options_t o;
  std::vector<uint8_t> drawn;
  draw_switches(seed, o, drawn);
  std::string names;
  for (int32_t k = 0; k < switch_count; ++k) {
    if (drawn[k]) { names += std::string(names.empty() ? "" : ",") + switch_values[k].name; }
  }
  return names;
}

int old_table_length() { return switch_count; }
