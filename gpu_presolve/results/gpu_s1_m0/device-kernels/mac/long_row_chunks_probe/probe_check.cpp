/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Prints the activity words of every row above 8,192 entries after the state build, to see
// that the probe GPRS_PROBE_LONG_ROW_CHUNKS changes them. probe_check <model.csr>
#include <gprs/io.hpp>
#include <gprs/state.hpp>

#include <cstdio>
#include <cstring>

int main(int, char** argv)
{
  gprs::model_t model;
  std::string error;
  if (!gprs::read_csr_dump(argv[1], model, error)) { return 2; }
  gprs::state_t st(model, gprs::tolerances_t());
  for (int32_t row = 0; row < st.nrows; ++row) {
    if (st.csr.size[row] <= 8192) { continue; }
    double words[4] = {
      st.min_act.hi[row], st.min_act.lo[row], st.max_act.hi[row], st.max_act.lo[row]};
    uint64_t bits[4];
    memcpy(bits, words, sizeof(bits));
    printf("%d %d %016llx %016llx %016llx %016llx %.17g %.17g\n",
           row,
           st.csr.size[row],
           (unsigned long long)bits[0],
           (unsigned long long)bits[1],
           (unsigned long long)bits[2],
           (unsigned long long)bits[3],
           words[0] + words[1],
           words[2] + words[3]);
  }
  return 0;
}
