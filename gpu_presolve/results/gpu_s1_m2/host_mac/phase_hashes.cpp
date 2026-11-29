/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// phase_hashes <model.csr>...: for each dump one line with the hash of the state as the host
// constructor builds it, the status, the hash of the reduced model and the phase hashes of a
// presolve with default options, and the same in primal-only mode. Compiles against the base
// engine and against the M2 tree (public declarations only).

#include <gprs/io.hpp>
#include <gprs/presolve.hpp>

#include <cstdio>
#include <string>

int main(int argc, char** argv)
{
  for (int i = 1; i < argc; ++i) {
    gprs::model_t model;
    std::string error;
    if (!gprs::read_csr_dump(argv[i], model, error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    std::string path = argv[i];
    std::string name = path.substr(path.find_last_of('/') + 1);
    for (int primal = 0; primal < 2; ++primal) {
      gprs::options_t options;
      options.phase_hashes = true;
      options.primal_only  = primal == 1;
      uint64_t build       = gprs::state_hash(gprs::state_t(model, options.tol));
      gprs::result_t r     = gprs::presolve(model, options);
      std::printf("%s %s build %016llx status %s hash %016llx phases",
                  name.c_str(),
                  primal ? "primal" : "default",
                  (unsigned long long)build,
                  gprs::status_name(r.status),
                  (unsigned long long)r.hash);
      for (uint64_t h : r.phase_hash) {
        std::printf(" %016llx", (unsigned long long)h);
      }
#if defined(GPRS_M2)
      std::printf(" | build_hash %016llx", (unsigned long long)r.build_hash);
#endif
      std::printf("\n");
    }
  }
  return 0;
}
