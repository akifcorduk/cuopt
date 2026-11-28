/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Reader of the step files of the batch prototype (gprs/step_dump.hpp). Scratch tool of
// milestone M0 of the Stage 1 GPU plan.
//
// gprs_step info <file.step>
//   The header of the file and every array with its type and length.
// gprs_step replay <file.step> [--reps <n>] [--out <dir>] [--mode <bits>]
//   Rebuilds the state of the file, runs the step once with the host engine and compares what
//   it produces with the file, array by array and bit by bit (the step file of the replay goes
//   to --out, default the directory of the file). Then times the step --reps times (default
//   5), each time on a new copy of the state and without recording, and prints the smallest,
//   the median and the largest time. --mode runs the step in another position of GPRS_BATCH
//   than the file's; the comparison is then left out.
// gprs_step diff <a.step> <b.step>
//   Compares two step files array by array (but meta/call, meta/step, meta/instance and the
//   seconds).
// gprs_step digest <file.step>...
//   One line per file: a 64-bit hash over every array that diff compares (name, type, length
//   and bytes), the number of those arrays and the file name. Two files with one digest are
//   equal for diff; step files of two machines are compared that way without a copy.
// Exit code 0 when everything agrees, 1 on a difference, 2 on a usage or read error.
// The comparison and the replay are in the library (step_dump::compare_files, replay_t), where
// the unit tests use them as well.

#include <gprs/batch_proto.hpp>
#include <gprs/presolve.hpp>
#include <gprs/step_dump.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace gprs;

const char* type_name(uint32_t type)
{
  static const char* names[7] = {"?", "int32", "int64", "double", "uint8", "uint16", "uint32"};
  return type <= 6 ? names[type] : "?";
}

int info(const std::string& path)
{
  step_dump::file_t f;
  std::string error;
  if (!f.load(path, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  std::printf("%s: %s, %s, call %lld, step %lld, GPRS_BATCH %d\n",
              path.c_str(),
              f.text("meta/instance").c_str(),
              f.scalar<int32_t>("meta/family") == 0 ? "row rules" : "propagation",
              (long long)f.scalar<int64_t>("meta/call"),
              (long long)f.scalar<int64_t>("meta/step"),
              f.scalar<int32_t>("meta/batch_mode"));
  std::printf(
    "rows %d, columns %d, slots %llu, listed %llu, visited %llu, outcome %d, "
    "findings %lld, records %lld, work %lld\n",
    f.scalar<int32_t>("before/nrows"),
    f.scalar<int32_t>("before/ncols"),
    (unsigned long long)(f.find("before/csr/index") ? f.find("before/csr/index")->count : 0),
    (unsigned long long)(f.find("list") ? f.find("list")->count : 0),
    (unsigned long long)(f.find("find/row") ? f.find("find/row")->count : 0),
    f.scalar<int32_t>("status/outcome", -1),
    (long long)f.scalar<int64_t>("status/findings"),
    (long long)f.scalar<int64_t>("status/records"),
    (long long)f.scalar<int64_t>("status/work"));
  for (const std::string& name : f.names) {
    const step_dump::array_t* a = f.find(name);
    std::printf(
      "  %-36s %-6s %llu\n", name.c_str(), type_name(a->type), (unsigned long long)a->count);
  }
  return 0;
}

int replay(const std::string& path, int reps, std::string out_dir, int mode_override)
{
  step_dump::file_t f;
  std::string error;
  if (!f.load(path, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  step_dump::replay_t r;
  state_t st = step_dump::empty_state();
  postsolve_t ps;
  if (!r.load(f, st, ps, error)) {
    std::fprintf(stderr, "%s: %s\n", path.c_str(), error.c_str());
    return 2;
  }
  int failures  = 0;
  uint64_t hash = state_hash(st);
  if (hash != f.word("meta/state_hash_before")) {
    std::printf("the state read from the file has hash %016llx, the file says %016llx\n",
                (unsigned long long)hash,
                (unsigned long long)f.word("meta/state_hash_before"));
    ++failures;
  }

  int mode = mode_override >= 0 ? mode_override : r.mode;
  proto::set_mode(mode);
  step_dump::set_step_limit(1);
  std::string instance = f.text("meta/instance");
  std::printf("%s: %s, %s, call %lld step %lld, GPRS_BATCH %d, %zu listed rows\n",
              path.c_str(),
              instance.c_str(),
              r.family == 0 ? "row rules" : "propagation",
              (long long)f.scalar<int64_t>("meta/call"),
              (long long)f.scalar<int64_t>("meta/step"),
              mode,
              r.list.size());

  // The recorded run.
  if (out_dir.empty()) {
    size_t slash = path.find_last_of('/');
    out_dir      = slash == std::string::npos ? "." : path.substr(0, slash);
  }
  {
    state_t copy      = st;
    postsolve_t stack = ps;
    proto::counters() = proto::counters_t();
    std::string name  = instance + ".c" + std::to_string(f.scalar<int64_t>("meta/call")) + ".s" +
                       std::to_string(f.scalar<int64_t>("meta/step")) + ".replay";
    step_dump::configure(out_dir, "all", name);
    rule_result_t result;
    int64_t work = 0;
    r.run(copy, stack, result, work);
    step_dump::configure("", "none", name);
    std::string replayed =
      out_dir + "/" + name + (r.family == 0 ? ".rows" : ".prop") + ".c0.s0.step";
    step_dump::file_t g;
    if (!g.load(replayed, error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
    if (mode_override < 0) {
      int64_t compared = 0;
      int differing    = step_dump::compare_files(f, g, compared, stdout);
      std::printf("replay: %lld arrays compared with %s, %d differ\n",
                  (long long)compared,
                  replayed.c_str(),
                  differing);
      failures += differing;
    } else {
      std::printf("replay in another position: no comparison (%s)\n", replayed.c_str());
    }
  }

  // The timed runs.
  std::vector<double> seconds;
  int64_t work = 0, findings = 0;
  for (int rep = 0; rep < reps; ++rep) {
    state_t copy      = st;
    postsolve_t stack = ps;
    rule_result_t result;
    seconds.push_back(r.run(copy, stack, result, work));
    findings = result.findings;
  }
  if (!seconds.empty()) {
    std::sort(seconds.begin(), seconds.end());
    std::printf(
      "host step: smallest %.1f us, median %.1f us, largest %.1f us over %d runs; "
      "work %lld, findings %lld\n",
      1e6 * seconds.front(),
      1e6 * seconds[seconds.size() / 2],
      1e6 * seconds.back(),
      reps,
      (long long)work,
      (long long)findings);
  }
  return failures == 0 ? 0 : 1;
}

int diff(const std::string& a_path, const std::string& b_path)
{
  step_dump::file_t a, b;
  std::string error;
  if (!a.load(a_path, error) || !b.load(b_path, error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  int64_t compared = 0;
  int differing    = step_dump::compare_files(a, b, compared, stdout);
  std::printf("%lld arrays compared, %d differ\n", (long long)compared, differing);
  return differing == 0 ? 0 : 1;
}

// FNV-1a over the name, type, length and bytes of every array that a comparison looks at, in
// the order of the file.
int digest(int count, char** paths)
{
  for (int k = 0; k < count; ++k) {
    step_dump::file_t f;
    std::string error;
    if (!f.load(paths[k], error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 2;
    }
    uint64_t hash = 0xcbf29ce484222325ull;
    auto mix      = [&hash](const void* data, size_t bytes) {
      const unsigned char* p = (const unsigned char*)data;
      for (size_t i = 0; i < bytes; ++i) {
        hash = (hash ^ p[i]) * 0x100000001b3ull;
      }
    };
    int64_t arrays = 0;
    for (const std::string& name : f.names) {
      if (name == "meta/call" || name == "meta/step" || name == "meta/instance" ||
          name == "status/seconds_find" || name == "status/seconds_apply") {
        continue;
      }
      const step_dump::array_t* a = f.find(name);
      mix(name.data(), name.size());
      mix(&a->type, 4);
      mix(&a->count, 8);
      mix(a->bytes.data(), a->bytes.size());
      ++arrays;
    }
    std::string path = paths[k];
    size_t slash     = path.find_last_of('/');
    std::printf("%016llx %lld %s\n",
                (unsigned long long)hash,
                (long long)arrays,
                path.substr(slash == std::string::npos ? 0 : slash + 1).c_str());
  }
  return 0;
}

int usage()
{
  std::fprintf(stderr,
               "usage: gprs_step info <file.step>\n"
               "       gprs_step replay <file.step> [--reps <n>] [--out <dir>] [--mode <bits>]\n"
               "       gprs_step diff <a.step> <b.step>\n"
               "       gprs_step digest <file.step>...\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) { return usage(); }
  std::string command = argv[1];
  if (command == "info" && argc == 3) { return info(argv[2]); }
  if (command == "diff" && argc == 4) { return diff(argv[2], argv[3]); }
  if (command == "digest") { return digest(argc - 2, argv + 2); }
  if (command == "replay") {
    int reps = 5, mode = -1;
    std::string out;
    for (int i = 3; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--reps" && i + 1 < argc) {
        reps = std::atoi(argv[++i]);
      } else if (arg == "--out" && i + 1 < argc) {
        out = argv[++i];
      } else if (arg == "--mode" && i + 1 < argc) {
        mode = std::atoi(argv[++i]);
      } else {
        return usage();
      }
    }
    return replay(argv[2], reps, out, mode);
  }
  return usage();
}
