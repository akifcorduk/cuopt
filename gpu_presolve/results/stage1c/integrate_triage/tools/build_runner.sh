#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# build_runner.sh <gpu_presolve root> <build root of that tree> <out dir> [base]
# A runner of stored model files for the two builds of an engine: the attack's trace tool
# (results/stage1c/attack_extreme_seeds/tools/attack_trace.cpp) linked with the library and the
# oracle object of the release build and of the assertion build as build_host_local.sh made
# them, with the flags of that script. The engine is not patched: the hook pointer of the tool
# is defined here and nothing calls it, so the tool prints its last line only (the result and
# the verdict of the oracle, the model as its own base model).
# With "base" the tree is one before this work (the engine of the project branch): it has no
# option parallel_skew_units and no skew options, and the tool source is taken from the tree
# of this script's caller (TOOL).
#   <out dir>/<release|assert>/run_model --file <model> [--variant <seed>] [--off <family>] ...
#   <out dir>/<release|assert>/run_model --seed <seed> --profile <name> [--singletons]
#                                        [--columns] [--knob...] --dump <file>
set -euo pipefail
root="$1"
build="$2"
out="$3"
tool="${TOOL:-$root/results/stage1c/attack_extreme_seeds/tools/attack_trace.cpp}"
has=(-DHAS_SKEW_OPTION -DHAS_UNEQUAL_OPTION -DHAS_SKEW_KNOB)
[[ "${4:-}" == base ]] && has=(-DHAS_UNEQUAL_OPTION)
mkdir -p "$out"
cat > "$out/hook_stub.cpp" <<'EOF'
#include <gprs/postsolve.hpp>
#include <gprs/state.hpp>

namespace gprs {
void (*attack_hook)(const char*, const state_t&, const postsolve_t&, long long) = nullptr;
}
EOF
flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$root/include")
for kind in release assert; do
  define=()
  [[ "$kind" == assert ]] && define=(-DGPRS_ASSERT=1)
  mkdir -p "$out/$kind"
  c++ "${flags[@]}" ${define[@]+"${define[@]}"} "-DFUZZ_SOURCE=\"$root/tools/gprs_fuzz.cpp\"" \
    "-I$root/tools" "-I$root" "${has[@]}" \
    -Wno-unused-function -Wno-unused-variable -c "$tool" -o "$out/$kind/attack_trace.o"
  c++ "${flags[@]}" ${define[@]+"${define[@]}"} -c "$out/hook_stub.cpp" -o "$out/$kind/hook_stub.o"
  c++ "${flags[@]}" "$out/$kind/attack_trace.o" "$out/$kind/hook_stub.o" \
    "$build/$kind/obj/tests_oracle.o" "$build/$kind/libgprs_host.a" -o "$out/$kind/run_model"
done
echo "built $out/release/run_model and $out/assert/run_model"
