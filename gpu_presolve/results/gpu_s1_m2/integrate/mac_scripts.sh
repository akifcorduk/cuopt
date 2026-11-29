#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The gate scripts of the merged M2 branch against its host tool, on the Mac: the two selftests,
# the base engine with tools/m2_base_flags.patch, the host mode of the dry run, and the hash
# clause between the patched base tool and the merged host tool on the 240 and the 17 local
# dumps (hash, build hash, phase hashes; default and primal-only). At most 2 processes.
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/gpu_m2_impl/integrate
BENCH=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/csr_dumps_bench
LOCAL=/Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps
G=$S/merged/gpu_presolve
say() { echo "$(date +%T) $*"; }

python3 "$G/tools/m2_selftest.py" > "$S/selftest.log" 2>&1
say "m2_selftest.py: exit $?; $(tail -1 "$S/selftest.log")"
python3 "$G/tools/m2_review_test.py" > "$S/review_test.log" 2>&1
say "m2_review_test.py: exit $?; $(tail -1 "$S/review_test.log")"

rm -rf "$S/base_h"
mkdir -p "$S/base_h"
cp -R "$S/base/gpu_presolve" "$S/base_h/gpu_presolve"
(cd "$S/base_h" && patch -p1 < "$G/tools/m2_base_flags.patch") > "$S/baseh_patch.log" 2>&1
say "patch on the base: exit $?; $(tail -1 "$S/baseh_patch.log")"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off "-I$S/base_h/gpu_presolve/include" \
  "$S/base_h/gpu_presolve/tools/gprs_presolve.cpp" "$S/build_base/release/libgprs_host.a" \
  -o "$S/baseh_gprs_presolve" > "$S/baseh_build.log" 2>&1
say "base tool with the patch: exit $?"

M2_DUMPS=$LOCAL M2_ONLY=wachplan,ns1830653,neos-5116085-kenana \
  M2_BASE=$S/build_base/release/gprs_presolve M2_BASEH=$S/baseh_gprs_presolve \
  M2_HOST=$S/build_merged/release/gprs_presolve \
  bash "$G/tools/m2_dry_run.sh" "$S/dry_run" host > "$S/dry_run.log" 2>&1
say "m2_dry_run.sh host: exit $?; $(tail -1 "$S/dry_run.log")"

names=$(ls "$LOCAL" | sed -n 's/\.csr$//p' | paste -sd, -)
run() { # <side> <tool> <reps> <set name> <args...>
  local side=$1 tool=$2 reps=$3 set=$4
  shift 4
  mkdir -p "$S/hashes/$side"
  python3 "$G/tools/run_engine.py" --tool "$tool" --reps "$reps" --jobs 2 \
    --out "$S/hashes/$side/$set" --tool-arg=--phase-hashes "$@" > "$S/hashes/$side/$set.log" 2>&1
  say "$side $set: exit $?"
}
sets() { # <side> <tool> <reps>
  run "$1" "$2" "$3" b240_default --dumps "$BENCH" --testbed "$G/testbed/benchmark240.json" --set all
  run "$1" "$2" "$3" b240_primal --dumps "$BENCH" --testbed "$G/testbed/benchmark240.json" --set all \
    --tool-arg=--primal-only
  run "$1" "$2" "$3" l17_default --dumps "$LOCAL" --set all --only "$names"
  run "$1" "$2" "$3" l17_primal --dumps "$LOCAL" --set all --only "$names" --tool-arg=--primal-only
}
sets baseh "$S/baseh_gprs_presolve" 1
sets merged "$S/build_merged/release/gprs_presolve" 2
sets merged_assert "$S/build_merged/assert/gprs_presolve" 1
for set in b240_default b240_primal l17_default l17_primal; do
  say "== m2_hashes.py $set: base with the flag, merged release, merged assertion"
  python3 "$G/tools/m2_hashes.py" "$S/hashes/baseh/$set" "$S/hashes/merged/$set" \
    "$S/hashes/merged_assert/$set" | tail -8
  say "m2_hashes.py exit ${PIPESTATUS[0]}"
done
say "scripts chain ended"
