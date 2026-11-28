#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The small jobs of parts 3 and 4 that wait for a free processor, one after the other:
#   1. part 4 e: the counters of the candidate repair on the 257 dumps and on random models
#   2. part 4 b: what the allowances reach on the generator's models (allow_stats)
#   3. part 4 b, c: wrong engines just outside the allowances on the seeds (seed_tight.sh)
#   4. part 3: the trace build of the engine of 97e798e44 (simple probing) and the probe model
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
ref="$S/export/gpu_presolve"
log="$S/post.log"
: > "$log"

# 0. Failing tests first: the tests of 6cfddea0e with the parallel rows of ff6af6000.
mkdir -p "$S/failfirst"
c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$ref/include" "-I$ref/src" -DGPRS_ASSERT=1 \
  -c "$S/src_ff6a/gpu_presolve/src/rules_parallel_rows.cpp" -o "$S/failfirst/old_rows.o" \
  > "$S/failfirst/build.log" 2>&1
objs=()
for o in "$S"/build/assert/obj/src_*.o; do
  [[ "$(basename "$o")" == src_rules_parallel_rows.o ]] || objs+=("$o")
done
c++ -std=c++17 -O2 "$S"/build/assert/obj/tests_*.o "${objs[@]}" "$S/failfirst/old_rows.o" \
  -o "$S/failfirst/gprs_tests" >> "$S/failfirst/build.log" 2>&1
"$S/failfirst/gprs_tests" > "$S/failfirst/tests.txt" 2>&1
echo "failfirst exit $? $(date +%H:%M:%S)" >> "$log"

JOBS=1 bash "$S/cand/build_run.sh" > "$S/cand/build_run.log" 2>&1
echo "cand exit $? $(date +%H:%M:%S)" >> "$log"

flags=(-std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$ref/include")
c++ "${flags[@]}" "-DFUZZ_SOURCE=\"$ref/tools/gprs_fuzz.cpp\"" "-I$ref/tools" "-I$ref" \
  -Wno-unused-function -Wno-unused-variable -c "$S/allow/allow_stats.cpp" -o "$S/allow/allow_stats.o" \
  > "$S/allow/build.log" 2>&1 &&
  c++ "${flags[@]}" "$S/allow/allow_stats.o" "$S/build/release/obj/tests_oracle.o" \
    "$S/build/release/libgprs_host.a" -o "$S/allow/allow_stats" >> "$S/allow/build.log" 2>&1
echo "allow build exit $? $(date +%H:%M:%S)" >> "$log"
"$S/allow/allow_stats" 5000000000 100000 > "$S/allow/plain.txt" 2>&1
"$S/allow/allow_stats" 5000000000 100000 --singletons > "$S/allow/sing.txt" 2>&1
"$S/allow/allow_stats" 5000000000 100000 --columns > "$S/allow/cols.txt" 2>&1
echo "allow runs done $(date +%H:%M:%S)" >> "$log"

bash "$S/mut/seed_tight.sh" > "$S/mut/seed_tight.txt" 2>&1
echo "seed_tight exit $? $(date +%H:%M:%S)" >> "$log"

JOBS=1 bash "$S/trace/mk.sh" "$S/src_m2f/gpu_presolve" "$S/trace/m2f" > "$S/trace/mk_m2f.log" 2>&1
echo "m2f trace build exit $? $(date +%H:%M:%S)" >> "$log"
"$S/trace/m2f/attack_trace" --file "$S/part3/probe1.txt" > "$S/part3/probe1.m2f.jsonl" 2>&1
echo "probe1 exit $? $(date +%H:%M:%S)" >> "$log"
"$S/trace/m2f/attack_trace" --file "$S/part3/probe2.txt" > "$S/part3/probe2.m2f.jsonl" 2>&1
echo "probe2 exit $? $(date +%H:%M:%S)" >> "$log"
# 5. Identity with the start commit on the 257 dumps: gprs_presolve of ff6af6000 and of
#    6cfddea0e (release flags), default and primal-only; status, sizes and reduced-model hash.
old="$S/src_ff6a/gpu_presolve"
mkdir -p "$S/ident/obj"
for f in "$old"/src/*.cpp "$old/tools/gprs_presolve.cpp"; do
  n="$(basename "$f" .cpp)"
  c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off "-I$old/include" -c "$f" -o "$S/ident/obj/$n.o" \
    >> "$S/ident/build.log" 2>&1
done
c++ -std=c++17 -O2 "$S"/ident/obj/*.o -o "$S/ident/gprs_presolve_ff6a" >> "$S/ident/build.log" 2>&1
echo "ident build exit $? $(date +%H:%M:%S)" >> "$log"
for mode in default primal; do
  arg=()
  [[ $mode == primal ]] && arg=(--primal-only)
  for engine in ff6a head; do
    bin="$S/ident/gprs_presolve_ff6a"
    [[ $engine == head ]] && bin="$S/build/release/gprs_presolve"
    : > "$S/ident/$engine.$mode.txt"
    for f in "$S"/../csr_dumps_bench/*.csr \
      /Users/acoerduek/Documents/workspace/cuopt-wt/gpu-presolve/gpu_presolve/local_dumps/*.csr; do
      echo "== $f" >> "$S/ident/$engine.$mode.txt"
      "$bin" "$f" ${arg[@]+"${arg[@]}"} >> "$S/ident/$engine.$mode.txt" 2>&1
    done
  done
  # The fields of the result, not the seconds: cmp_ident.py.
  echo "ident $mode: $(python3 -I "$S/ident/cmp_ident.py" "$S/ident/ff6a.$mode.txt" \
    "$S/ident/head.$mode.txt" | head -1)" >> "$log"
done
echo finished >> "$log"
