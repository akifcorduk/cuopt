#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# compare_knob.sh: the failures of the two wrong engines of the limit against those of the
# engine, same seeds (release campaign, limit at 64), per skew option; the seeds that fail only
# with the wrong engine are classified on the trace build of that wrong engine.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
W=/Users/acoerduek/Documents/workspace/cuopt/.claude/worktrees/wf_11ce9937-352-1/gpu_presolve
cd "$S/part5/mutants" || exit 1
for m in ps_takes_skewed ps_subtracts_skewed; do
  # The trace build of the wrong engine: its sources, the headers, oracle and fuzz tool as they are.
  root="$S/part5/mutants/$m/root"
  if [[ ! -x "$S/part5/mutants/$m/trace/attack_trace" ]]; then
    mkdir -p "$root"
    ln -sfn "$S/export/gpu_presolve/include" "$root/include"
    ln -sfn "$S/mut/src/$m/src" "$root/src"
    ln -sfn "$S/export/gpu_presolve/tests" "$root/tests"
    ln -sfn "$S/export/gpu_presolve/check" "$root/check"
    ln -sfn "$W/tools" "$root/tools"
    JOBS="${JOBS:-2}" bash "$S/trace/mk.sh" "$root" "$S/part5/mutants/$m/trace" -DHAS_SKEW_OPTION \
      -DHAS_UNEQUAL_OPTION -DHAS_SKEW_KNOB > "$S/part5/mutants/$m/trace.log" 2>&1
  fi
  for knob in skew skew-singletons skew-kept; do
    flag=--knob
    [[ "$knob" == skew-singletons ]] && flag=--knob-singletons
    [[ "$knob" == skew-kept ]] && flag=--knob-kept
    grep "^LIST" "$S/part5/camp/release.$knob.64/part.0.txt" | awk '{print $2, $3}' | sort > engine.tmp
    grep "^LIST" "$m/$knob.txt" | awk '{print $2, $3}' | sort > mutant.tmp
    echo "== $m --$knob: models $(grep '^models' "$m/$knob.txt" | awk '{print $2}'), failures $(wc -l < mutant.tmp | tr -d ' ') (engine $(wc -l < engine.tmp | tr -d ' ')), only the wrong engine $(comm -13 engine.tmp mutant.tmp | wc -l | tr -d ' '), only the engine $(comm -23 engine.tmp mutant.tmp | wc -l | tr -d ' ')"
    comm -13 engine.tmp mutant.tmp | awk '{print "LIST", $1, $2, "x: y"}' > "$m.$knob.only.list"
    if [[ -s "$m.$knob.only.list" ]]; then
      bash "$S/part5/triage.sh" "$m.$knob.only.list" "$flag" 64 1000000 "$S/part5/mutants/$m/trace/attack_trace" \
        > "$m.$knob.only.triage.txt"
      cut -d'|' -f2 "$m.$knob.only.triage.txt" | awk '{print "   ", $1, $2, $3, $4}' | sed 's/@[0-9]*//' | sort | uniq -c | sort -rn
      grep "class=engine" "$m.$knob.only.triage.txt" | cut -c1-200 | sed 's/^/      /'
    fi
  done
done
rm -f engine.tmp mutant.tmp
