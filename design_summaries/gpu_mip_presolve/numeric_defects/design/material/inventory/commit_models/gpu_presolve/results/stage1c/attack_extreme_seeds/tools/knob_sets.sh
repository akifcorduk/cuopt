#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The failures of the two wrong engines of the limit against those of the engine on the same
# seeds (release campaign with the skew options, limit at 64): counts, the seeds that fail
# only with the wrong engine, and how many of the engine's failures of the engine class
# (triage) pass with the wrong engine.
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_triage_attack
cd "$S/part5/mutants" || exit 1
for m in ps_takes_skewed ps_subtracts_skewed; do
  for k in skew skew-singletons skew-kept; do
    grep "^LIST" "$S/part5/camp/release.$k.64/part.0.txt" | awk '{print $2, $3}' | sort > e.tmp
    grep "^LIST" "$m/$k.txt" | awk '{print $2, $3}' | sort > m.tmp
    comm -23 e.tmp m.tmp > only_engine.tmp
    grep "class=engine" "$S/part5/camp/release.$k.64.triage.txt" | awk '{print $1, $2}' | sort > eng.tmp
    echo "$m --$k: models $(grep '^models' "$m/$k.txt" | awk '{print $2}'), failures $(wc -l < m.tmp | tr -d ' ') (engine $(wc -l < e.tmp | tr -d ' ')), only with the wrong engine $(comm -13 e.tmp m.tmp | wc -l | tr -d ' '), only with the engine $(wc -l < only_engine.tmp | tr -d ' '), of them of the engine class $(comm -12 eng.tmp only_engine.tmp | wc -l | tr -d ' ')"
    comm -13 e.tmp m.tmp | sed 's/^/    only with the wrong engine: /'
  done
done
rm -f e.tmp m.tmp only_engine.tmp eng.tmp
