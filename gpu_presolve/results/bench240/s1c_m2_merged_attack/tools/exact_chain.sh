#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# exact_chain.sh [step]...: the exact frames of the three reviews on the merged engine and, for
# comparison, on each review's final engine; one process, one step after another.
#  prow_b   bcheck2.py of the parallel-row attack: family B (later rules), all rules on, the
#           40,000 models from seed 1 that its report counts; merged and ff6af6000.
#  prow_a   pfuzz.py family A (parallel rows alone), 20,000 models from seed 9,100,001.
#  prow_s   pfuzz.py family S (subtraction of an equation), 12,000 models from seed 9,200,001.
#  sp_e     sp_exact.py engine of the simple-probing validity review, 6,000 seeds from 700,000;
#           merged and 97e798e44.
#  sp_p     sp_exact.py perturb, 2,000 seeds from 700,000; merged and 97e798e44.
#  sw_a, sw_b  engine_check2.py of the switches review, generators a and b, 2,000 seeds from
#           3,000,000; merged and d0b01d5e8.
#  inter    tools/interplay.py: both, par and sing, the merged engine (assertion build).
set -uo pipefail
S=/private/tmp/claude-502/-Users-acoerduek--claude-spares-spare-bsnTJo/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/s1c_m2_merge4_attack
B=$S/known/bin
out=$S/exact
mkdir -p "$out"
steps=("$@")
if ((${#steps[@]} == 0)); then steps=(prow_b prow_a prow_s sp_e sp_p sw_a sw_b inter); fi
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$out/chain.log"; }
for step in "${steps[@]}"; do
  case $step in
    prow_b)
      for e in pr merged; do
        (cd "$S/known/prow" && python3 bcheck2.py "$B/prow_probe_${e}_release" 1 40000 "$out/prow_b_$e" > "$out/prow_b_$e.txt" 2>&1)
        log "prow_b $e: exit $?"
      done
      ;;
    prow_a)
      for e in pr merged; do
        (cd "$S/known/prow" && python3 pfuzz.py "$B/prow_probe_${e}_release" A 9100001 20000 "$out/prow_a_$e" --rules parallel_rows > "$out/prow_a_$e.txt" 2>&1)
        log "prow_a $e: exit $?"
      done
      (cd "$S/known/prow" && python3 pfuzz.py "$B/prow_probe_merged_assert" A 9130001 20000 "$out/prow_a_merged_assert" --rules parallel_rows,simple_probing > "$out/prow_a_merged_assert_sp.txt" 2>&1)
      log "prow_a merged assert with simple probing: exit $?"
      ;;
    prow_s)
      for e in pr merged; do
        (cd "$S/known/prow" && python3 pfuzz.py "$B/prow_probe_${e}_release" S 9200001 12000 "$out/prow_s_$e" --rules parallel_rows > "$out/prow_s_$e.txt" 2>&1)
        log "prow_s $e: exit $?"
      done
      ;;
    sp_e)
      for e in sp merged; do
        (cd "$S/known/sp" && python3 sp_exact.py engine "$B/sp_driver_${e}_release" 700000 6000 > "$out/sp_e_$e.txt" 2>&1)
        log "sp_e $e: exit $?"
      done
      (cd "$S/known/sp" && python3 sp_exact.py engine "$B/sp_driver_merged_assert" 710000 3000 > "$out/sp_e_merged_assert.txt" 2>&1)
      log "sp_e merged assert: exit $?"
      ;;
    sp_p)
      for e in sp merged; do
        (cd "$S/known/sp" && python3 sp_exact.py perturb "$B/sp_driver_${e}_release" 700000 2000 > "$out/sp_p_$e.txt" 2>&1)
        log "sp_p $e: exit $?"
      done
      ;;
    sw_a | sw_b)
      g=${step#sw_}
      for e in sw merged; do
        (cd "$S/known/sw" && python3 engine_check2.py "$B/sw_driver_${e}_release" 3000000 2000 "$g" > "$out/${step}_$e.txt" 2>&1)
        log "$step $e: exit $?"
      done
      (cd "$S/known/sw" && python3 engine_check2.py "$B/sw_driver_merged_assert" 3010000 2000 "$g" > "$out/${step}_merged_assert.txt" 2>&1)
      log "$step merged assert: exit $?"
      ;;
    inter)
      (cd "$S/x" && PYTHONPATH=$S/known/sp python3 interplay.py "$S/x/x_driver_assert" 830000 3000 gap > "$out/inter_gap.txt" 2>&1)
      log "inter gap, merged: exit $?"
      (cd "$S/x" && PYTHONPATH=$S/known/sp python3 interplay.py "$S/x/x_driver_repair_assert" 830000 3000 gap > "$out/inter_gap_repair.txt" 2>&1)
      log "inter gap, repaired: exit $?"
      (cd "$S/x" && PYTHONPATH=$S/known/sp python3 interplay.py "$S/x/x_driver_assert" 800000 3000 both > "$out/inter_both.txt" 2>&1)
      log "inter both, merged: exit $?"
      (cd "$S/x" && PYTHONPATH=$S/known/sp python3 interplay.py "$S/x/x_driver_release" 820000 2000 sing > "$out/inter_sing.txt" 2>&1)
      log "inter sing, merged: exit $?"
      ;;
  esac
done
log "exact_chain done: ${steps[*]}"
