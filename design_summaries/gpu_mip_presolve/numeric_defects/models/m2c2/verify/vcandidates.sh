#!/usr/bin/env bash
# The triage's candidates (hand.diff rebuilt here: build/hand) on the seed, the minimal models at the
# failing option sets, and the verifier's default-option failures. Prints the verdict and the reduced
# sides of the residue rows.
D=./build/hand/vdrv
show() {  # name, env..., -- args
  name="$1"; shift
  envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  out=$(env "${envs[@]}" "$D" "$@" --dump)
  verdict=$(echo "$out" | head -1 | cut -c1-76)
  sides=$(echo "$out" | grep "^REDUCED " | grep "<= row <=" | sed 's/.*# //' | tr '\n' ';' | cut -c1-150)
  printf "  %-22s %s | %s\n" "$name" "$verdict" "$sides"
}
cands=("engine:X=1" "A:GPRS_SUB=1" "A2:GPRS_SUB=2" "B:GPRS_SUB=3" "C:GPRS_EXTRACT=1" "C2:GPRS_EXTRACT=2")
case_() {
  title="$1"; shift
  echo "== $title"
  for c in "${cands[@]}"; do show "${c%%:*}" "${c#*:}" -- "$@"; done
}
case_ "seed at its options" seed 7100182910335 parallel_scale --singletons --draw 7100182910335
case_ "min3, variant(7100182910335)" model models/v_min3.txt --variant 7100182910335
case_ "min3, defaults, row_rules and tightening off" model models/v_min3.txt --off row_rules --off tightening
case_ "min3, defaults, row_rules off" model models/v_min3.txt --off row_rules
case_ "min3, only parallel_rows" model models/v_min3.txt --only parallel_rows
case_ "min3, defaults, max_rounds 1" model models/v_min3.txt --max-rounds 1
case_ "min3, defaults, budgets 0 (row_rules, tightening, propagation)" model models/v_min3.txt --budget0 row_rules --budget0 tightening --budget0 propagation
case_ "DEFAULT: v_default_min_dyadic (infeasible for a feasible model)" model models/v_default_min_dyadic.txt
case_ "DEFAULT: v_default_min_decimal (infeasible for a feasible model)" model models/v_default_min_decimal.txt
case_ "DEFAULT: v_default_min_lost (optimum 0 for -1)" model models/v_default_min_lost.txt
case_ "DEFAULT: v_default_obj_A2_13885 (integer data, optimum off by 2.6e-9)" model models/v_default_obj_A2_13885.txt
case_ "DEFAULT: v_default_infeasible (attack B1_10023)" model models/v_default_infeasible.txt
case_ "DEFAULT: v_default_lost_optimum (attack B2_624)" model models/v_default_lost_optimum.txt
