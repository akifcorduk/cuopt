#!/usr/bin/env bash
# Which bit of the exact prototype (and which switches of the others) changes the verifier's
# default-option failures. Ready-made prototype builds of the earlier triage, read-only.
P=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/tri_m2c1_columns/infeasible_reduced/triage
for m in v_default_min_dyadic v_default_min_decimal v_default_min_lost v_default_obj_A2_13885; do
  echo "== $m at the default options"
  for bit in 1 2 4 8 16 32 64 128 256 512 1024 2048 4095; do
    printf "   GPRS_EXACT=%-5s " $bit; GPRS_EXACT=$bit $P/build/proto_exact/tri_driver run --model models/$m.nocomment.txt --defaults --quiet | cut -c1-84
  done
done
