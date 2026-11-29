#!/usr/bin/env bash
# The prototypes of the design round (ready-made builds of the earlier triage, read-only) on the seed
# and on the minimal model at the failing options, and at the default options on the default-option
# failures found by the verifier.
P=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/tri_m2c1_columns/infeasible_reduced/triage
run() {
  name="$1"; bin="$2"; shift 2
  printf "%-30s seed:    " "$name"; env "$@" "$bin" run --seed 7100182910335 parallel_scale --singletons --draw 7100182910335 --quiet | cut -c1-80
  printf "%-30s min3:    " ""; env "$@" "$bin" run --model models/v_min3.nocomment.txt --variant 7100182910335 --quiet | cut -c1-80
  for m in "$@"; do :; done
  if [ -f models/v_default_infeasible.nocomment.txt ]; then
    printf "%-30s default infeasible model: " ""; env "$@" "$bin" run --model models/v_default_infeasible.nocomment.txt --defaults --quiet | cut -c1-80
  fi
  if [ -f models/v_default_obj_A2_13885.nocomment.txt ]; then
    printf "%-30s default objective model:  " ""; env "$@" "$bin" run --model models/v_default_obj_A2_13885.nocomment.txt --defaults --quiet | cut -c1-110
  fi
}
run "release (engine)" $P/build/release/tri_driver X=1
run "exact GPRS_EXACT=128" $P/build/proto_exact/tri_driver GPRS_EXACT=128
run "exact GPRS_EXACT=201" $P/build/proto_exact/tri_driver GPRS_EXACT=201
run "exact GPRS_EXACT=4095" $P/build/proto_exact/tri_driver GPRS_EXACT=4095
run "ledger GPRS_LEDGER=1" $P/build/proto_ledger/tri_driver GPRS_LEDGER=1
run "ledger + WIDEN" $P/build/proto_ledger/tri_driver GPRS_LEDGER=1 GPRS_LEDGER_WIDEN=1
run "units GPRS_NUM=255" $P/build/proto_units/tri_driver GPRS_NUM=255
run "units GPRS_NUM=2047" $P/build/proto_units/tri_driver GPRS_NUM=2047
run "synthesis GPRS_SYN=3" $P/build/proto_syn/tri_driver GPRS_SYN=3
run "m6 sketch GPRS_M6_SKETCH=1" $P/build/proto_m6/tri_driver GPRS_M6_SKETCH=1
