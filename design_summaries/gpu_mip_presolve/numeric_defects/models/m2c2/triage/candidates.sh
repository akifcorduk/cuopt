#!/usr/bin/env bash
# candidates.sh: every hand-patch candidate (build/hand, hand_patch.py) and the earlier prototypes
# on the seed and on the minimal models: the driver's --quiet line and the side of the kept row.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=/private/tmp/claude-502/-Users-acoerduek-Documents-workspace-cuopt-wt-cuopt-b/c660eb6b-7edc-4afc-bf62-0442cb32d870/scratchpad/tri_m2c1_columns/infeasible_reduced/triage
S=7100182910335
H="$here/build/hand/tri_driver"
M="--model $here/models/min_3col.txt --row-scale 0 524288 --row-scale 1 999999"
R="--model $here/models/reduced_seed_options.txt --row-scale 0 524288 --row-scale 1 999999"
cases=(
  "seed, options of the failing run|--seed $S parallel_scale --singletons --draw $S"
  "seed, defaults with the row rules off|--seed $S parallel_scale --singletons --defaults --off row_rules"
  "seed, defaults with max_rounds 1|--seed $S parallel_scale --singletons --defaults --max-rounds 1"
  "seed, defaults|--seed $S parallel_scale --singletons --defaults"
  "reduced_seed_options (2 x 4), options of the failing run|$R --variant $S --draw $S"
  "min_3col, options of the failing run|$M --variant $S --draw $S"
  "min_3col, defaults with the row rules off|$M --defaults --off row_rules"
  "min_3col, defaults with max_rounds 1|$M --defaults --max-rounds 1"
  "min_3col, only the parallel rows|$M --defaults --off row_rules --off propagation --off tightening --off doubleton --off dual_fixing --off simple_probing --off singleton_cols --off dual_cols --off parallel_cols"
  "min_3col, defaults|$M --defaults"
)
one() {  # label, env assignment(s), binary
  local label="$1" envs="$2" bin="$3"
  echo "== $label"
  for c in "${cases[@]}"; do
    name="${c%%|*}"; args="${c#*|}"
    out=$(env $envs "$bin" run $args)
    verdict=$(echo "$out" | grep '^ORACLE' | cut -c9-80)
    status=$(echo "$out" | sed -n 's/^RESULT: status \([a-z_]*\),.*/\1/p')
    sides=$(echo "$out" | grep '(model row' | sed -E 's/^ *row [0-9]+ \(model row ([0-9]+)\): ([^ ]+) \([^)]*\) <=(.*)<= ([^ ]+) \(.*$/r\1 [\2, \4]/' | tr '\n' ' ')
    printf '   %-58s %-17s %-62s %s\n' "$name" "$status" "$verdict" "$sides"
  done
}
one "engine (build/hand without a variable)" "GPRS_NONE=1" "$H"
one "release build of the earlier triage (must equal the line above)" "GPRS_NONE=1" "$T/build/release/tri_driver"
one "A  GPRS_SUB=1: the shift as rhs * target.first / equation.first, product first (image form)" "GPRS_SUB=1" "$H"
one "A2 GPRS_SUB=2: the factor as a pair of doubles" "GPRS_SUB=2" "$H"
one "B  GPRS_SUB=3: today's shift, a side within 2^-53 * (|side| + |shift|) becomes 0" "GPRS_SUB=3" "$H"
one "C  GPRS_EXTRACT=1: the empty-row rule before the extraction whatever the switches are" "GPRS_EXTRACT=1" "$H"
one "C' GPRS_EXTRACT=2: the empty-row and the singleton-row rule before the extraction" "GPRS_EXTRACT=2" "$H"
one "prototype exact, GPRS_EXACT=128 (high-precision alias maps)" "GPRS_EXACT=128" "$T/build/proto_exact/tri_driver"
one "prototype exact, GPRS_EXACT=4095" "GPRS_EXACT=4095" "$T/build/proto_exact/tri_driver"
one "prototype ledger, GPRS_LEDGER=1 GPRS_LEDGER_WIDEN=1" "GPRS_LEDGER=1 GPRS_LEDGER_WIDEN=1" "$T/build/proto_ledger/tri_driver"
one "prototype units, GPRS_NUM=255" "GPRS_NUM=255" "$T/build/proto_units/tri_driver"
one "prototype synthesis F6, GPRS_SYN=3" "GPRS_SYN=3" "$T/build/proto_syn/tri_driver"
one "sketch of M6's empty-row rule of the earlier triage, GPRS_M6_SKETCH=1" "GPRS_M6_SKETCH=1" "$T/build/proto_m6/tri_driver"
