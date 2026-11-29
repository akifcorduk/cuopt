#!/usr/bin/env bash
# Reruns the single-seed evidence of the verification (1 process). Output: out/checks.txt
cd "$(dirname "$0")"
g() { grep -o "failures [0-9]*" | tr -d '\n'; }
M="7000069906455 1 --switches --probing --profile parallel_scale"
B="163040003575 1 --switches --probing --singletons --profile parallel_scale"
C="8200038275735 1 --switches --probing --profile parallel_scale"
N="9100027299655 1 --switches --probing --profile parallel_scale"
row() { # row <label> <env assignments or -> <binary>
  printf '%-58s' "$1"
  for args in "$M" "$B" "$C" "$N"; do
    if [ "$2" = "-" ]; then $3 $args | g; else env $2 $3 $args | g; fi
    printf '   '
  done
  echo
}
echo "columns: seed 7000069906455 | B10 seed 163040003575 (--singletons) | 8200038275735 | 9100027299655, each at its campaign options"
row "engine release (own build of 20f600536)" - build/release/gprs_fuzz
row "engine assert (own build)" - build/assert/gprs_fuzz
for m in 0 1 2 4 8 16 32 64 127 128 200 201 255 1279; do row "exact prototype GPRS_EXACT=$m" "GPRS_EXACT=$m" build/proto_exact/gprs_fuzz; done
row "exact 128, low part of the offset not applied" "GPRS_EXACT=128 VER_NO_LOW=1" build/proto_exact_abl/gprs_fuzz
row "exact 128, no zero rule on sides" "GPRS_EXACT=128 VER_NO_ZERO=1" build/proto_exact_abl/gprs_fuzz
row "exact 128, plain coefficient sums" "GPRS_EXACT=128 VER_NO_COEF=1" build/proto_exact_abl/gprs_fuzz
row "exact 128, only the low part (no zero rule, plain sums)" "GPRS_EXACT=128 VER_NO_ZERO=1 VER_NO_COEF=1" build/proto_exact_abl/gprs_fuzz
row "own sketch: empty-row rule at extraction (VER_M6=1)" "VER_M6=1" build/proto_m6/gprs_fuzz
row "own sketch off" - build/proto_m6/gprs_fuzz
row "ledger prototype GPRS_LEDGER=0" "GPRS_LEDGER=0" build/proto_ledger/gprs_fuzz
row "ledger prototype GPRS_LEDGER=1" "GPRS_LEDGER=1" build/proto_ledger/gprs_fuzz
row "ledger prototype GPRS_LEDGER=1 GPRS_LEDGER_WIDEN=1" "GPRS_LEDGER=1 GPRS_LEDGER_WIDEN=1" build/proto_ledger/gprs_fuzz
row "synthesis F6 GPRS_SYN=0" "GPRS_SYN=0" build/proto_syn/gprs_fuzz
row "synthesis F6 GPRS_SYN=3" "GPRS_SYN=3" build/proto_syn/gprs_fuzz
row "engine, oracle solve_tolerance 2e-9 (was 1e-9)" - build/oracle_2e-9/gprs_fuzz
row "engine, oracle solve_tolerance 1e-8" - build/oracle_1e-8/gprs_fuzz
