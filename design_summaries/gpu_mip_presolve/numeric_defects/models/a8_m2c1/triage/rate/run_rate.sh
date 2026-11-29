#!/usr/bin/env bash
# run_rate.sh <name> <first seed> <count> [family to switch off]: the binary profile with the flags of
# the failing run (--switches --probing --columns); lists every oracle failure (GPRS_FUZZ_LIST).
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="$1"; first="$2"; count="$3"; off="${4:-}"
start=$(date +%s)
if [[ -n "$off" ]]; then export GPRS_FUZZ_OFF="$off"; fi
GPRS_FUZZ_LIST=1 "$here/../build/release/gprs_fuzz" "$first" "$count" --switches --probing --columns --profile binary > "$here/$name.txt" 2>&1
code=$?
end=$(date +%s)
echo "exit $code seconds $((end - start)) first $first count $count off '${off}'" > "$here/$name.done"
