#!/usr/bin/env bash
# run_rate.sh: the profile parallel_scale with --probing --columns, EVERY seed with the options of the
# failing run (variant(7000268437029): max_rounds 1, max_cascade_passes 2, parallel_bucket_limit 1,
# pivot_growth_limit 1, saved_row_factor 0; drawn switch singleton_cols_early), own seeds, 2 processes
# (a third is left for the foreground work). tri_driver rate prints one RATE-FAIL line per oracle
# failure with its classification. A watchdog ends everything after 14.5 minutes.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
drv="$here/../build/release/tri_driver"
S=7000268437029
each=${1:-30000000}
start=$(date +%s)
( sleep 870; pkill -f "$drv rate" ) > /dev/null 2>&1 &
watchdog=$!
pids=()
for k in 0 1; do
  first=$((9410000000000 + k * 10000000000))
  "$drv" rate "$first" "$each" parallel_scale --probing --columns --variant $S --draw $S \
    > "$here/fixed_$k.txt" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
end=$(date +%s)
echo "fixed options of seed $S: 2 x $each seeds from 9410000000000 and 9420000000000, $((end - start)) s, 2 processes" > "$here/timing.txt"
pkill -P "$watchdog" 2>/dev/null; kill "$watchdog" 2>/dev/null
echo "done in $((end - start)) s"
