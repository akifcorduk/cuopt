#!/usr/bin/env bash
# run_rate.sh: the profile parallel_scale with --switches --probing on own seeds, 4 processes.
#   part "plain": the options of the campaign (variant and drawn switches of each seed).
#   part "off":   the same with GPRS_FUZZ_OFF=row_rules (the row rules off for every seed), which
#                 is the one setting the failure needs.
# GPRS_FUZZ_LIST=1 prints one LIST line per failure. A watchdog ends everything after 14 minutes.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fuzz="$here/../build/release/gprs_fuzz"
plain_first=8100000000000; plain_each=9000000
off_first=8200000000000;   off_each=16000000
start=$(date +%s)
( sleep 840; pkill -f "$fuzz" ) > /dev/null 2>&1 &
watchdog=$!
pids=()
for k in 0 1 2 3; do
  first=$((plain_first + k * plain_each))
  GPRS_FUZZ_LIST=1 "$fuzz" "$first" "$plain_each" --switches --probing --profile parallel_scale \
    > "$here/plain_$k.txt" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
mid=$(date +%s)
echo "plain: $((4 * plain_each)) seeds from $plain_first, $((mid - start)) s" > "$here/timing.txt"
pids=()
for k in 0 1 2 3; do
  first=$((off_first + k * off_each))
  GPRS_FUZZ_LIST=1 GPRS_FUZZ_OFF=row_rules "$fuzz" "$first" "$off_each" --switches --probing \
    --profile parallel_scale > "$here/off_$k.txt" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
end=$(date +%s)
echo "off: $((4 * off_each)) seeds from $off_first, $((end - mid)) s" >> "$here/timing.txt"
pkill -P "$watchdog" 2>/dev/null; kill "$watchdog" 2>/dev/null
echo "done in $((end - start)) s"
