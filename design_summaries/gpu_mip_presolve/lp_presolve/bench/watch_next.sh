#!/bin/bash
# usage (on the Mac): watch_next.sh <tag> <count>
# Returns when results/<tag>/hpr has more than <count> logs, when the tag is finished, or
# when slot b has no job any more; then prints the newest model's three arms in short.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=$1; have=$2
d=$here/results/$tag
until [ "$(ls "$d/hpr" 2> /dev/null | grep -c "\.log$")" -gt "$have" ] || [ -f "$d/done_three" ] || ! cuopt nodes status 2> /dev/null | grep -q "^b  *[0-9]"; do sleep 60; done
sleep 20
echo "hpr logs: $(ls "$d/hpr" 2> /dev/null | grep -c "\.log$"); node: $(cuopt nodes status 2> /dev/null | grep "^b " | cut -c1-60)"
new=$(ls -t "$d/hpr" 2> /dev/null | grep "\.log$" | head -1 | sed "s/.log$//")
for a in pslp gpu hpr; do
  echo "== $a $new"
  grep -E "Presolved problem|presolve time|GPU presolve call|gpp (status|reduced_|preprocessing_seconds|parse_seconds)|red2mps|^Status|ReducedStatus|Solved with|rror|xception|memory|exit [1-9]|wall" "$d/$a/$new.log" 2> /dev/null | cut -c1-210
done
tail -2 "$d/progress" 2> /dev/null
