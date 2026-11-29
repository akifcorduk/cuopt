#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The timing run after M0 (branch m0b/batch-time): what runs after the main series of
# tools/m0b_node.sh, when the clock has room.
#
#   M0B_NODE=<node> M0B_UNTIL=<HH:MM> m0b_extras.sh       (inside the container; detached)
#
# Waits until no driver of the main series is left. Then, untimed and several processes at a
# time: the cap sweep on the 31 and the nine, and gprs_strength on the instances whose hashes
# differ between O and B. Then, timed under the node lock, one process at a time: mode 239
# taken apart (P, O, F15, F224, B) in five passes on the 240 and the 31 and (O, F15, F224, B)
# in three passes on the nine.

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$DEPS/results/gpu_s1_m0b
export M0B_NODE=${M0B_NODE:-unknown}
until_flag=()
if [[ -n "${M0B_UNTIL:-}" ]]; then until_flag=(--until "$M0B_UNTIL"); fi

say() { echo "$(date -u +%FT%TZ) $*"; }

while pgrep -f "m0b_node.sh" > /dev/null; do sleep 20; done
say "extras: start on $M0B_NODE ($(hostname)), load $(cut -d' ' -f1-3 /proc/loadavg)"
cd "$TOOLS" || exit 1
python3 m0b_cap.py sweep --set dev31 --jobs 8
python3 m0b_cap.py sweep --set large9 --jobs 6
python3 m0b_cap.py differ --set bench240 --jobs 8
python3 m0b_cap.py differ --set dev31 --jobs 3
python3 m0b_cap.py differ --set large9 --jobs 3
for f in "$OUT"/cap/sweep*.runs.jsonl; do python3 m0b_time.py compact --file "$f"; done
say "extras: the untimed part has ended, load $(cut -d' ' -f1-3 /proc/loadavg)"
sleep 60
for set in bench240m dev31m large9m; do
  python3 m0b_time.py drive --set "$set" ${until_flag[@]+"${until_flag[@]}"}
  say "extras: $set exit code $?, load $(cut -d' ' -f1-3 /proc/loadavg)"
done
say "extras: end"
