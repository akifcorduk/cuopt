#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The crash of step 8's stress, made on purpose: the commit before the fix of the warm-up, with
# the hook of the resource switched off by no_hook.patch, and the helpers slowed down by
# --transfer-page-delay. The report of the crash goes to nohook/.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
F=$DEPS/results/hybrid/fix
C=1569a2de31c70601334937dbce7c4dc5ab508c5d
mkdir -p "$F/nohook"
cd "$F" || exit 1
M2_OUT=$F M2_JOBS=24 M2_PATCH=$F/no_hook.patch M2_CTEST_ARGS="-R flags_check" bash m2_build.sh hy10x $C release device > build_hy10x.log 2>&1
grep -a "^20" build_hy10x.log | tail -3
T=$DEPS/build/m2_hy10x/device/gprs_presolve_device
for inst in square47 usafa a2864-99blp; do
  for delay in 20000 0; do
    GPRS_CRASH_REPORT=$F/nohook/crash.$inst.$delay "$T" "$DEPS/csr_dumps/$inst.csr" --json "$F/nohook/$inst.$delay.json" \
      --state-build device --start-filters --device-rounds --transfer-page-delay $delay > /dev/null 2> "$F/nohook/$inst.$delay.err"
    echo "RUN $inst delay $delay exit $?"
  done
done
ls "$F/nohook"
first=$(ls "$F"/nohook/crash.* 2>/dev/null | head -1)
if [ -n "$first" ]; then
  sed -n '1,/^EVENTS/p' "$first"
  sed -n '/^EVENTS/,/^MAPS/p' "$first" | grep -v "array_expected\|unit_locked\|unit_unlocked" | tail -25
  addr=$(head -1 "$first" | sed 's/.*addr 0x\([0-9a-f]*\).*/\1/')
  echo "fault address $addr; the mapping that holds it, if any:"
  python3 - "$first" "$addr" <<'PY'
import sys
a = int(sys.argv[2], 16)
seen = False
for line in open(sys.argv[1]):
    if line.startswith("MAPS"):
        seen = True
        continue
    if not seen or "-" not in line.split(" ")[0]:
        continue
    lo, hi = (int(x, 16) for x in line.split(" ")[0].split("-"))
    if lo <= a < hi:
        print("  ", line.strip())
        break
else:
    print("   none: the address is not mapped")
PY
fi
echo NOHOOK_ENDED
