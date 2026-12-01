#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The nine with four instances side by side, as in the equality pass of step 8, for the build
# before the fix of the transfer layer (m2_hy8, with the preloaded handler) and the build with
# it (m2_hy9, with GPRS_CRASH_REPORT, which also switches the events on).
#   fix_stress.sh <tag> <rounds> [<side> ...]      sides: hy8 fix (default both)
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
F=$DEPS/results/hybrid/fix
TAG=$1
N=$2
shift 2
SIDES=${*:-hy8 fix}
S=$F/stress_$TAG
BUILD_FIX=${BUILD_FIX:-m2_hy9}
SRC=$DEPS/src/$BUILD_FIX
FULL=--state-build,device,--start-filters,--device-rounds
mkdir -p "$S/err"
gcc -O1 -g -shared -fPIC -o "$S/segv_bt.so" "$DEPS/results/hybrid/step8/segv_bt.c" || { echo "COMPILE_FAILED"; exit 1; }
cat > "$S/run_hy8.sh" <<WRAP
#!/bin/bash
SEGV_BT_PREFIX=$S/bt.hy8 LD_PRELOAD=$S/segv_bt.so exec $DEPS/build/m2_hy8/device/gprs_presolve_device "\$@"
WRAP
cat > "$S/run_fix.sh" <<WRAP
#!/bin/bash
GPRS_CRASH_REPORT=$S/crash.fix $DEPS/build/$BUILD_FIX/device/gprs_presolve_device "\$@" 2> $S/err/\$\$.txt
code=\$?
cat $S/err/\$\$.txt >&2
if grep -q "unmapped while\|GPRS_CRASH" $S/err/\$\$.txt; then mv $S/err/\$\$.txt $S/err/kept.\$\$.txt; else rm -f $S/err/\$\$.txt; fi
exit \$code
WRAP
chmod +x "$S/run_hy8.sh" "$S/run_fix.sh"
ARGS=()
for side in $SIDES; do ARGS+=(--side "$side=$S/run_$side.sh,$FULL"); done
echo "$(date -u +%FT%TZ) STRESS_START $TAG fixed build $BUILD_FIX rounds $N sides $SIDES load $(cut -d' ' -f1-3 /proc/loadavg)"
for i in $(seq 1 "$N"); do
  [ -f "$S/stop" ] && break
  python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$S/r$i" --passes 1 --jobs 4 \
    "${ARGS[@]}" "nine=$DEPS/csr_dumps" > /dev/null 2>&1
  python3 - "$S/r$i" <<'PY'
import json, pathlib, sys
runs = {}
for p in sorted(pathlib.Path(sys.argv[1]).glob("pass1/nine/*.json")):
    inst, side, _ = p.name.rsplit(".", 2)
    r = json.load(open(p))
    c = runs.setdefault(side, [0, 0, 0])
    c[0] += 1
    if "status" not in r:
        c[1] += 1
        print("BAD", p.name, "exit", r.get("exit_code"), flush=True)
    elif r.get("transfer", {}).get("units_cut", 0) > 0:
        c[2] += 1
        print("CUT", p.name, r["transfer"]["units_cut"], flush=True)
print("ROUND", sys.argv[1].rsplit("/", 1)[-1],
      " ".join("%s runs %d bad %d cut %d" % (s, *c) for s, c in sorted(runs.items())), flush=True)
PY
  # The reports of a round are not kept: the scratch is nearly full.
  rm -rf "$S/r$i"
done
echo "$(date -u +%FT%TZ) STRESS_ENDED $TAG load $(cut -d' ' -f1-3 /proc/loadavg)"
