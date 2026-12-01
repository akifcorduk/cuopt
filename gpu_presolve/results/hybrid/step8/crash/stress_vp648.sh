#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Repeats the nine with four instances side by side, as the equality pass ran them when two runs
# of the new build ended with SIGSEGV. Sides: the base, the new build with and without the
# sub-step, and the new build under gdb (a backtrace lands in the stderr of the report).
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
S=$R/stress_vp648
SRC=$DEPS/src/m2_hy8
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
N=${1:-5}
mkdir -p "$S"
cat > "$S/gdb_new.sh" <<WRAP
#!/bin/bash
exec gdb -q -batch -ex "set pagination off" -ex run -ex "bt 30" --args $DEV "\$@" 1>&2
WRAP
chmod +x "$S/gdb_new.sh"
echo "$(date -u +%FT%TZ) STRESS_START n=$N load $(cut -d' ' -f1-3 /proc/loadavg)"
for i in $(seq 1 "$N"); do
  python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$S/r$i" --passes 1 --jobs 4 \
    --side "base=$OLD,$FULL" \
    --side "off=$DEV,$FULL,--no-device-parallel-rows" \
    --side "on=$DEV,$FULL" \
    --side "off_g=$S/gdb_new.sh,$FULL,--no-device-parallel-rows" \
    --side "on_g=$S/gdb_new.sh,$FULL" \
    "nine=$DEPS/csr_dumps" > /dev/null 2>&1
  python3 - "$S/r$i" <<'PY'
import json, pathlib, sys
bad = 0
n = 0
for p in sorted(pathlib.Path(sys.argv[1]).glob("pass1/nine/*.json")):
    r = json.load(open(p))
    n += 1
    if "status" not in r:
        bad += 1
        print("BAD", p.name, "exit", r.get("exit_code"), "stderr:", (r.get("stderr") or "")[-1500:].replace("\n", " | "))
print("ROUND", sys.argv[1].rsplit("/", 1)[-1], "runs", n, "without a report", bad)
PY
done
echo "$(date -u +%FT%TZ) STRESS_ENDED"
