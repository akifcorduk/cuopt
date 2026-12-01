#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The nine with four instances side by side, as in the equality pass, every tool with the
# preloaded handler that writes a backtrace; the memory of the GPU is sampled once a second.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
S=$R/stress3_vp648
SRC=$DEPS/src/m2_hy8
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
N=${1:-8}
mkdir -p "$S"
gcc -O1 -g -shared -fPIC -o "$S/segv_bt.so" "$R/segv_bt.c" || { echo "COMPILE_FAILED"; exit 1; }
for t in old new; do
  tool=$DEV; [ $t = old ] && tool=$OLD
  cat > "$S/bt_$t.sh" <<WRAP
#!/bin/bash
SEGV_BT_PREFIX=$S/bt.$t LD_PRELOAD=$S/segv_bt.so exec $tool "\$@"
WRAP
  chmod +x "$S/bt_$t.sh"
done
(while [ ! -f "$S/stop" ]; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; sleep 1; done > "$S/gpu_memory.txt") &
echo "$(date -u +%FT%TZ) STRESS3_START n=$N load $(cut -d' ' -f1-3 /proc/loadavg)"
for i in $(seq 1 "$N"); do
  python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$S/r$i" --passes 1 --jobs 4 \
    --side "base=$S/bt_old.sh,$FULL" \
    --side "off=$S/bt_new.sh,$FULL,--no-device-parallel-rows" \
    --side "on=$S/bt_new.sh,$FULL" \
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
        print("BAD", p.name, "exit", r.get("exit_code"))
print("ROUND", sys.argv[1].rsplit("/", 1)[-1], "runs", n, "without a report", bad)
PY
done
touch "$S/stop"
sleep 2
echo "GPU memory, largest sample (MiB): $(awk '{print $2}' "$S/gpu_memory.txt" | sort -n | tail -1)"
echo "$(date -u +%FT%TZ) STRESS3_ENDED"
