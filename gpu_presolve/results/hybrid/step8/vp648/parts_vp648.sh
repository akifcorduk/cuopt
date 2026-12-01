#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# What the part "block" of the locked transfer mode is worth (the helpers make the pages of the
# whole block of the state): the base and the new build with all parts and without that part.
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/step8
SRC=$DEPS/src/m2_hy8
FULL=--state-build,device,--start-filters,--device-rounds
OLD=$DEPS/build/m2_hy7/device/gprs_presolve_device
DEV=$DEPS/build/m2_hy8/device/gprs_presolve_device
echo "$(date -u +%FT%TZ) PARTS_START load $(cut -d' ' -f1-3 /proc/loadavg)"
python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$R/parts_vp648" --passes 3 --jobs 1 \
  --side "e2=$OLD,$FULL,--no-hash" \
  --side "e2b=$OLD,$FULL,--no-hash,--transfer-parts,15" \
  --side "p=$DEV,$FULL,--no-hash" \
  --side "pb=$DEV,$FULL,--no-hash,--transfer-parts,15" \
  "nine=$DEPS/csr_dumps" "dev=$DEPS/csr_dumps_dev" "bench=$DEPS/csr_dumps_bench"
python3 - "$R/parts_vp648" <<'PY' | tee "$R/parts_vp648.txt"
import json, pathlib, sys
best = {}
bad = 0
for p in sorted(pathlib.Path(sys.argv[1]).glob("pass*/*/*.json")):
    r = json.load(open(p))
    name, side = p.name[: -len(".json")].rsplit(".", 1)
    if "status" not in r:
        bad += 1
        continue
    d = r.get("device_rounds") or {}
    s = d["seconds"] + d["engine_seconds"] if d.get("ran") else r["seconds"]
    key = (p.parent.name, name, side)
    best[key] = min(best.get(key, 1e30), s)
print("runs without a report:", bad)
print("seconds (result_t::seconds, the smallest of three passes per instance); e2b and pb: --transfer-parts 15 (without the part block)")
print("%-8s %5s %9s %9s %9s %9s" % ("set", "n", "e2", "e2b", "p", "pb"))
for st in ("nine", "dev", "bench"):
    names = sorted({k[1] for k in best if k[0] == st})
    print("%-8s %5d %9.3f %9.3f %9.3f %9.3f" % ((st, len(names)) + tuple(sum(best[(st, n, s)] for n in names) for s in ("e2", "e2b", "p", "pb"))))
names = sorted({k[1] for k in best if k[0] == "nine"})
for n in names:
    print("  %-22s %9.3f %9.3f %9.3f %9.3f" % ((n,) + tuple(best[("nine", n, s)] for s in ("e2", "e2b", "p", "pb"))))
PY
echo "$(date -u +%FT%TZ) PARTS_ENDED load $(cut -d' ' -f1-3 /proc/loadavg)"
