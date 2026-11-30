#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The nine without the process-wide malloc setting (what a library caller gets), two passes.
set -u -o pipefail
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
R=$DEPS/results/hybrid/combined
B=$DEPS/build/m2_hy56
SRC=$DEPS/src/m2_hy56
HOST=$B/release/gprs_presolve
E=$B/device/gprs_presolve_device,--state-build,device,--start-filters,--device-rounds
echo "$(date -u +%FT%TZ) API_CASE_START load $(cut -d' ' -f1-3 /proc/loadavg)"
python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$R/api_spr0417" --passes 2 --jobs 1 \
  --side "cpu=$HOST,--no-hash" \
  --side "cpu_lib_huge=$HOST,--huge-pages,--no-malloc-huge-pages,--no-hash" \
  --side "full=$E,--no-hash" \
  --side "full_lib_huge=$E,--no-malloc-huge-pages,--no-hash" \
  --side "full_no_huge=$E,--no-huge-pages,--no-malloc-huge-pages,--no-hash" \
  "nine=$DEPS/csr_dumps"
echo "$(date -u +%FT%TZ) run exit $?"
python3 - "$R/api_spr0417" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
best = {}
for f in root.glob("pass*/nine/*.json"):
    name, side = f.name[:-5].rsplit(".", 1)
    r = json.load(open(f))
    k = (side, name)
    v = (r["seconds"], r.get("malloc_huge_pages"), r["status"], r["reduced"]["nnz"])
    if k not in best or v[0] < best[k][0]:
        best[k] = v
for side in ("cpu", "cpu_lib_huge", "full", "full_lib_huge", "full_no_huge"):
    rows = {n: v for (s, n), v in best.items() if s == side}
    print("%-14s n=%d sum %.3f s malloc_huge %s nnz %d" % (side, len(rows), sum(v[0] for v in rows.values()), sorted(set(str(v[1]) for v in rows.values())), sum(v[3] for v in rows.values())))
    print("   " + "  ".join("%s %.3f" % (n[:14], rows[n][0]) for n in sorted(rows)))
PY
echo "$(date -u +%FT%TZ) API_CASE_ENDED"
