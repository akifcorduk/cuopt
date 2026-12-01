#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The lifetime of the block of the state under slow helpers: with --transfer-page-delay the
# page-making of the helpers lasts for the whole call, so a block that goes back to the system
# while they are in it is met by the hook of the resource (units_cut in the report, and the
# backtrace of the unmapping call on the error output, since GPRS_CRASH_REPORT is set).
#   fix_slow.sh <tag> <delay microseconds> <jobs> <set> [<set> ...]    sets: nine dev bench
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
F=$DEPS/results/hybrid/fix
TAG=$1
DELAY=$2
JOBS=$3
shift 3
S=$F/slow_$TAG
BUILD=${BUILD:-m2_hy11}
SRC=$DEPS/src/$BUILD
TOOL=$DEPS/build/$BUILD/device/gprs_presolve_device
FULL=--state-build,device,--start-filters,--device-rounds
mkdir -p "$S/err"
cat > "$S/run_slow.sh" <<WRAP
#!/bin/bash
GPRS_CRASH_REPORT=$S/crash $TOOL "\$@" 2> $S/err/\$\$.txt
code=\$?
cat $S/err/\$\$.txt >&2
if grep -q "unmapped while\|GPRS_CRASH" $S/err/\$\$.txt; then mv $S/err/\$\$.txt $S/err/kept.\$\$.txt; else rm -f $S/err/\$\$.txt; fi
exit \$code
WRAP
chmod +x "$S/run_slow.sh"
SETS=()
for name in "$@"; do
  dir=$DEPS/csr_dumps
  [ "$name" != nine ] && dir=$DEPS/csr_dumps_$name
  SETS+=("$name=$dir")
done
echo "$(date -u +%FT%TZ) SLOW_START $TAG build $BUILD delay $DELAY jobs $JOBS sets $* load $(cut -d' ' -f1-3 /proc/loadavg)"
python3 "$SRC/gpu_presolve/tools/hybrid_step4_run.py" --out "$S/out" --passes 1 --jobs "$JOBS" \
  --side "old=$DEPS/build/m2_hy8/device/gprs_presolve_device,$FULL" \
  --side "plain=$TOOL,$FULL" \
  --side "slow=$S/run_slow.sh,$FULL,--transfer-page-delay,$DELAY" \
  "${SETS[@]}" > "$S/run.log" 2>&1
python3 - "$S/out" <<'PY'
import json, pathlib, sys
for directory in sorted(pathlib.Path(sys.argv[1]).glob("pass1/*")):
    runs = bad = cut = same = same_old = 0
    units = 0
    for p in sorted(directory.glob("*.slow.json")):
        slow = json.load(open(p))
        plain = json.load(open(str(p).replace(".slow.json", ".plain.json")))
        old = json.load(open(str(p).replace(".slow.json", ".old.json")))
        runs += 1
        if "status" not in slow or "status" not in plain:
            bad += 1
            print("BAD", p.name, "exit", slow.get("exit_code"), plain.get("exit_code"), flush=True)
            continue
        n = slow.get("transfer", {}).get("units_cut", 0)
        if n > 0:
            cut += 1
            units += n
            print("CUT", p.name, n, flush=True)
        same += slow.get("hash") == plain.get("hash")
        same_old += plain.get("hash") == old.get("hash")
    print("SET %s: runs %d, without a report %d, with cut units %d (%d units), same hash as without the delay %d, the build without the delay has the hash of the build before the fix (m2_hy8) %d"
          % (directory.name, runs, bad, cut, units, same, same_old), flush=True)
PY
echo "kept error outputs: $(ls "$S/err" | wc -l)"
du -sh "$S/out" | cut -f1
echo "$(date -u +%FT%TZ) SLOW_ENDED $TAG load $(cut -d' ' -f1-3 /proc/loadavg)"
