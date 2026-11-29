#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The checks of the merged M2 branch gpu-m2/a on the node, after tools/m2_build.sh a <commit>.
# A finished step leaves <step>.done in the result directory and is skipped by a later start.
#   node_checks.sh [step ...]
set -u -o pipefail
D=/home/scratch.acoerduek_sw/gpu_presolve_deps
B=$D/build/m2_a
S=$D/src/m2_a/gpu_presolve
R=${A_OUT:-$D/results/gpu_s1_m2/a}
mkdir -p "$R"
say() { echo "$(date -u +%FT%TZ) $*"; }

step() { # <name> <command...>
  local name=$1 code
  shift
  if [[ -e $R/$name.done ]]; then
    say "$name: done before"
    return 0
  fi
  say "$name: start"
  "$@" > "$R/$name.log" 2>&1
  code=$?
  say "$name: exit $code"
  ((code == 0)) && : > "$R/$name.done"
  return "$code"
}

dumps() { # <device build> <tag>
  REPEAT=3 bash "$S/device/test/run_kernel_dumps.sh" "$B/$1" "$R/dumps" "$2" \
    bench240=$D/csr_dumps_bench dev35=$D/csr_dumps_dev large9=$D/csr_dumps
}

memory() {
  local code=0 build status
  for build in device device_assert; do
    "$B/$build/state_build_test" --memory
    status=$?
    echo "$build state_build_test --memory: exit $status"
    ((status != 0)) && code=1
  done
  for build in device device_assert; do
    "$B/$build/state_build_test" > "$R/state_build_test.$build.txt" 2>&1
    status=$?
    echo "$build state_build_test: exit $status; $(tail -1 "$R/state_build_test.$build.txt")"
    ((status != 0)) && code=1
  done
  return $code
}

bench() {
  local code=0 name status kind
  mkdir -p "$R/bench"
  for name in fastxgemm-n2r6s0t2 rail02 square41; do
    "$B/device/state_build_bench" "$D/csr_dumps_bench/$name.csr" "$R/bench/$name.json" --reps 3 \
      --host-reps 3
    status=$?
    echo "bench $name: exit $status"
    ((status != 0)) && code=1
  done
  for kind in reverse_column drop_lock; do
    "$B/device/state_build_bench" "$D/csr_dumps_bench/rail02.csr" \
      "$R/bench/rail02.fault_$kind.json" --fault $kind --transfers pageable --no-spmv --reps 2 \
      --host-reps 1
    status=$?
    echo "fault $kind: exit $status (3 expected)"
    ((status != 3)) && code=1
  done
  "$B/device_assert/state_build_bench" "$D/csr_dumps_bench/rail02.csr" \
    "$R/bench/rail02.assert.json" --reps 2 --host-reps 1 --no-spmv
  status=$?
  echo "bench rail02 in the assertion build: exit $status"
  ((status != 0)) && code=1
  return $code
}

# The host tool's state flags on Linux, and the device variants of the host tools (which hold no
# device code yet) against the host tools.
tools() {
  local code=0 t=$B/release/gprs_presolve d=$D/csr_dumps_bench name status a b
  mkdir -p "$R/tools"
  "$t" "$d/rail02.csr" --state-build device > "$R/tools/device_flag.txt" 2>&1
  status=$?
  echo "host tool --state-build device: exit $status (2 expected); $(tail -1 "$R/tools/device_flag.txt")"
  ((status != 2)) && code=1
  for name in fastxgemm-n2r6s0t2 rail02 square41; do
    "$t" "$d/$name.csr" --json "$R/tools/$name.host.json" --phase-hashes > /dev/null 2>&1
    echo "host tool $name: exit $?"
    "$t" "$d/$name.csr" --json "$R/tools/$name.huge.json" --phase-hashes --huge-pages \
      > /dev/null 2>&1
    echo "host tool --huge-pages $name: exit $?"
    "$B/device/gprs_presolve_device" "$d/$name.csr" --json "$R/tools/$name.device_tool.json" \
      --phase-hashes > /dev/null 2>&1
    echo "gprs_presolve_device $name: exit $?"
  done
  python3 - "$R/tools" << 'EOF' || code=1
import json
import sys
from pathlib import Path

bad = 0
for host in sorted(Path(sys.argv[1]).glob("*.host.json")):
    name = host.name[: -len(".host.json")]
    h = json.load(open(host))
    for kind in ("huge", "device_tool"):
        o = json.load(open(host.with_name("%s.%s.json" % (name, kind))))
        same = all(h.get(k) == o.get(k) for k in ("status", "hash", "build_hash", "phase_hashes"))
        bad += not same
        sb = o.get("state_build", {})
        print(
            "%s %s: status, hash, build_hash and %d phase hashes equal to the host tool: %s; "
            "built_by %s, memory_path %s, huge_bytes_asked %s"
            % (
                name,
                kind,
                len(h.get("phase_hashes") or []),
                same,
                sb.get("built_by"),
                sb.get("memory_path"),
                sb.get("huge_bytes_asked"),
            )
        )
sys.exit(1 if bad else 0)
EOF
  for name in gprs_presolve gprs_ident; do
    a=$(sha256sum "$B/release/$name" | cut -d' ' -f1)
    b=$(sha256sum "$B/device/${name}_device" | cut -d' ' -f1)
    echo "$name: host $a, device variant $b"
  done
  grep -n "AnonHugePages\|huge" "$B/release.tests.log" | head -5
  return $code
}

# The reduced-model results of the merged host tool against a host tool of the base's sources
# on the node (GCC, Linux): the 240 and the 35 of csr_dumps_dev, default and primal-only.
ident() {
  local code=0 base=$D/build/m2_build/release/gprs_presolve mine=$B/release/gprs_presolve set
  echo "base tool: $base, source tree at $(git -C $D/src/m2_build rev-parse HEAD)"
  echo "host sources of that tree against 68e68fe5e:"
  git -C $D/src/m2_build diff --stat 68e68fe5eceeab783c5054b2a0ee3ce284092900 HEAD -- \
    gpu_presolve/src gpu_presolve/include gpu_presolve/tools/gprs_presolve.cpp \
    gpu_presolve/tools/option_flags.hpp gpu_presolve/CMakeLists.txt
  echo "(end of the difference)"
  run() { # <side> <tool> <set> <args...>
    local side=$1 tool=$2 name=$3
    shift 3
    python3 "$S/tools/run_engine.py" --tool "$tool" --reps 1 --jobs 8 \
      --out "$R/ident/$side/$name" "$@" > "$R/ident/$side.$name.log" 2>&1
    echo "$side $name: exit $?"
  }
  mkdir -p "$R/ident"
  for side in base mine; do
    tool=$base
    [[ $side == mine ]] && tool=$mine
    run $side "$tool" b240_default --dumps $D/csr_dumps_bench \
      --testbed "$S/testbed/benchmark240.json" --set all
    run $side "$tool" b240_primal --dumps $D/csr_dumps_bench \
      --testbed "$S/testbed/benchmark240.json" --set all --tool-arg=--primal-only
    run $side "$tool" dev_default --dumps $D/csr_dumps_dev --set dev
    run $side "$tool" dev_primal --dumps $D/csr_dumps_dev --set dev --tool-arg=--primal-only
    run $side "$tool" status_default --dumps $D/csr_dumps_dev --set status
    run $side "$tool" status_primal --dumps $D/csr_dumps_dev --set status --tool-arg=--primal-only
  done
  for set in b240_default b240_primal dev_default dev_primal status_default status_primal; do
    echo "== mine/$set against base/$set"
    python3 "$S/tools/compare_runs.py" "$R/ident/base/$set" "$R/ident/mine/$set" | tail -3
    [[ ${PIPESTATUS[0]} -ne 0 ]] && code=1
  done
  return $code
}

# The review driver of the kernels (device/test/kernels_attack.cpp: its own models, device blocks
# and comparison), built with the compile and link line of fold_test of the release device build.
attack() {
  local code=0 status exe=$B/attack/kernels_attack set name dir
  mkdir -p "$B/attack"
  bash "$S/device/test/build_kernels_attack.sh" "$B/device" "$S/device/test/kernels_attack.cpp" \
    "$exe" || return 1
  "$exe" selfcheck
  status=$?
  echo "kernels_attack selfcheck: exit $status"
  ((status != 0)) && code=1
  "$exe" models > "$R/attack_models.txt" 2>&1
  status=$?
  echo "kernels_attack models: exit $status; $(tail -1 "$R/attack_models.txt")"
  ((status != 0)) && code=1
  for set in bench240=$D/csr_dumps_bench dev35=$D/csr_dumps_dev large9=$D/csr_dumps; do
    name=${set%%=*}
    dir=${set#*=}
    "$exe" dumps --runs 1 "$dir"/*.csr > "$R/attack_dumps.$name.txt" 2>&1
    status=$?
    echo "kernels_attack dumps $name: exit $status; $(tail -1 "$R/attack_dumps.$name.txt")"
    ((status != 0)) && code=1
  done
  return $code
}

say "start on $(hostname): source $(git -C $D/src/m2_a rev-parse HEAD), ended file: '$(cat $D/results/gpu_s1_m2/a/m2_a.ended 2> /dev/null)', results in $R"
say "GPU: $(nvidia-smi --query-gpu=name,uuid,memory.used --format=csv,noheader)"
steps=("$@")
((${#steps[@]} == 0)) && steps=(dumps_run1 memory bench tools dumps_run2 dumps_run3 dumps_assert ident attack dumps_cccl3)
for s in "${steps[@]}"; do
  case $s in
    dumps_run1) step dumps_run1 dumps device run1 ;;
    dumps_run2) step dumps_run2 dumps device run2 ;;
    dumps_run3) step dumps_run3 dumps device run3 ;;
    dumps_assert) step dumps_assert dumps device_assert assert1 ;;
    memory) step memory memory ;;
    bench) step bench bench ;;
    tools) step tools tools ;;
    ident) step ident ident ;;
    attack) step attack attack ;;
    dumps_cccl3) step dumps_cccl3 dumps device_cccl3 cccl3 ;;
    *) say "unknown step $s" ;;
  esac
done
say "end"
