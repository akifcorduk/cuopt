#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The probe modes on the node: the 31 testbed instances below 1e7 nonzeros with the status
# instances (csr_dumps_dev, 35 dumps) and the nine above (csr_dumps), one pass per mode, in
# default and in primal-only mode. Restartable: a run that has its .done file is skipped and
# a run that was cut continues after its last finished instance (run_set.py --resume). The
# build and the runs hold the node lock: one locked command for the build, one for all modes
# on the 35 dumps of a kind, and one for every two modes on the nine (a few minutes each;
# other works wait for the same lock, and a waiting command gets it only between two commands
# of the work that holds it).
#
#   node_runs.sh [kind ...]                       kinds: default primal (default: both)
#   node_runs.sh --chunk <set> <kind> <label:mode> ...   one chunk, without the lock (the
#                                                 driver calls itself with it under the lock)
#
# Environment: RUN_TAG (a name: the build goes to a directory of that name inside the build
# directory and the results to one inside the results directory, so that the runs of a later
# commit stand beside the first ones), JOBS_DEV (default 6), JOBS_LARGE (default 3), MODES
# (default below),
# KILL_AFTER (seconds after which an instance is ended and reported as an error, default 600:
# the base needs less than a minute per instance, and a probe that needs far more must not
# hold the lock).

set -u -o pipefail

DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
SRC=$DEPS/src/m0_probe-families/gpu_presolve
BUILD=$DEPS/build/m0_probe-families
OUT=$DEPS/results/gpu_s1_m0/probe-families
if [[ -n "${RUN_TAG:-}" ]]; then
  BUILD=$BUILD/$RUN_TAG
  OUT=$OUT/$RUN_TAG
fi
LOCK=/home/scratch.acoerduek_sw/cuopt_dev/.wt/gpu-presolve/gpu_presolve/tools/with_node_lock.sh
scripts=$SRC/results/gpu_s1_m0/probe-families/scripts
modes="${MODES:-base:0 p2_alias:2 p3_singleton:4 p4_tightening:8 p1_leaders:1 all4:15 p5_c4:232 p5_fused:248}"

say() { echo "$(date -u +%FT%TZ) $*"; }

commit="$(git -C "$SRC" rev-parse HEAD)"

# chunk <set> <kind> <label:mode> ...
chunk() {
  local set="$1" kind="$2"
  shift 2
  local dumps="$DEPS/csr_dumps_dev" jobs="${JOBS_DEV:-6}"
  if [[ "$set" == large9 ]]; then
    dumps="$DEPS/csr_dumps"
    jobs="${JOBS_LARGE:-3}"
  fi
  local flag=()
  if [[ "$kind" == primal ]]; then flag=(--primal); fi
  local entry label mode out code
  for entry in "$@"; do
    label="${entry%%:*}"
    mode="${entry##*:}"
    out="$OUT/${set}_${kind}_${label}.jsonl"
    if [[ -f "$out.done" ]]; then continue; fi
    say "run $set $kind $label (mode $mode, $jobs jobs, load $(cut -d' ' -f1-3 /proc/loadavg))"
    python3 "$scripts/run_set.py" --tool "$BUILD/gprs_presolve" --dumps "$dumps" --out "$out" \
      --mode "$mode" --jobs "$jobs" --resume --kill-after "${KILL_AFTER:-600}" \
      ${flag[@]+"${flag[@]}"} | tail -4
    code=${PIPESTATUS[0]}
    if [[ "$code" == 0 || "$code" == 1 ]]; then
      echo "$commit $code" > "$out.done"
    else
      say "run $set $kind $label ended with code $code; not marked done"
    fi
  done
}

if [[ "${1:-}" == --chunk ]]; then
  shift
  chunk "$@"
  exit 0
fi

kinds=("$@")
if ((${#kinds[@]} == 0)); then kinds=(default primal); fi
mkdir -p "$OUT"
say "node_runs start: $(hostname), $(nproc) cpus, commit $commit"
{
  hostname
  nproc
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  uptime
} > "$OUT/node.txt" 2>&1

if [[ ! -x "$BUILD/gprs_presolve" || "$(cat "$BUILD/built_commit" 2> /dev/null)" != "$commit" ]]; then
  say "build $commit"
  if ! bash "$LOCK" probe-families env JOBS=12 bash "$scripts/build_probe.sh" "$BUILD"; then
    say "build failed"
    exit 1
  fi
  echo "$commit" > "$BUILD/built_commit"
  # Results of another build are not continued.
  if ls "$OUT"/*.jsonl > /dev/null 2>&1; then
    previous="$OUT/previous_$(date -u +%Y%m%dT%H%M%S)"
    mkdir -p "$previous"
    mv "$OUT"/*.jsonl "$previous"/
    mv "$OUT"/*.done "$previous"/ 2> /dev/null
  fi
fi

# The entries of a chunk that still have to run.
pending() {
  local set="$1" kind="$2" entry
  shift 2
  for entry in "$@"; do
    if [[ ! -f "$OUT/${set}_${kind}_${entry%%:*}.jsonl.done" ]]; then echo "$entry"; fi
  done
}

for kind in "${kinds[@]}"; do
  # shellcheck disable=SC2086
  mapfile -t todo < <(pending dev35 "$kind" $modes)
  if ((${#todo[@]} > 0)); then
    bash "$LOCK" probe-families bash "$0" --chunk dev35 "$kind" "${todo[@]}"
  fi
  # shellcheck disable=SC2086
  mapfile -t todo < <(pending large9 "$kind" $modes)
  for ((k = 0; k < ${#todo[@]}; k += 2)); do
    bash "$LOCK" probe-families bash "$0" --chunk large9 "$kind" "${todo[@]:k:2}"
  done
done
say "node_runs end"
