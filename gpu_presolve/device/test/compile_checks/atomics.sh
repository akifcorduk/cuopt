#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Which integer atomics nvcc has for which integer type (Stage 1 GPU plan, AM-16 and AM-33 (f)).
# For every pair of a type and an atomic a kernel of one line is compiled; for the pairs add,
# or, min and compare-and-swap that compile, atomic_run.cu is built and run: many threads on
# few cells against a host loop.
#
#   atomics.sh <work directory> <result file (JSON lines)> [nvcc -arch value, default native]
#
# Uses the GPU for the runs: call it under tools/with_node_lock.sh.

set -u -o pipefail

WORK=${1:?usage: atomics.sh <work directory> <result file> [arch]}
OUT=${2:?usage: atomics.sh <work directory> <result file> [arch]}
ARCH=${3:-native}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$WORK"
: > "$OUT"

types=("signed char" "unsigned char" "short" "unsigned short" "int" "unsigned int"
  "long long" "unsigned long long")
ops=(atomicAdd atomicSub atomicExch atomicMin atomicMax atomicAnd atomicOr atomicXor atomicCAS)

for type_id in "${!types[@]}"; do
  type=${types[$type_id]}
  tag=${type// /_}
  for op in "${ops[@]}"; do
    src=$WORK/${tag}_$op.cu
    if [ "$op" = atomicCAS ]; then
      call="atomicCAS(cell, value, value)"
    else
      call="$op(cell, value)"
    fi
    printf '__global__ void kernel(%s* cell, %s value) { %s; }\n' "$type" "$type" "$call" > "$src"
    if nvcc -std=c++17 -arch="$ARCH" -c "$src" -o "$WORK/${tag}_$op.o" 2> "$WORK/${tag}_$op.err"; then
      compiles=true
      error=""
    else
      compiles=false
      error=$(grep -m1 -i "error" "$WORK/${tag}_$op.err" | sed 's/^[^:]*:[0-9()]*: *//' |
        tr -d '"\\' | cut -c1-160)
    fi
    printf '{"check": "atomic_compile", "arch": "%s", "type": "%s", "op": "%s", "compiles": %s, "error": "%s"}\n' \
      "$ARCH" "$type" "$op" "$compiles" "$error" >> "$OUT"
    # The run, for the four that the plan asks about.
    case $op in
      atomicAdd) run=add ;;
      atomicOr) run=or ;;
      atomicMin) run=min ;;
      atomicCAS) run=cas ;;
      *) run="" ;;
    esac
    if [ "$compiles" = true ] && [ -n "$run" ]; then
      bin=$WORK/run_${tag}_$run
      if nvcc -std=c++17 -arch="$ARCH" -O2 -DATOMIC_TYPE_ID="$type_id" -DATOMIC_OP="$run" \
        "$HERE/atomic_run.cu" -o "$bin" 2> "$bin.err"; then
        "$bin" >> "$OUT" || true
      else
        printf '{"check": "atomic_run", "type": "%s", "op": "%s", "built": false}\n' \
          "$type" "$run" >> "$OUT"
      fi
    fi
  done
done
echo "atomics: $(grep -c atomic_compile "$OUT") pairs compiled or refused," \
  "$(grep -c '"cells_that_differ": 0}' "$OUT") runs equal to the host," \
  "$(grep atomic_run "$OUT" | grep -vc '"cells_that_differ": 0}') runs not"
