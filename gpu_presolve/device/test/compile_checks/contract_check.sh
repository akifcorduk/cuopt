#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Which options decide whether a product and a sum are fused, on the two sides of a CUDA source
# and in a C++ source (Stage 1 GPU plan, AM-17). One function, a * b + c, is compiled with the
# option lists that the engine's own build and cuOpt's build give a source, and the code is
# read: the host object for fused multiply-add instructions, the PTX of the device function
# for its mnemonics. Nothing is run and the GPU is not used. One JSON line per compile.
#
#   contract_check.sh <work directory> <result file (JSON lines)>

set -u -o pipefail

WORK=${1:?usage: contract_check.sh <work directory> <result file>}
OUT=${2:?usage: contract_check.sh <work directory> <result file>}
mkdir -p "$WORK"
: > "$OUT"
OBJDUMP=$(command -v objdump || g++ -print-prog-name=objdump)

cat > "$WORK/probe.cpp" << 'EOF'
double host_mul_add(double a, double b, double c) { return a * b + c; }
EOF
cat > "$WORK/probe.cu" << 'EOF'
double host_mul_add(double a, double b, double c) { return a * b + c; }
__device__ __noinline__ double device_mul_add(double a, double b, double c) { return a * b + c; }
__global__ void kernel(const double* in, double* out)
{
  out[0] = device_mul_add(in[0], in[1], in[2]);
}
EOF

# Fused multiply-add instructions in the host function of an object.
host_fused() {
  "$OBJDUMP" -d "$1" | awk '/<_Z12host_mul_addddd>:/ {on = 1; next} /^$/ {on = 0} on' |
    grep -c -E 'vfn?m(add|sub)[0-9]*[sp]d'
}

# The floating-point mnemonics of the PTX, as "name count" pairs. The kernel of the probe only
# loads, calls and stores, so they are those of the device function.
device_ptx() {
  grep -o -E '\b(fma|mul|add)(\.rn)?\.f64' "$1" | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $2, $1}'
}

# host <label> <g++ options...>
host() {
  local label=$1 fused accepted=true
  shift
  if g++ "$@" -c "$WORK/probe.cpp" -o "$WORK/probe_host.o" 2> "$WORK/probe_host.err"; then
    fused=$(host_fused "$WORK/probe_host.o")
  else
    accepted=false
    fused=-1
  fi
  printf '{"check": "contract", "compiler": "g++", "source": "C++", "label": "%s", "options": "%s", "accepted": %s, "host_fused_instructions": %s}\n' \
    "$label" "$*" "$accepted" "$fused" >> "$OUT"
}

# cuda <label> <nvcc options...>
cuda() {
  local label=$1 fused=-1 ptx="" accepted=true error=""
  shift
  if nvcc "$@" -c "$WORK/probe.cu" -o "$WORK/probe_cuda.o" 2> "$WORK/probe_cuda.err"; then
    fused=$(host_fused "$WORK/probe_cuda.o")
    if nvcc "$@" -ptx "$WORK/probe.cu" -o "$WORK/probe.ptx" 2>> "$WORK/probe_cuda.err"; then
      ptx=$(device_ptx "$WORK/probe.ptx")
    fi
  else
    accepted=false
    error=$(head -1 "$WORK/probe_cuda.err" | tr -d '"\\' | cut -c1-160)
  fi
  printf '{"check": "contract", "compiler": "nvcc", "source": "CUDA", "label": "%s", "options": "%s", "accepted": %s, "error": "%s", "host_fused_instructions": %s, "device_ptx": "%s"}\n' \
    "$label" "$*" "$accepted" "$error" "$fused" "$ptx" >> "$OUT"
}

x86=()
xc=()
if [ "$(uname -m)" = x86_64 ]; then
  x86=(-march=x86-64-v3)
  xc=(-Xcompiler=-march=x86-64-v3)
fi
cuopt_cxx=(-O3 "${x86[@]}" -fno-math-errno -fno-trapping-math)
cuopt_cuda=(-std=c++20 -O3 --expt-relaxed-constexpr --expt-extended-lambda "${xc[@]}"
  -Xcompiler=-fno-math-errno -Xcompiler=-fno-trapping-math)

# C++ sources.
host "engine build" -std=c++17 -O2 -mfma -ffp-contract=off
host "engine build without its option" -std=c++17 -O2 -mfma
host "cuOpt, a source of its own" -std=gnu++20 "${cuopt_cxx[@]}"
host "cuOpt, an engine source" -std=gnu++20 "${cuopt_cxx[@]}" -ffp-contract=off
host "cuOpt options in the ISO dialect" -std=c++20 "${cuopt_cxx[@]}"

# CUDA sources.
cuda "engine device build" -std=c++17 -O3 --fmad=false -Xcompiler=-ffp-contract=off
cuda "nvcc defaults" -std=c++17 -O3
cuda "cuOpt, a CUDA source today" "${cuopt_cuda[@]}"
cuda "cuOpt with the engine's per-source option, nvcc alone" "${cuopt_cuda[@]}" -ffp-contract=off
# CMake calls nvcc with -forward-unknown-to-host-compiler: the option then reaches g++.
cuda "cuOpt with the engine's per-source option, as CMake calls nvcc" \
  -forward-unknown-to-host-compiler "${cuopt_cuda[@]}" -ffp-contract=off
cuda "the same with --fmad=false" \
  -forward-unknown-to-host-compiler "${cuopt_cuda[@]}" -ffp-contract=off --fmad=false
cuda "cuOpt with --fmad=false" "${cuopt_cuda[@]}" --fmad=false
cuda "cuOpt with --fmad=false and -Xcompiler=-ffp-contract=off" "${cuopt_cuda[@]}" --fmad=false \
  -Xcompiler=-ffp-contract=off
cuda "cuOpt debug build (-G) today" -std=c++20 -G -O0 --expt-relaxed-constexpr \
  --expt-extended-lambda "${xc[@]}" -Xcompiler=-fno-math-errno
cat "$OUT"
