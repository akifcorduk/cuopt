#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One-off driver of the node checks of the M2 kernels (track "kernels"): builds a commit of the
# fork, then runs the kernel tests on the instance dumps, the test above 2^31 nonzeros, the unit
# tests of every device build, four test processes at once, and the tests of a device library
# that is compiled without --fmad=false, one after the other on the GPU of the slot.
#   driver.sh <full commit>
set -u
DEPS=/home/scratch.acoerduek_sw/gpu_presolve_deps
C=$1
S=${C:0:8}
OUT=$DEPS/results/gpu_s1_m2/kernels
B=$DEPS/build/m2_kernels
SRC=$DEPS/src/m2_kernels
cd "$OUT" || exit 1
say() { echo "$(date -u +%FT%TZ) $*"; }
say "driver: commit $C on $(hostname), GPU $(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -1)"
git -C $DEPS/src/v4 fetch -q origin "$C" || exit 1
git -C $DEPS/src/v4 show "$C:gpu_presolve/tools/m2_build.sh" > m2_build.sh
git -C $DEPS/src/v4 show "$C:gpu_presolve/device/test/run_kernel_dumps.sh" > run_kernel_dumps.sh
bash m2_build.sh kernels "$C" release assert device device_assert device_cccl3 || {
  say "BUILD FAILED"
  exit 1
}
DEV=dev=$DEPS/csr_dumps_dev
BENCH=bench=$DEPS/csr_dumps_bench
BIG=big=$DEPS/csr_dumps
bash run_kernel_dumps.sh $B/device "$OUT" dumps_${S}_release $DEV $BENCH $BIG
bash run_kernel_dumps.sh $B/device_assert "$OUT" dumps_${S}_assert $DEV $BENCH $BIG
INFINITE_TERM=50 bash run_kernel_dumps.sh $B/device "$OUT" dumps_${S}_release_limit50 $DEV $BENCH $BIG
INFINITE_TERM=1e300 bash run_kernel_dumps.sh $B/device "$OUT" dumps_${S}_release_limit1e300 $DEV $BENCH $BIG
bash run_kernel_dumps.sh $B/device_cccl3 "$OUT" dumps_${S}_cccl3 $DEV $BENCH
(cd $B/device && ./fold_test --big) > big_${S}_release.log 2>&1
say "big release: exit $?"
(cd $B/device_assert && ./fold_test --big) > big_${S}_assert.log 2>&1
say "big assert: exit $?"
(cd $B/device && ./fold_test --big 3000000000) > big3e9_${S}_release.log 2>&1
say "big 3e9 release: exit $?"
for b in device device_assert device_cccl3; do
  for t in fold_test singletons_test fills_test device_arrays_test; do
    (cd $B/$b && ./$t) > unit_${S}_${b}_${t}.log 2>&1
    say "$b $t: exit $?: $(tail -1 unit_${S}_${b}_${t}.log)"
  done
done

# Four processes at once on the one GPU.
(cd $B/device && ./fold_test > "$OUT/co_${S}_a.log" 2>&1; echo "exit $?" >> "$OUT/co_${S}_a.log") &
(cd $B/device && ./fold_test > "$OUT/co_${S}_b.log" 2>&1; echo "exit $?" >> "$OUT/co_${S}_b.log") &
(cd $B/device && ./fold_test --dumps $DEPS/csr_dumps_dev/*.csr > "$OUT/co_${S}_c.log" 2>&1; echo "exit $?" >> "$OUT/co_${S}_c.log") &
(cd $B/device && ./fold_test --dumps $DEPS/csr_dumps/hawaiiv10-130.csr $DEPS/csr_dumps/neos-4535459-waipa.csr > "$OUT/co_${S}_d.log" 2>&1; echo "exit $?" >> "$OUT/co_${S}_d.log") &
wait
for x in a b c d; do
  say "four at once, $x: $(tail -2 co_${S}_$x.log | tr '\n' ' ' | cut -c1-330)"
done

# The device library without --fmad=false (the planted fault of the flags check): the header
# compiles with the default contraction of nvcc, and the tests tell whether a bit changes.
N=$B/device_nofmad
rm -rf "$N"
cmake -S $SRC/gpu_presolve/device -B "$N" -G Ninja -DGPRS_HOST_LIBRARY=$B/release/libgprs_host.a \
  -DGPRS_FLAGS_FAULT=no_fmad:gprs_device > nofmad_${S}.configure.log 2>&1 &&
  cmake --build "$N" -j 12 --target fold_test singletons_test > nofmad_${S}.build.log 2>&1
say "no fmad: build exit $?; fold.cu compiled with --fmad=false: $(grep -c 'fmad=false.*fold.cu' "$N/compile_commands.json")"
(cd "$N" && ./fold_test | tail -1 && ./singletons_test | tail -1 &&
  ./fold_test --dumps $DEPS/csr_dumps_dev/*.csr | tail -1 &&
  ctest -R '^flags_check$' 2>&1 | grep -E 'tests (passed|failed)') > nofmad_${S}.log 2>&1
say "no fmad: $(tr '\n' '|' < nofmad_${S}.log | cut -c1-900)"
rm -rf "$N"
say "ALL DONE"
