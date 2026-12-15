#!/bin/bash
# usage: setup_node.sh   (inside the container, from this folder)
# Brings a fresh node to the state the benchmarks need, everything on its local disk /tmp/lpp:
#   build      libcuopt, cuopt_cli and the tests in /tmp/lpp/build, with the dependency sources
#              copied from an existing build tree on the scratch (no clones from GitHub)
#   data       the 30 public LPfeas models that are not on the scratch (get_lpfeas.sh)
#   hpr        GPU-Preprocessor at the commit of the first comparison, built with the cuFFT
#              declaration header of hpr_shim/, and the converter red2mps
# Each part writes /tmp/lpp/setup_<part>.log and ends it with a line "<part> rc=<code>".
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
wt=$(cd "$here/.." && pwd)
donor=/home/scratch.acoerduek_sw/cuopt_dev/.wt/presolve-tl-fix/cpp/build_rel/_deps
jobs_n=${PARALLEL_LEVEL:-28}
mkdir -p /tmp/lpp/deps /tmp/lpp/data /tmp/lpp/hpr/shim/include /tmp/lpp/hpr/shim/lib
(
  for n in simde papilo pslp highway dejavu kaminpar kassert gtest; do
    [ -d /tmp/lpp/deps/$n-src ] || cp -a $donor/$n-src /tmp/lpp/deps/
  done
  P=/tmp/lpp/deps
  cd "$wt" && LIBCUOPT_BUILD_DIR=/tmp/lpp/build ./build.sh --host-lineinfo --cache-tool=ccache \
    --cmake-args=\"-DBUILD_MIP_BENCHMARKS=ON -DCPM_simde_SOURCE=$P/simde-src -DFETCHCONTENT_SOURCE_DIR_PAPILO=$P/papilo-src -DFETCHCONTENT_SOURCE_DIR_PSLP=$P/pslp-src -DFETCHCONTENT_SOURCE_DIR_HIGHWAY=$P/highway-src -DFETCHCONTENT_SOURCE_DIR_DEJAVU=$P/dejavu-src -DCPM_KaMinPar_SOURCE=$P/kaminpar-src -DFETCHCONTENT_SOURCE_DIR_KASSERT=$P/kassert-src -DCPM_GTest_SOURCE=$P/gtest-src\" libcuopt
  echo "build rc=$?"
) > /tmp/lpp/setup_build.log 2>&1 &
(
  bash "$here/get_lpfeas.sh" "$here/missing30.txt" /tmp/lpp/data b6cc6cd3f461f0f95073fbe7a31ac37dd11ec5e0d78690e8fb8409f5b0e0b475
  echo "data rc=$?"
) > /tmp/lpp/setup_data.log 2>&1 &
(
  cd /tmp/lpp/hpr || exit 1
  if [ ! -d GPU-Preprocessor ]; then
    GIT_TERMINAL_PROMPT=0 git clone https://github.com/PolyU-IOR/GPU-Preprocessor.git || { echo "hpr rc=clone"; exit 1; }
  fi
  cd GPU-Preprocessor && git checkout -q 664d35619e2fb84c3896aaa72a6b43353fb89fd3 || { echo "hpr rc=checkout"; exit 1; }
  cp "$here/hpr_shim/cufft.h" /tmp/lpp/hpr/shim/include/
  ln -sf /opt/conda/envs/cuopt_dev/lib/libcufft.so.11 /tmp/lpp/hpr/shim/lib/libcufft.so
  # After the cuOpt build, so the two do not share the cores.
  while ! grep -q "^build rc=" /tmp/lpp/setup_build.log 2> /dev/null; do sleep 5; done
  make BUILD_JOBS=$jobs_n CMAKE_ARGS="-DCUDA_cufft_LIBRARY=/tmp/lpp/hpr/shim/lib/libcufft.so -DCMAKE_CUDA_FLAGS=-I/tmp/lpp/hpr/shim/include"
  rc=$?
  g++ -O2 -std=c++17 -o /tmp/lpp/hpr/red2mps "$here/red2mps.cpp" || rc=red2mps
  echo "hpr rc=$rc"
) > /tmp/lpp/setup_hpr.log 2>&1 &
wait
tail -n 1 /tmp/lpp/setup_build.log /tmp/lpp/setup_data.log /tmp/lpp/setup_hpr.log
