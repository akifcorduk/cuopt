# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Device side of the GPU MIP presolve: CUDA, cuSPARSE and CCCL (Thrust, CUB); no cuOpt, no rmm.
# It builds against the headers of the host engine and links its library, which is built by
# the host project (../CMakeLists.txt) and stays free of CUDA.
#   cmake -S gpu_presolve/device -B <build dir> -G Ninja \
#     [-DGPRS_HOST_LIBRARY=<libgprs_host.a>] [-DCCCL_DIR=<dir of cccl-config.cmake>] \
#     [-DGPRS_ASSERT=ON]
#   cmake --build <build dir> && ctest --test-dir <build dir>
# Without CCCL_DIR the CCCL that ships with the CUDA toolkit is used.
# With GPRS_ASSERT the gprs_assert of this library and of the host headers are compiled in, and
# GPRS_HOST_LIBRARY must be the host library built with GPRS_ASSERT as well.

cmake_minimum_required(VERSION 3.26 FATAL_ERROR)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gprs_device LANGUAGES CXX CUDA)

option(GPRS_ASSERT "Compile gprs_assert in" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# As the host project: the host loops of the bench tool are compiled like the engine.
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(GPRS_HOST_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    CACHE PATH "Headers of the host engine")
if(GPRS_ASSERT)
  set(GPRS_HOST_BUILD gprs_host_assert)
else()
  set(GPRS_HOST_BUILD gprs_host)
endif()
set(GPRS_HOST_LIBRARY
    "/home/scratch.acoerduek_sw/gpu_presolve_deps/build/${GPRS_HOST_BUILD}/libgprs_host.a"
    CACHE FILEPATH "Library of the host engine, built with the same GPRS_ASSERT")

find_package(CUDAToolkit REQUIRED)
find_package(CCCL CONFIG REQUIRED
             HINTS "${CUDAToolkit_TARGET_DIR}" "${CUDAToolkit_LIBRARY_DIR}/cmake"
                   "${CUDAToolkit_LIBRARY_ROOT}/lib/cmake")
find_package(Threads REQUIRED)

add_library(gprs_host STATIC IMPORTED)
set_target_properties(gprs_host PROPERTIES
                      IMPORTED_LOCATION "${GPRS_HOST_LIBRARY}"
                      INTERFACE_INCLUDE_DIRECTORIES "${GPRS_HOST_INCLUDE_DIR}")
if(GPRS_ASSERT)
  set_target_properties(gprs_host PROPERTIES INTERFACE_COMPILE_DEFINITIONS GPRS_ASSERT=1)
endif()

add_library(gprs_device STATIC src/state_build.cu)
target_include_directories(gprs_device PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(gprs_device PRIVATE --fmad=false -Xcompiler=-ffp-contract=off)
target_link_libraries(gprs_device PUBLIC gprs_host PRIVATE CCCL::CCCL CUDA::cusparse CUDA::cudart)

# -ffp-contract=off and -mfma are the public options of the host library (../CMakeLists.txt).
add_executable(state_build_bench bench/state_build_bench.cpp)
target_compile_options(state_build_bench PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(state_build_bench PRIVATE -mfma)
endif()
target_link_libraries(state_build_bench PRIVATE gprs_device CUDA::cudart Threads::Threads)

add_executable(state_build_test test/state_build_test.cpp)
target_compile_options(state_build_test PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(state_build_test PRIVATE -mfma)
endif()
target_link_libraries(state_build_test PRIVATE gprs_device CUDA::cudart)

enable_testing()
add_test(NAME state_build_test COMMAND state_build_test)

# The bit test of the shared arithmetic (Stage 1 GPU plan, M0): test/value_bits_test.cpp runs
# the value functions of the engine's headers on the host and on the device and compares the
# result bits. One executable per way of compiling the two sides:
#   gprs_bits_test(<name> DEVICE <nvcc options> HOST <host options>
#                  [STANDARD <c++ standard>] [GNU_EXTENSIONS] [ARCHITECTURE <sm number>]
#                  [DEVICE_DEFINITIONS <definitions of the device side>])
# test/bits_device.cu is compiled with the nvcc options, test/bits_host.cpp and the test itself
# with the host options. The names of the two sides in the output are the options.
# GNU_EXTENSIONS: the GNU dialect of the standard, as cuOpt's build has it (it leaves
# CMAKE_CXX_EXTENSIONS at CMake's default). g++ 14 fuses a product and a sum of C++ code in
# either dialect unless it is told not to (compile_checks/contract_check.sh).
function(gprs_bits_test name)
  cmake_parse_arguments(BITS "GNU_EXTENSIONS" "STANDARD;ARCHITECTURE"
                        "DEVICE;HOST;DEVICE_DEFINITIONS" ${ARGN})
  string(REPLACE ";" " " device_text "${BITS_DEVICE}")
  string(REPLACE ";" " " host_text "${BITS_HOST}")
  if(NOT device_text)
    set(device_text "no option: the defaults of nvcc")
  endif()
  if(NOT BITS_STANDARD)
    set(BITS_STANDARD 17)
  endif()
  add_library(${name}_device STATIC test/bits_device.cu)
  target_compile_options(${name}_device PRIVATE ${BITS_DEVICE})
  target_compile_definitions(${name}_device PRIVATE "GPRS_BITS_DEVICE=\"nvcc ${device_text}\""
                             ${BITS_DEVICE_DEFINITIONS})
  target_link_libraries(${name}_device PUBLIC gprs_host PRIVATE CUDA::cudart)
  add_executable(${name} test/value_bits_test.cpp test/bits_host.cpp)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Werror ${BITS_HOST})
  target_compile_definitions(${name} PRIVATE "GPRS_BITS_HOST=\"${host_text}\"")
  target_link_libraries(${name} PRIVATE ${name}_device gprs_host CUDA::cudart)
  set_target_properties(${name} ${name}_device PROPERTIES
                        CXX_STANDARD ${BITS_STANDARD} CUDA_STANDARD ${BITS_STANDARD}
                        CXX_EXTENSIONS ${BITS_GNU_EXTENSIONS}
                        CUDA_EXTENSIONS ${BITS_GNU_EXTENSIONS})
  if(BITS_ARCHITECTURE)
    set_target_properties(${name}_device PROPERTIES CUDA_ARCHITECTURES ${BITS_ARCHITECTURE})
  endif()
endfunction()

# The options of the host engine (../CMakeLists.txt): -O2 from the build type.
set(GPRS_BITS_HOST_ENGINE -O2 -ffp-contract=off)
# What cpp/CMakeLists.txt of cuOpt gives an engine source in a release build without
# assertions, as far as it can change arithmetic: -O3 from the build type, the x86-64 options,
# and -ffp-contract=off per engine source. A CUDA source gets the first two lists and the two
# --expt options; cuOpt has no --fmad=false.
set(GPRS_BITS_HOST_CUOPT -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off)
set(GPRS_BITS_DEVICE_CUOPT --expt-relaxed-constexpr --expt-extended-lambda
    -Xcompiler=-fno-math-errno -Xcompiler=-fno-trapping-math)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  list(APPEND GPRS_BITS_HOST_ENGINE -mfma)
  list(APPEND GPRS_BITS_HOST_CUOPT -march=x86-64-v3)
  list(APPEND GPRS_BITS_DEVICE_CUOPT -Xcompiler=-march=x86-64-v3)
endif()

# The test: both sides as the engine is built. It must pass.
gprs_bits_test(value_bits_test
               DEVICE --fmad=false -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_ENGINE})
# The device side with the contraction that nvcc has by default. It must fail: that shows that
# the test sees a fused product and sum.
gprs_bits_test(value_bits_test_fmad
               DEVICE -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_ENGINE})
# The device side without optimisation (-G, as a debug build of cuOpt), contraction off.
gprs_bits_test(value_bits_test_debug
               DEVICE -G --fmad=false -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_ENGINE})
# The device side compiled for the oldest architecture that a RAPIDS build of CUDA 12 names
# (sm_70), run on the GPU of the node: the code of another target, not another GPU.
gprs_bits_test(value_bits_test_sm_70
               DEVICE --fmad=false -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_ENGINE}
               ARCHITECTURE 70)
# The test of the fold comparison: the device merges the lanes of a row one after the other,
# not by the tree. It must fail, in the fold and nowhere else.
gprs_bits_test(value_bits_test_wrong_fold
               DEVICE --fmad=false -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_ENGINE}
               DEVICE_DEFINITIONS GPRS_BITS_WRONG_FOLD)
# Both sides as cuOpt would compile them today (expected to fail: no --fmad=false), and with
# the two options added that the engine needs.
gprs_bits_test(value_bits_test_cuopt_today
               DEVICE ${GPRS_BITS_DEVICE_CUOPT}
               HOST ${GPRS_BITS_HOST_CUOPT}
               STANDARD 20 GNU_EXTENSIONS)
gprs_bits_test(value_bits_test_cuopt_fmad_off
               DEVICE ${GPRS_BITS_DEVICE_CUOPT} --fmad=false -Xcompiler=-ffp-contract=off
               HOST ${GPRS_BITS_HOST_CUOPT}
               STANDARD 20 GNU_EXTENSIONS)

# The kernel benchmark of the Stage 1 GPU plan, M0 (amendment AM-33 (b) and (e)): bench/
# m0_kernels.cu runs one real kernel per family kind and the parts whose cost grows with the
# model, and compares every result with the host. Its host side (bench/m0_host.cpp) is compiled
# as the host engine is. m0_host_check is that host side without a device; it also compares the
# copies of engine functions in bench/m0_ops.hpp with the engine's own.
add_library(m0_host STATIC bench/m0_host.cpp)
target_compile_options(m0_host PRIVATE -Wall -Wextra -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(m0_host PRIVATE -mfma)
endif()
target_link_libraries(m0_host PUBLIC gprs_host)

add_executable(m0_kernels bench/m0_kernels.cu)
target_compile_options(m0_kernels PRIVATE --fmad=false -Xcompiler=-ffp-contract=off)
target_link_libraries(m0_kernels PRIVATE m0_host gprs_device CCCL::CCCL CUDA::cudart)

add_executable(m0_host_check bench/m0_host_check.cpp bench/m0_engine_copy_rows.cpp
               bench/m0_engine_copy_tight.cpp)
target_compile_options(m0_host_check PRIVATE -Wall -Wextra -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(m0_host_check PRIVATE -mfma)
endif()
target_link_libraries(m0_host_check PRIVATE m0_host)

add_test(NAME value_bits_test COMMAND value_bits_test)
add_test(NAME value_bits_test_fmad COMMAND value_bits_test_fmad)
set_tests_properties(value_bits_test_fmad PROPERTIES WILL_FAIL TRUE)
