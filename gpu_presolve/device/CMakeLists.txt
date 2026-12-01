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
# ../tools/m2_build.sh builds a commit of the fork on the node, the host library included.
#
# The sources of the device library and the tests are the two lists below: a new source or test
# is one line there. Every target gets its compile options from gprs_device_options(), and the
# test flags_check proves from compile_commands.json that no source lacks them.

cmake_minimum_required(VERSION 3.26 FATAL_ERROR)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gprs_device LANGUAGES CXX CUDA)

option(GPRS_ASSERT "Compile gprs_assert in" OFF)
# For the proof that flags_check fails on a wrong build, and for nothing else:
# "<fault>:<target>" with the fault no_fmad (the target loses --fmad=false), no_fp_contract (it
# loses -ffp-contract=off), no_mfma (it loses -mfma) or fast_math (it gets --use_fast_math, a
# C++ target -ffast-math). Configure a directory of its own with it and run the test there.
set(GPRS_FLAGS_FAULT "" CACHE STRING "A wrong compile option on one target, on purpose")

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
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The CUDA sources of the device library.
set(GPRS_DEVICE_SOURCES
    src/state_build.cu
    src/context.cu
    src/memory.cu
    src/transfer.cu
    src/self_test.cu
    src/state_source.cu
    src/singletons.cu
    src/fold.cu
    src/fills.cu
    src/filters.cu
    src/rounds.cu)

# The tests: test/<name>.cpp is the executable <name> and the CTest <name>.
set(GPRS_DEVICE_TESTS
    state_build_test
    context_test
    device_arrays_test
    singletons_test
    fold_test
    fills_test
    transfer_test
    rounds_parallel_test)

get_filename_component(GPRS_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(GPRS_HOST_INCLUDE_DIR "${GPRS_HOST_DIR}/include" CACHE PATH "Headers of the host engine")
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
find_package(Python3 REQUIRED COMPONENTS Interpreter)
message(STATUS "gprs_device: CUDA toolkit ${CUDAToolkit_VERSION}, CCCL ${CCCL_VERSION} in "
               "${CCCL_DIR}, host library ${GPRS_HOST_LIBRARY}")

add_library(gprs_host STATIC IMPORTED)
set_target_properties(gprs_host PROPERTIES
                      IMPORTED_LOCATION "${GPRS_HOST_LIBRARY}"
                      INTERFACE_INCLUDE_DIRECTORIES "${GPRS_HOST_INCLUDE_DIR}")
if(GPRS_ASSERT)
  set_target_properties(gprs_host PROPERTIES INTERFACE_COMPILE_DEFINITIONS GPRS_ASSERT=1)
endif()

# The compile options of a target of this project. Every source of it includes an engine header
# or is linked with one that does, and the compensated sums of the engine hold only where no
# product and sum are fused:
#   a CUDA source  --fmad=false for the device code and -ffp-contract=off for its host code;
#   a C++ source   -ffp-contract=off, with the warnings of the host project.
# On x86-64 both get -mfma, the public option of the host library (../CMakeLists.txt): the host
# code of an inline function of numerics.hpp is then the code the engine has, also when the
# linker takes the copy of one of these objects.
# Call it for every target; the end of this file stops the configuration when one has no call.
function(gprs_device_options target)
  set(cuda_options --fmad=false -Xcompiler=-ffp-contract=off)
  set(cxx_options -ffp-contract=off)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND cuda_options -Xcompiler=-mfma)
    list(APPEND cxx_options -mfma)
  endif()
  if(GPRS_FLAGS_FAULT STREQUAL "no_fmad:${target}")
    list(REMOVE_ITEM cuda_options --fmad=false)
  elseif(GPRS_FLAGS_FAULT STREQUAL "no_fp_contract:${target}")
    list(REMOVE_ITEM cuda_options -Xcompiler=-ffp-contract=off)
    list(REMOVE_ITEM cxx_options -ffp-contract=off)
  elseif(GPRS_FLAGS_FAULT STREQUAL "no_mfma:${target}")
    list(REMOVE_ITEM cuda_options -Xcompiler=-mfma)
    list(REMOVE_ITEM cxx_options -mfma)
  elseif(GPRS_FLAGS_FAULT STREQUAL "fast_math:${target}")
    list(APPEND cuda_options --use_fast_math)
    list(APPEND cxx_options -ffast-math)
  endif()
  list(APPEND cxx_options -Wall -Wextra -Werror)
  target_compile_options(${target} PRIVATE
                         "$<$<COMPILE_LANGUAGE:CUDA>:${cuda_options}>"
                         "$<$<COMPILE_LANGUAGE:CXX>:${cxx_options}>")
  set_property(GLOBAL APPEND PROPERTY GPRS_DEVICE_TARGETS ${target})
endfunction()

add_library(gprs_device STATIC ${GPRS_DEVICE_SOURCES})
gprs_device_options(gprs_device)
target_include_directories(gprs_device PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(gprs_device PUBLIC gprs_host PRIVATE CCCL::CCCL CUDA::cusparse CUDA::cudart)

# An executable of the project from C++ sources: it sees the CUDA runtime as a plain C library.
function(gprs_device_executable name)
  add_executable(${name} ${ARGN})
  gprs_device_options(${name})
  target_link_libraries(${name} PRIVATE gprs_device CUDA::cudart Threads::Threads)
endfunction()

gprs_device_executable(state_build_bench bench/state_build_bench.cpp)

# The review driver of the kernels: its own models, device blocks and comparison on the three
# launch functions. No CTest (its modes run for minutes); a target, so that a change of a header
# it reads cannot break it unseen, and with its options under flags_check like every source.
gprs_device_executable(kernels_attack test/kernels_attack.cpp)

# The comparison of a host-built and a device-built state, array by array.
gprs_device_executable(gprs_state_compare tools/gprs_state_compare.cpp)

# A tool of the host project with the device behind its presolve calls: its sources, given
# relative to the host project, are compiled unchanged with ../tools/presolve_call.hpp included
# first, which renames the calls of presolve to gprs::tool_presolve; tools/tool_presolve.cpp is
# compiled without the renaming. Every source of the tool sees GPRS_WITH_DEVICE.
function(gprs_device_tool name)
  set(sources "")
  foreach(source IN LISTS ARGN)
    list(APPEND sources "${GPRS_HOST_DIR}/${source}")
  endforeach()
  gprs_device_executable(${name} ${sources} tools/tool_presolve.cpp)
  target_compile_definitions(${name} PRIVATE GPRS_WITH_DEVICE)
  set_source_files_properties(${sources} PROPERTIES
                              COMPILE_OPTIONS "-include;${GPRS_HOST_DIR}/tools/presolve_call.hpp")
endfunction()

gprs_device_tool(gprs_presolve_device tools/gprs_presolve.cpp)
gprs_device_tool(gprs_ident_device tools/gprs_ident.cpp tests/oracle.cpp)

# The check tool of the host project (../check) with the device behind its presolve calls, so
# that its checks run on the path of a device tool (the environment of tools/presolve_call.hpp
# says which: GPRS_STATE_BUILD, GPRS_START_FILTERS, GPRS_DEVICE_ROUNDS). Built where HiGHS is.
set(HIGHS_ROOT "/home/scratch.acoerduek_sw/gpu_presolve_deps/highs_stock_install"
    CACHE PATH "HiGHS install prefix of the check tool")
find_package(highs QUIET CONFIG PATHS "${HIGHS_ROOT}" NO_DEFAULT_PATH)
if(highs_FOUND)
  # The source includes ../tools/presolve_call.hpp itself, behind the headers of HiGHS, which
  # have functions of the name that it renames.
  gprs_device_executable(gprs_check_device "${GPRS_HOST_DIR}/check/gprs_check.cpp"
                         tools/tool_presolve.cpp)
  target_compile_definitions(gprs_check_device PRIVATE GPRS_WITH_DEVICE)
  target_link_libraries(gprs_check_device PRIVATE highs::highs ${CMAKE_DL_LIBS})
  set_target_properties(gprs_check_device PROPERTIES BUILD_RPATH "${HIGHS_ROOT}/lib")
  # As in the check project: its warnings are no errors.
  set_source_files_properties("${GPRS_HOST_DIR}/check/gprs_check.cpp" PROPERTIES
                              COMPILE_OPTIONS "-Wno-error")
endif()

enable_testing()

# The two checks of the compile options come first: they need no device.
add_test(NAME flags_check_self_test
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test/flags_check.py" --self-test)
add_test(NAME flags_check
         COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test/flags_check.py"
                 "${CMAKE_BINARY_DIR}/compile_commands.json"
                 --sources "${CMAKE_CURRENT_BINARY_DIR}/flags_check_sources.txt")
set(tests flags_check_self_test flags_check)

foreach(test IN LISTS GPRS_DEVICE_TESTS)
  gprs_device_executable(${test} test/${test}.cpp)
  add_test(NAME ${test} COMMAND ${test})
  list(APPEND tests ${test})
endforeach()

# Two more runs of the executables above. Both need the device alone: the first holds its
# memory, the second compares times of 0.2 ms. `ctest -LE device_alone` leaves them out.
add_test(NAME state_build_test_memory COMMAND state_build_test --memory)
add_test(NAME warm_up_test COMMAND context_test --warm-up)
set_tests_properties(state_build_test_memory warm_up_test
                     PROPERTIES RUN_SERIAL TRUE LABELS device_alone)
list(APPEND tests state_build_test_memory warm_up_test)

# A test that is not written yet returns 77 and is reported as skipped, not as passed.
set_tests_properties(${tests} PROPERTIES SKIP_RETURN_CODE 77)

# Every target of the project must have its options from gprs_device_options(); the sources of
# these targets are what flags_check expects in compile_commands.json, no more and no less.
get_property(checked_targets GLOBAL PROPERTY GPRS_DEVICE_TARGETS)
get_property(all_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
set(checked_sources "")
foreach(target IN LISTS all_targets)
  get_target_property(type ${target} TYPE)
  if(type STREQUAL "UTILITY" OR type STREQUAL "INTERFACE_LIBRARY")
    continue()
  endif()
  if(NOT target IN_LIST checked_targets)
    message(FATAL_ERROR "gprs_device: target ${target} has no call of gprs_device_options()")
  endif()
  get_target_property(target_sources ${target} SOURCES)
  foreach(source IN LISTS target_sources)
    get_filename_component(source "${source}" ABSOLUTE)
    list(APPEND checked_sources "${source}")
  endforeach()
endforeach()
list(REMOVE_DUPLICATES checked_sources)
list(JOIN checked_sources "\n" checked_sources)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/flags_check_sources.txt" "${checked_sources}\n")
