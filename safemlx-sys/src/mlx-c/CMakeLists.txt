# Copyright © 2023-2024 Apple Inc.

cmake_minimum_required(VERSION 3.16)

# ----------------------------- Setup -----------------------------
project(mlx.data LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)

# ----------------------------- Configuration -----------------------------
if(NOT MLX_C_VERSION)
  set(MLX_C_VERSION 0.8.0)
endif()

option(BUILD_SHARED_LIBS "Build mlx C as a shared library" OFF)
option(MLX_C_BUILD_EXAMPLES "Build examples for mlx C" ON)
option(MLX_C_USE_SYSTEM_MLX "Use system MLX" OFF)
option(MLX_C_BUILD_PATCH_TESTS
       "Build opt-in tests carried by oi-kit-inference's vendored MLX patches" OFF)

if(MLX_C_BUILD_PATCH_TESTS AND MLX_C_USE_SYSTEM_MLX)
  message(FATAL_ERROR
          "MLX_C_BUILD_PATCH_TESTS requires oi-kit-inference's vendored patched MLX")
endif()

# ----------------------------- mlx -----------------------------

include(FetchContent)
# Avoid warning about DOWNLOAD_EXTRACT_TIMESTAMP in CMake 3.24:
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# mlx
set(MLX_BUILD_TESTS ${MLX_C_BUILD_PATCH_TESTS})
set(MLX_BUILD_EXAMPLES OFF)
set(MLX_BUILD_BENCHMARKS OFF)
set(MLX_BUILD_PYTHON_BINDINGS OFF)
set(MLX_BUILD_GGUF OFF)

if(MLX_C_USE_SYSTEM_MLX)
  find_package(MLX 0.32.5 EXACT REQUIRED)
else()
  set(USE_SYSTEM_FMT OFF)
  # Keep common native builds offline and reproducible. These archives are
  # shipped in the safemlx-sys crate; Cargo verifies the crate checksum and
  # CMake verifies each upstream archive before extracting it. FetchContent's
  # first-declaration-wins rule makes MLX use these local dependency archives.
  function(safemlx_declare_vendored name filename sha256)
    set(archive "${CMAKE_CURRENT_LIST_DIR}/../../vendor/${filename}")
    if(NOT EXISTS "${archive}")
      message(FATAL_ERROR "Vendored source archive is missing: ${archive}")
    endif()
    FetchContent_Declare(${name} URL "${archive}"
                         URL_HASH "SHA256=${sha256}" ${ARGN})
  endfunction()

  safemlx_declare_vendored(
    json json-v3.12.0.tar.xz
    42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
  safemlx_declare_vendored(
    fmt fmt-12.2.1.tar.gz
    c1106d5352f722a9ed1a822ec64d8ac6513db865bd218cb5e89a6a560c35a3b6
    EXCLUDE_FROM_ALL)
  safemlx_declare_vendored(
    metal_cpp metal-cpp-27.0.1.tar.gz
    c2f3d57088cef7264feb68c9fc552ce46e269979360db9877b16e251af368a08)
  # Pin the optional downloads before MLX declares them.
  if(MLX_C_BUILD_PATCH_TESTS)
    FetchContent_Declare(
      doctest URL "https://codeload.github.com/doctest/doctest/tar.gz/1da23a3e8119ec5cce4f9388e91b065e20bf06f5"
      URL_HASH SHA256=3ffeeefdd63fa4978a9a835b6007dcbe8d28de45411665285516b3490ca253df)
  endif()
  if(WIN32)
    FetchContent_Declare(
      dlfcn-win32 URL "https://codeload.github.com/dlfcn-win32/dlfcn-win32/tar.gz/3b52e651f385df00045dd8966407fd9de57fc94b"
      URL_HASH SHA256=6d148304971cfef8d74e242f2cf5518eb27fafba574131655616351fb0003bb1
      EXCLUDE_FROM_ALL)
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "ARM64")
      FetchContent_Declare(
        openblas URL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.33/OpenBLAS-0.3.33-woa64-dll.zip"
        URL_HASH SHA256=bdb1047eb24a17c38d20eda6aa3fe5a9d74fd4ad95432f452bfa2ae28a9227d0)
    else()
      FetchContent_Declare(
        openblas URL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.33/OpenBLAS-0.3.33-x64.zip"
        URL_HASH SHA256=7ad797ef0c9a5c42e28903bf726eaaaade307dafe187ff0e923d90cd4002780c)
    endif()
  endif()
  if(MLX_BUILD_CUDA)
    FetchContent_Declare(
      cccl URL "https://github.com/NVIDIA/cccl/releases/download/v3.1.3/cccl-v3.1.3.zip"
      URL_HASH SHA256=30f388ef784eb691d7de9d2cf918d53ab33464672500a17945b99d16af136cd6)
    FetchContent_Declare(
      nvtx3 URL "https://codeload.github.com/NVIDIA/NVTX/tar.gz/6230bdf710bc94f44d433acceba735aaa9090ba5"
      URL_HASH SHA256=1c515cf0e6c05597b62f3b3a190f7a759446597aa88a27afdc08d1730a905e29
      SOURCE_SUBDIR c EXCLUDE_FROM_ALL)
    FetchContent_Declare(
      cudnn URL "https://codeload.github.com/NVIDIA/cudnn-frontend/tar.gz/be6c079be8aaffa0fc079fcf039887e637c289c7"
      URL_HASH SHA256=bf3eef8b07394a40f73a510f6ce1d1deb11de253c5cff46a71adc9ab6fee3b00
      EXCLUDE_FROM_ALL)
    FetchContent_Declare(
      cutlass URL "https://codeload.github.com/NVIDIA/cutlass/tar.gz/da5e086dab31d63815acafdac9a9c5893b1c69e2"
      URL_HASH SHA256=7f735e3e8cf03ef3d898edf7a7329f92b5cf7bc5bb9049a0299f524d43d37919
      SOURCE_SUBDIR include EXCLUDE_FROM_ALL)
  endif()
  # Patch contents, not only patch paths, identify the extracted native source.
  # FetchContent otherwise reuses its successful patch stamp after an edit,
  # silently compiling an older revision. Keep the binary path stable for the
  # Rust packaging/metallib integration, but never patch an unknown old tree.
  set(mlx_patch_files
      mlx-apple-mobile-platforms.patch
      mlx-affine-group16.patch
      mlx-completion-events.patch
      mlx-variable-all-to-all.patch
      mlx-host-transfer-buffer.patch
      mlx-host-transfer-umbrella.patch
      mlx-timing-events.patch
      mlx-cuda-jit-include-dirs.patch
      mlx-cuda-jit-cache.patch
      mlx-blas-header-discovery.patch
      mlx-embedded-metallib.patch
      mlx-host-transfer-noexcept-move.patch
      mlx-cpu-submission-progress.patch
      mlx-cpu-bf16-row-reduction.patch
      mlx-cpu-strided-gemm.patch
      mlx-cpu-cascade-sum.patch
      mlx-cpu-softmax-reduction.patch
      mlx-cpu-axis-indexing.patch
      mlx-cpu-argpartition-equal-keys.patch
      mlx-gpu-submission-progress.patch
      mlx-submission-recovery.patch
      mlx-cache-limit-query.patch
      mlx-metal-kernel-selection-trace.patch
      mlx-metal-mixed-storage-gemm.patch
      mlx-timing-summary.patch
      mlx-prefix-append-exports.patch
      mlx-device-storage-placement.patch
      mlx-prepared-kernel-output.patch
      mlx-encoding-continuation.patch
      mlx-metal-exact-buffer.patch
      mlx-metal-buffer-zero-status.patch
      mlx-metal-shared-program.patch)
  set(mlx_patch_applier "${CMAKE_CURRENT_LIST_DIR}/patches/apply-idempotent.cmake")
  file(SHA256 "${mlx_patch_applier}" mlx_patch_identity)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${mlx_patch_applier}")
  set(mlx_patch_commands)
  foreach(mlx_patch IN LISTS mlx_patch_files)
    set(mlx_patch_path "${CMAKE_CURRENT_LIST_DIR}/patches/${mlx_patch}")
    file(SHA256 "${mlx_patch_path}" mlx_patch_hash)
    string(APPEND mlx_patch_identity "\n${mlx_patch}:${mlx_patch_hash}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${mlx_patch_path}")
    if(mlx_patch_commands)
      list(APPEND mlx_patch_commands COMMAND)
    endif()
    list(APPEND mlx_patch_commands
         ${CMAKE_COMMAND} "-DPATCH_FILE=${mlx_patch_path}" -P "${mlx_patch_applier}")
  endforeach()
  set(mlx_archive_sha256 932473c50f96f776b60cb75914840c3e472c412558c3c9cb95c8c6fe87a93c44)
  string(SHA256 mlx_patch_set_hash "${mlx_archive_sha256}\n${mlx_patch_identity}")
  safemlx_declare_vendored(
    mlx mlx-v0.32.5.tar.gz
    ${mlx_archive_sha256}
    SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/mlx-${mlx_patch_set_hash}-src"
    SUBBUILD_DIR "${FETCHCONTENT_BASE_DIR}/mlx-${mlx_patch_set_hash}-subbuild"
    BINARY_DIR "${FETCHCONTENT_BASE_DIR}/mlx-build"
    PATCH_COMMAND ${mlx_patch_commands})
  FetchContent_MakeAvailable(mlx)
endif()

if(MLX_C_BUILD_PATCH_TESTS)
  add_executable(
    mlx-patch-test-binary
    ${CMAKE_CURRENT_LIST_DIR}/tests/event_submission_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/submission_recovery_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/array_storage_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/device_storage_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/timing_summary_tests.cpp
    ${CMAKE_CURRENT_LIST_DIR}/tests/cuda_jit_include_paths_tests.cpp
    ${mlx_SOURCE_DIR}/tests/tests.cpp
    ${mlx_SOURCE_DIR}/tests/completion_tests.cpp
    ${mlx_SOURCE_DIR}/tests/distributed_all_to_all_v_tests.cpp
    ${mlx_SOURCE_DIR}/tests/host_transfer_tests.cpp)
  target_sources(mlx-patch-test-binary PRIVATE
                 ${mlx_SOURCE_DIR}/tests/scheduler_recovery_tests.cpp
                 ${mlx_SOURCE_DIR}/tests/gpu_submission_progress_tests.cpp)
  target_link_libraries(mlx-patch-test-binary PRIVATE mlxc mlx doctest)
  if(MLX_BUILD_CUDA)
    target_compile_definitions(mlx-patch-test-binary PRIVATE MLX_TEST_CUDA)
    target_link_libraries(mlx-patch-test-binary PRIVATE CUDA::cudart)
  endif()

  add_custom_target(
    mlx-patch-tests
    COMMAND
      ${CMAKE_COMMAND} "-DMLX_SOURCE_DIR=${mlx_SOURCE_DIR}"
      "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/blas-header-tests"
      -P "${CMAKE_CURRENT_LIST_DIR}/tests/blas_header_discovery.cmake"
    COMMAND
      ${CMAKE_COMMAND} -E env DEVICE=cpu
      $<TARGET_FILE:mlx-patch-test-binary>
      "--test-case=*completion*,*failed CPU event*,*all_to_all_v*,*host transfer*,*CPU recovery*,*GPU recovery*,*submission recovery*,*array storage*,*device storage placement*,*timing interval union*,*CUDA JIT*"
    DEPENDS mlx-patch-test-binary
    USES_TERMINAL
    COMMENT "Running tests carried by oi-kit-inference's vendored MLX patches")
endif()

# When MLX is a FetchContent dependency its own install rules are not included
# in this project's install target. Windows uses a shared-library boundary, so
# install the MLX DLL and import library beside the mlx-c artifacts explicitly.
if(WIN32 AND BUILD_SHARED_LIBS)
  include(GNUInstallDirs)
  install(TARGETS mlx
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

# ----------------------------- lib -----------------------------

set(mlxc-src
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/array.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/closure.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/compile.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/cpu_rows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/cuda.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/device.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/distributed.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/distributed_group.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/error.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/event.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/export.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/fast.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/fft.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/graph_utils.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/graph_replay.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/host_arithmetic.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/host_transfer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/io_types.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/linalg.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/map.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/memory.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/metal.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/mixed_gemm.cpp
    # ${CMAKE_CURRENT_LIST_DIR}/mlx/c/object.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/ops.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/prefix_append.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/random.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/stream.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/submission.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/string.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/transforms.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/transforms_impl.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/vector.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mlx/c/version.cpp)

add_library(mlxc ${mlxc-src})
if(MLX_BUILD_METAL AND NOT MLX_C_USE_SYSTEM_MLX)
  target_compile_definitions(mlxc PRIVATE MLX_C_PREPARED_METAL_REGION)
endif()
if(MLX_BUILD_METAL AND MLX_METAL_JIT AND NOT MLX_C_USE_SYSTEM_MLX)
  target_compile_definitions(mlxc PRIVATE MLX_C_MIXED_STORAGE_GEMM)
endif()

if(MLX_BUILD_METAL)
  find_library(MLX_C_COMPRESSION_LIBRARY Compression REQUIRED)
  target_link_libraries(mlxc PRIVATE ${MLX_C_COMPRESSION_LIBRARY})
  target_compile_definitions(mlxc PRIVATE MLX_C_PREFIX_APPEND_GPU)
endif()

target_link_libraries(mlxc PRIVATE mlx)
target_include_directories(mlxc
                           PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>)
set_property(TARGET mlxc PROPERTY POSITION_INDEPENDENT_CODE ON)

# Windows DLL symbol exports
if(WIN32)
  set_target_properties(mlxc PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS TRUE)
endif()

if(MLX_C_BUILD_EXAMPLES)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/examples)
endif()

# ----------------------------- Installation -----------------------------
include(GNUInstallDirs)

# Install library
install(
  TARGETS mlxc
  EXPORT MLXCTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Install headers
install(
  DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/mlx
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  COMPONENT headers
  FILES_MATCHING
  PATTERN "*.h"
  PATTERN "private" EXCLUDE)

# Install cmake config
set(MLX_C_CMAKE_BUILD_CONFIG ${CMAKE_BINARY_DIR}/MLXCConfig.cmake)
set(MLX_C_CMAKE_BUILD_VERSION_CONFIG
    ${CMAKE_BINARY_DIR}/MLXCConfigVersion.cmake)
set(MLX_C_CMAKE_INSTALL_MODULE_DIR share/cmake/MLXC)

install(
  EXPORT MLXCTargets
  FILE MLXCTargets.cmake
  DESTINATION ${MLX_C_CMAKE_INSTALL_MODULE_DIR})

include(CMakePackageConfigHelpers)

write_basic_package_version_file(
  ${MLX_C_CMAKE_BUILD_VERSION_CONFIG}
  COMPATIBILITY SameMajorVersion
  VERSION ${MLX_C_VERSION})

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/mlx-c.pc.in ${MLX_C_CMAKE_BUILD_CONFIG}
  INSTALL_DESTINATION ${MLX_C_CMAKE_INSTALL_MODULE_DIR}
  NO_CHECK_REQUIRED_COMPONENTS_MACRO
  PATH_VARS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR
            MLX_C_CMAKE_INSTALL_MODULE_DIR)

install(FILES ${MLX_C_CMAKE_BUILD_CONFIG} ${MLX_C_CMAKE_BUILD_VERSION_CONFIG}
        DESTINATION ${MLX_C_CMAKE_INSTALL_MODULE_DIR})
