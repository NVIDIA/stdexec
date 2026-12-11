cmake_minimum_required(VERSION 3.28.0)

set(ENV{SCCACHE_NO_DIST_COMPILE} "1")

if(POLICY CMP0135)
  # make the timestamps of ExternalProject_ADD match the download time
  # https://cmake.org/cmake/help/latest/policy/CMP0135.html
  cmake_policy(SET CMP0135 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0135 NEW)
endif()

if(POLICY CMP0141)
  # Enables the use of the MSVC_DEBUG_INFORMATION_FORMAT target property
  # https://cmake.org/cmake/help/latest/policy/CMP0141.html
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0141 NEW)
endif()

if(POLICY CMP0167)
  # Don't try to use old FindBoost.cmake
  # https://cmake.org/cmake/help/latest/policy/CMP0167.html
  cmake_policy(SET CMP0167 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0167 NEW)
endif()

include(cmake/enable-experimental-import-std.cmake)

# ##############################################################################
# Initialize rapids-cmake
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RAPIDS.cmake)
# utilities for generating export set package metadata
include(rapids-export)
# utilities for finding packages
include(rapids-find)
# utilities for defining project defaults
include(rapids-cmake)
# utilities for using CPM
include(rapids-cpm)
# * Project definition -------------------------------------------------------

# Determine if STDEXEC is built as a subproject (using add_subdirectory) or if
# it is the main project.
if(NOT DEFINED STDEXEC_MAIN_PROJECT)
  set(STDEXEC_MAIN_PROJECT OFF)
  # Checking project name is more reliable than checking source directories.
  if(NOT DEFINED PROJECT_NAME)
    set(STDEXEC_MAIN_PROJECT ON)
  endif()
endif()

project(
  STDEXEC
  VERSION "0.11.0"
  LANGUAGES CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules/CompilerHelpers.cmake)

# Print CMake configuration
message(STATUS "System           : ${CMAKE_SYSTEM}")
message(STATUS "System name      : ${CMAKE_SYSTEM_NAME}")
message(STATUS "System ver       : ${CMAKE_SYSTEM_VERSION}")
message(STATUS)

# Set the version and current build date
set(STDEXEC_VERSION "${PROJECT_VERSION}")
set(STDEXEC_VERSION_MAJOR "${PROJECT_VERSION_MAJOR}")
string(TIMESTAMP STDEXEC_BUILD_DATE "%Y-%m-%d")
string(TIMESTAMP STDEXEC_BUILD_YEAR "%Y")

message(STATUS "Library ver      : ${STDEXEC_VERSION}")
message(STATUS "Build date       : ${STDEXEC_BUILD_DATE}")
message(STATUS "Build year       : ${STDEXEC_BUILD_YEAR}")
message(STATUS)

# Write the version header
rapids_cmake_write_version_file(include/stdexec_version_config.hpp)

# Set CMAKE_BUILD_TYPE=Release the default if none provided
rapids_cmake_build_type(Release)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")

# Disable the tests by default unless it is the top level project or build
# testing was specified.
if(STDEXEC_MAIN_PROJECT OR BUILD_TESTING)
  set(STDEXEC_BUILD_TESTS_DEFAULT ON)
else()
  set(STDEXEC_BUILD_TESTS_DEFAULT OFF)
endif()
option(STDEXEC_BUILD_TESTS "Build stdexec tests" ${STDEXEC_BUILD_TESTS_DEFAULT})

option(STDEXEC_INSTALL "Generate the install target." ${STDEXEC_MAIN_PROJECT})

# STDEXEC_BUILD_TESTS is used solely to configure CTest's BUILD_TESTING option,
# which is CMake's preferred option for enabling testing when using CTest.
set(BUILD_TESTING ${STDEXEC_BUILD_TESTS})

if(STDEXEC_BUILD_TESTS)
  # CTest automatically calls enable_testing() if BUILD_TESTING is ON
  # https://cmake.org/cmake/help/latest/module/CTest.html#module:CTest
  list(APPEND CMAKE_CTEST_ARGUMENTS "--output-on-failure")
  include(CTest)
endif()

# ##############################################################################
# * Dependencies -------------------------------------------------------------

# Initialize CPM
if(STDEXEC_BUILD_TESTS
   OR STDEXEC_ENABLE_ASIO
   OR STDEXEC_ENABLE_TASKFLOW
   OR STDEXEC_ENABLE_CUDA)
  rapids_cpm_init(OVERRIDE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/versions.json)
endif()

if(STDEXEC_BUILD_TESTS)
  # Add Catch2
  set(Catch2_VERSION 3.14.0)
  # Always download it, don't attempt to do `find_package(Catch2)` first
  set(CPM_DOWNLOAD_Catch2 TRUE)
  rapids_cpm_find(
    Catch2
    ${Catch2_VERSION}
    GLOBAL_TARGETS
    Catch2::Catch2WithMain
    BUILD_EXPORT_SET
    stdexec-exports
    CPM_ARGS
    URL
    https://github.com/catchorg/Catch2/archive/refs/tags/v${Catch2_VERSION}.zip
    SYSTEM
    TRUE
    OPTIONS
    "CMAKE_CXX_STANDARD 20"
    "CATCH_CONFIG_NO_POSIX_SIGNALS ON")
endif()

# Ensure that we link with the threading library
set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
rapids_find_package(Threads REQUIRED BUILD_EXPORT_SET stdexec-exports
                    INSTALL_EXPORT_SET stdexec-exports)

# ##############################################################################
# * Main library targets -----------------------------------------------------

# Detect the compiler frontend (GNU, Clang, MSVC, etc.)
if(DEFINED CMAKE_CXX_COMPILER_FRONTEND_VARIANT)
  set(stdexec_compiler_frontend ${CMAKE_CXX_COMPILER_FRONTEND_VARIANT})
else()
  set(stdexec_compiler_frontend ${CMAKE_CXX_COMPILER_ID})
endif()

# Build relacy tests by default only for GNU compiler and if tests are enabled
# It will take work to get other platforms to work in the future. Additionally,
# do not build the Relacy tests when a sanitizer is active. TSAN doesn't do
# anything since Relacy simulates threads with fibers anyway. Relacy has
# primtive (compared to ASAN) use-after-free detection which doesn't compose
# with ASAN. Additionally, we require GCC-12 or newer for Relacy, at
# __atomic.hpp has fallback when std::atomic<std::shared_ptr<>> is not provided,
# and GCC-12 is the first libstdc++ that provides it. Additionally, realacy is
# not ready for -fno-exceptions.
if(${STDEXEC_BUILD_TESTS}
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12
   AND NOT CMAKE_CXX_FLAGS MATCHES "-fsanitize"
   AND NOT CMAKE_CXX_FLAGS MATCHES "-fno-exceptions")
  set(STDEXEC_BUILD_RELACY_TESTS_DEFAULT ON)
else()
  set(STDEXEC_BUILD_RELACY_TESTS_DEFAULT OFF)
endif()
option(STDEXEC_BUILD_RELACY_TESTS "Build stdexec relacy tests"
       ${STDEXEC_BUILD_RELACY_TESTS_DEFAULT})

set(stdexec_export_targets)

# Define the main library
option(STDEXEC_BUILD_MODULES "Build stdexec C++20 modules" OFF)
if(STDEXEC_BUILD_MODULES)
  set(stdexec_scope PUBLIC)
  set(CMAKE_CXX_SCAN_FOR_MODULES ON)
else()
  set(stdexec_scope INTERFACE)
endif()

if(STDEXEC_BUILD_MODULES)
  add_library(stdexec OBJECT)
  target_compile_definitions(stdexec PUBLIC STDEXEC_BUILD_MODULES=1)
else()
  set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
  add_library(stdexec INTERFACE)
endif()

file(GLOB_RECURSE exec_headers CONFIGURE_DEPENDS include/exec/*.hpp)
file(GLOB_RECURSE stdexec_headers CONFIGURE_DEPENDS include/stdexec/*.hpp)

# exec/asio/*.hpp isn't really part of stdexec's own interface: it requires
# Boost.Asio (or standalone Asio), and that dependency is only ever wired onto
# the separate asioexec INTERFACE library (see
# cmake/Modules/ConfigureASIO.cmake), never onto stdexec itself. Leaving these
# files in stdexec's FILE_SET would make VERIFY_INTERFACE_HEADER_SETS try to
# compile them without the include paths they need - and since SKIP_LINTING is a
# per-file property, not a per-target one, excluding them there would also
# suppress the real, correctly-scoped verification that ConfigureASIO.cmake sets
# up on the asioexec target itself. asioexec's own install() rule already covers
# these files, so dropping them from stdexec's FILE_SET here doesn't remove them
# from anywhere a consumer would look.
list(FILTER exec_headers EXCLUDE REGEX "/exec/asio/")

target_sources(
  stdexec
  PUBLIC FILE_SET
         headers
         TYPE
         HEADERS
         BASE_DIRS
         include
         FILES
         ${exec_headers}
         ${stdexec_headers}
         # stdexec_version_config.hpp is generated by rapids' script
         FILE_SET
         version_config
         TYPE
         HEADERS
         BASE_DIRS
         ${CMAKE_CURRENT_BINARY_DIR}/include
         FILES
         ${CMAKE_CURRENT_BINARY_DIR}/include/stdexec_version_config.hpp)

if(STDEXEC_BUILD_MODULES)
  target_sources(
    stdexec
    PUBLIC FILE_SET
           CXX_MODULES
           TYPE
           CXX_MODULES
           BASE_DIRS
           modules
           FILES
           modules/stdexec.cppm)

  set_target_properties(stdexec PROPERTIES CXX_MODULE_STD ON)
endif()

# Mark include directories as SYSTEM so consumers don't get warnings from
# stdexec internals. stdexec's own tests and examples see those warnings.
if(STDEXEC_MAIN_PROJECT)
  set(stdexec_system_include)
else()
  set(stdexec_system_include SYSTEM)
endif()
target_include_directories(
  stdexec
  ${stdexec_system_include}
  ${stdexec_scope}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

list(APPEND stdexec_export_targets stdexec)

# Set library version
set_target_properties(stdexec PROPERTIES VERSION "${STDEXEC_VERSION}"
                                         SOVERSION "${STDEXEC_VERSION_MAJOR}")

if(STDEXEC_BUILD_TESTS)
  # Test that headers are self-contained
  set_target_properties(stdexec PROPERTIES VERIFY_INTERFACE_HEADER_SETS TRUE)

  # A handful of headers are not self-contained by design; exclude them from
  # verification rather than treating that as a bug.

  # These headers bracket a translation unit's warning/pragma state.
  # __epilogue.hpp pops state that __prologue.hpp is documented to push, so it
  # cannot compile on its own.
  set_source_files_properties(include/stdexec/__detail/__epilogue.hpp
                              PROPERTIES SKIP_LINTING ON)

  # This header has a documented precondition that includers define
  # STDEXEC_PARALLEL_SCHEDULER_INLINE before including it.
  set_source_files_properties(
    include/stdexec/__detail/__parallel_scheduler_default_impl_entry.hpp
    PROPERTIES SKIP_LINTING ON)

  # These headers require an optional external dependency that isn't present in
  # every configuration; only verify them when the corresponding feature is
  # actually enabled.
  if(NOT STDEXEC_ENABLE_TBB)
    set_source_files_properties(include/exec/tbb/tbb_thread_pool.hpp
                                PROPERTIES SKIP_LINTING ON)
  endif()
  if(NOT STDEXEC_ENABLE_TASKFLOW)
    set_source_files_properties(include/exec/taskflow/taskflow_thread_pool.hpp
                                PROPERTIES SKIP_LINTING ON)
  endif()

  # These headers are Windows-only.
  if(NOT WIN32)
    set_source_files_properties(
      include/exec/windows/filetime_clock.hpp
      include/exec/windows/windows_thread_pool.hpp PROPERTIES SKIP_LINTING ON)
  endif()

  # These headers are Linux-only.
  if(NOT LINUX)
    set_source_files_properties(
      include/exec/linux/io_uring_context.hpp
      include/exec/linux/memory_mapped_region.hpp
      include/exec/linux/detail/memory_mapped_region.hpp
      include/exec/linux/safe_file_descriptor.hpp
      include/exec/linux/detail/safe_file_descriptor.hpp
      PROPERTIES SKIP_LINTING ON)
  endif()

  # These headers are macOS-only.
  if(NOT APPLE)
    set_source_files_properties(
      include/exec/libdispatch_queue.hpp
      PROPERTIES SKIP_LINTING ON)
  endif()
endif()

# Declare the public include directories
include(GNUInstallDirs)

target_link_libraries(stdexec ${stdexec_scope} Threads::Threads)

if(STDEXEC_BUILD_MODULES)
  # Use C++23 standard; modules were introduced in 20 so this feels like it
  # ought to be unnecessary, but it makes `import std` work
  target_compile_features(stdexec ${stdexec_scope} cxx_std_23)
else()
  # Use C++20 standard
  target_compile_features(stdexec ${stdexec_scope} cxx_std_20)
endif()

# # Enable GPU compilation when using NVHPC compiler
# target_compile_options(stdexec INTERFACE
# $<$<COMPILE_LANG_AND_ID:CXX,NVHPC>:-stdpar=gpu> ) target_link_options(stdexec
# INTERFACE $<$<LINK_LANG_AND_ID:CXX,NVHPC>:-stdpar=gpu> )

# Enable coroutines for GCC
target_compile_options(stdexec ${stdexec_scope}
                       $<$<COMPILE_LANG_AND_ID:CXX,GNU>:-fcoroutines>)

# Enable reflection (C++26, P2996) for GCC, which supports it from GCC 16 and
# only with -std=c++26
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16
   AND CMAKE_CXX_STANDARD GREATER_EQUAL 26)
  target_compile_options(stdexec ${stdexec_scope}
                         $<$<COMPILE_LANGUAGE:CXX>:-freflection>)
endif()

# Do you want a preprocessor that works? Picky, picky.
target_compile_options(
  stdexec ${stdexec_scope} $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:__cplusplus
  /Zc:preprocessor /Zc:externConstexpr /bigobj>)

set(STDEXEC_NAMESPACE
    "stdexec"
    CACHE STRING "The name of the top-level namespace for stdexec")
if(NOT STDEXEC_NAMESPACE STREQUAL "stdexec")
  target_compile_definitions(stdexec ${stdexec_scope}
                                     STDEXEC_NAMESPACE=${STDEXEC_NAMESPACE})
endif()

if (NOT STDEXEC_BUILD_PARALLEL_SCHEDULER)
  target_compile_definitions(stdexec INTERFACE STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY)
endif()

option(STDEXEC_ENABLE_EXTRA_TYPE_CHECKING
       "Enable extra type checking that is costly at compile-time" OFF)
if(STDEXEC_ENABLE_EXTRA_TYPE_CHECKING)
  target_compile_definitions(stdexec ${stdexec_scope}
                                     STDEXEC_ENABLE_EXTRA_TYPE_CHECKING)
endif()

add_library(STDEXEC::stdexec ALIAS stdexec)

# Support target for examples and tests
add_library(stdexec_executable_flags INTERFACE)

# suppress Wunused-parameter in cased of fno-exceptions due to Catch2 bug
# https://github.com/catchorg/Catch2/issues/3114
if(CMAKE_CXX_FLAGS MATCHES "-fno-exceptions")
  set(stdexec_unused_parameter_flag -Wno-unused-parameter)
else()
  set(stdexec_unused_parameter_flag -Werror=unused-parameter)
endif()

# nvcc parses -Werror=<kind> itself and rejects GCC's warning names, so the
# host compiler's warning flags must be passed to it with -Xcompiler.
set(_is_nvcc "$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>")

# Enable warnings
target_compile_options(
  stdexec_executable_flags
  INTERFACE
    $<$<AND:$<STREQUAL:${stdexec_compiler_frontend},GNU>,$<NOT:${_is_nvcc}>>:-Wall;${stdexec_unused_parameter_flag}>
    $<$<AND:$<STREQUAL:${stdexec_compiler_frontend},GNU>,${_is_nvcc}>:-Xcompiler=-Wall$<COMMA>${stdexec_unused_parameter_flag}>
    $<$<STREQUAL:${stdexec_compiler_frontend},AppleClang>:-Wall>
    $<$<STREQUAL:${stdexec_compiler_frontend},MSVC>:/W4>)

# Increase the error limit with NVC++
target_compile_options(stdexec_executable_flags
                       INTERFACE $<$<CXX_COMPILER_ID:NVHPC>:-e1000>)

# Silence warnings
target_compile_options(
  stdexec_executable_flags
  INTERFACE $<$<AND:$<CXX_COMPILER_ID:GNU>,$<NOT:${_is_nvcc}>>:-Wno-non-template-friend>
            $<$<AND:$<CXX_COMPILER_ID:GNU>,${_is_nvcc}>:-Xcompiler=-Wno-non-template-friend>
            $<$<CXX_COMPILER_ID:NVHPC>:--diag_suppress177,550,111,497,554>
            $<$<CXX_COMPILER_ID:MSVC>:/wd4100
            /wd4101
            /wd4127
            /wd4324
            /wd4456
            /wd4459>)

# Template backtrace limit
target_compile_options(
  stdexec_executable_flags
  INTERFACE
    $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>>:
    $<$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>:/clang:>-ferror-limit=0
    $<$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>:/clang:>-fmacro-backtrace-limit=0
    $<$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>:/clang:>-ftemplate-backtrace-limit=0>
    $<$<AND:$<CXX_COMPILER_ID:NVHPC>,$<VERSION_GREATER:$<CXX_COMPILER_VERSION>,23.3.0>>:
    -ftemplate-backtrace-limit=0>)

# # Always enable colored output target_compile_options(stdexec_executable_flags
# INTERFACE
# $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>>:
# -fcolor-diagnostics> $<$<CXX_COMPILER_ID:GNU>:-fdiagnostics-color=always> )

# Clang CUDA options
target_compile_options(
  stdexec_executable_flags
  INTERFACE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:
            -Wno-unknown-cuda-version
            -Xclang=-fcuda-allow-variadic-functions
            -D_GLIBCXX_USE_TBB_PAR_BACKEND=0
            -include
            stdexec/__detail/__force_include.hpp>)

# Set up nvexec library
option(STDEXEC_ENABLE_CUDA "Enable CUDA targets for non-nvc++ compilers" OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
  set(STDEXEC_ENABLE_CUDA ON)
  # Unset these if using nvc++
  disable_compiler(LANG CUDA)

  set(_nvhpc_seperate_memory_flags "-gpu=mem:separate")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 24.5.0)
    set(_nvhpc_seperate_memory_flags "-gpu=nomanaged")
  endif()

  # Use nvc++ -stdpar to find the location of the HPC SDK's libcudacxx headers.
  nvhpc_find_libcudacxx_include_dir(STDEXEC_NVHPC_LIBCUDACXX_INCLUDE_DIR)
endif()

# Support target for examples and tests
add_library(nvexec_executable_flags INTERFACE)

target_compile_options(
  nvexec_executable_flags
  INTERFACE
    $<$<AND:$<CXX_COMPILER_ID:NVHPC>,$<COMPILE_LANGUAGE:CXX>>:${_nvhpc_seperate_memory_flags}>
)
target_link_options(
  nvexec_executable_flags
  INTERFACE
  $<$<AND:$<CXX_COMPILER_ID:NVHPC>,$<COMPILE_LANGUAGE:CXX>>:${_nvhpc_seperate_memory_flags}>
)

if(STDEXEC_ENABLE_CUDA)
  file(GLOB_RECURSE nvexec_headers CONFIGURE_DEPENDS include/nvexec/*.cuh)
  add_library(nvexec INTERFACE)
  target_sources(
    nvexec
    PUBLIC FILE_SET
           headers
           TYPE
           HEADERS
           BASE_DIRS
           include
           FILES
           ${nvexec_headers})
  list(APPEND stdexec_export_targets nvexec)
  add_library(STDEXEC::nvexec ALIAS nvexec)

  target_compile_features(nvexec INTERFACE cuda_std_20)
  target_link_libraries(nvexec INTERFACE STDEXEC::stdexec)

  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()

  cuda_archs_to_gpu_list("${CMAKE_CUDA_ARCHITECTURES}" _gpus)

  target_compile_options(
    nvexec
    INTERFACE $<$<AND:$<CXX_COMPILER_ID:NVHPC>,$<COMPILE_LANGUAGE:CXX>>:-stdpar
              -gpu=${_gpus}>)
  target_link_options(
    nvexec INTERFACE
    $<$<AND:$<CXX_COMPILER_ID:NVHPC>,$<COMPILE_LANGUAGE:CXX>>:-stdpar
    -gpu=${_gpus}>)

  install(
    TARGETS nvexec
    EXPORT stdexec-exports
    FILE_SET headers)

  if(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC")
    if(STDEXEC_NVHPC_LIBCUDACXX_INCLUDE_DIR)
      # Explicitly add the libcudacxx include directory to the nvexec target so
      # that clangd can find the libcudacxx headers.
      target_include_directories(
        nvexec SYSTEM INTERFACE ${STDEXEC_NVHPC_LIBCUDACXX_INCLUDE_DIR})
    endif()
  else()
    include(rapids-cuda)
    # Needs to run before `enable_language(CUDA)`
    rapids_cuda_init_architectures(STDEXEC)
    enable_language(CUDA)
    # Since stdexec only enables CUDA optionally we need to manually include the
    # file that rapids_cuda_init_architectures relies on `project` calling
    if(CMAKE_PROJECT_STDEXEC_INCLUDE)
      include("${CMAKE_PROJECT_STDEXEC_INCLUDE}")
    endif()
    # Must come after enable_language(CUDA) Use `-isystem <path>` instead of
    # `-isystem=<path>` because the former works with clangd intellisense
    set(CMAKE_INCLUDE_SYSTEM_FLAG_CUDA "-isystem ")

    set_source_files_properties(${nvexec_headers} PROPERTIES LANGUAGE CUDA)

    # nvc++ compiles every function for both the host and the device, and nvexec
    # relies on that. With nvcc, constexpr functions (which include the call
    # operators of lambdas) are host-only unless --expt-relaxed-constexpr is
    # given, and the closure type of a __host__ __device__ lambda can be a
    # kernel's template argument only with --extended-lambda.
    target_compile_options(
      nvexec INTERFACE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr
                       --extended-lambda>)

    # FindCUDAToolkit looks for libcudart in the system library directories
    # before the CUDA compiler's toolkit. When a distribution's CUDA package is
    # also installed (e.g. Ubuntu's nvidia-cuda-toolkit), CUDA::cudart would
    # name that package's libcudart rather than the one that goes with the CUDA
    # compiler. Look in the compiler's toolkit unless told otherwise.
    if(NOT DEFINED CUDAToolkit_ROOT
       AND NOT DEFINED ENV{CUDAToolkit_ROOT}
       AND DEFINED CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
      set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
    endif()

    rapids_find_package(CUDAToolkit REQUIRED BUILD_EXPORT_SET stdexec-exports
                        INSTALL_EXPORT_SET stdexec-exports)

    target_link_libraries(nvexec INTERFACE CUDA::cudart)

    include(${rapids-cmake-dir}/cpm/cccl.cmake)
    rapids_cpm_cccl(BUILD_EXPORT_SET stdexec-exports INSTALL_EXPORT_SET
                    stdexec-exports SYSTEM TRUE)

    target_link_libraries(nvexec INTERFACE CCCL::CCCL)
  endif()
endif()

include(ConfigureTBB)
include(ConfigureTaskflow)
include(ConfigureASIO)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
  check_include_file_cxx("dispatch/dispatch.h" STDEXEC_FOUND_LIBDISPATCH)
  option(STDEXEC_ENABLE_LIBDISPATCH
         "Enable use of the Grand Central Dispatch scheduler"
         ${STDEXEC_FOUND_LIBDISPATCH})
  if(STDEXEC_ENABLE_LIBDISPATCH)
    target_compile_definitions(stdexec INTERFACE STDEXEC_ENABLE_LIBDISPATCH)
  endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
  check_include_file_cxx("windows.h" STDEXEC_FOUND_WINDOWS_HEADER)
  option(STDEXEC_ENABLE_WINDOWS_THREAD_POOL
         "Enable use of the Windows Thread Pool scheduler"
         ${STDEXEC_FOUND_WINDOWS_HEADER})
  target_compile_definitions(stdexec
                             INTERFACE STDEXEC_ENABLE_WINDOWS_THREAD_POOL)
endif()

option(STDEXEC_ENABLE_NUMA "Enable NUMA affinity for static_thread_pool" OFF)
if(STDEXEC_ENABLE_NUMA)
  find_package(numa REQUIRED)
  target_link_libraries(stdexec INTERFACE numa::numa)
  target_compile_definitions(stdexec INTERFACE STDEXEC_ENABLE_NUMA)
endif()

option(STDEXEC_BUILD_PARALLEL_SCHEDULER
       "Build the parallel_scheduler compiled library" OFF)
if(DEFINED STDEXEC_BUILD_SYSTEM_CONTEXT)
  message(
    DEPRECATION
      "STDEXEC_BUILD_SYSTEM_CONTEXT is deprecated. Use STDEXEC_BUILD_PARALLEL_SCHEDULER instead."
  )
  set(STDEXEC_BUILD_PARALLEL_SCHEDULER ${STDEXEC_BUILD_SYSTEM_CONTEXT})
endif()

if(STDEXEC_BUILD_PARALLEL_SCHEDULER)
  set(STDEXEC_PARALLEL_SCHEDULER_SOURCES
      src/parallel_scheduler/parallel_scheduler.cpp)
  add_library(parallel_scheduler ${STDEXEC_PARALLEL_SCHEDULER_SOURCES})
  target_compile_features(parallel_scheduler PUBLIC cxx_std_20)
  set_target_properties(
    parallel_scheduler
    PROPERTIES CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS OFF)
  target_compile_options(
    parallel_scheduler PUBLIC $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:__cplusplus
                              /Zc:preprocessor /Zc:externConstexpr>)
  target_link_libraries(parallel_scheduler PUBLIC stdexec)

  set(stdexec_export_targets ${stdexec_export_targets} parallel_scheduler)
else()
  add_library(parallel_scheduler INTERFACE)
  target_link_libraries(parallel_scheduler INTERFACE stdexec)
endif()

add_library(STDEXEC::parallel_scheduler ALIAS parallel_scheduler)
add_library(system_context ALIAS parallel_scheduler)
add_library(STDEXEC::system_context ALIAS parallel_scheduler)

option(STDEXEC_ENABLE_IO_URING
       "Enable the use of the io_uring scheduler on Linux" OFF)

if(STDEXEC_ENABLE_IO_URING)
  if(CMAKE_CROSSCOMPILING)
    check_include_file_cxx("linux/io_uring.h" STDEXEC_ENABLE_IO_URING)
  else()
    include(CheckCXXSourceRuns)
    check_cxx_source_runs(
      "
      #include <linux/io_uring.h>
      #include <sys/syscall.h>
      #include <unistd.h>

      #include <cstdlib>

      int main()
      {
        io_uring_params a = {};
        return syscall(__NR_io_uring_setup, 1, &a) != -1
          ? EXIT_SUCCESS
          : EXIT_FAILURE;
      }
      "
      STDEXEC_ENABLE_IO_URING)
  endif()
endif()

option(STDEXEC_BUILD_DOCS "Build stdexec documentation" OFF)
option(STDEXEC_BUILD_EXAMPLES "Build stdexec examples" ON)

# Configure documentation
if(STDEXEC_BUILD_DOCS)
  add_subdirectory(docs EXCLUDE_FROM_ALL)
endif()

# Configure test executables
if(STDEXEC_BUILD_TESTS)
  add_subdirectory(test)
endif()

# Configure example executables
if(STDEXEC_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(STDEXEC_IS_TOP_LEVEL)
  # Integrate with LLVM/clang tooling
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/clangd_compile_info.cmake)

  # The helper translation unit only exists to give clangd a compile command for
  # the headers (see the comment at the top of the file). It is not needed when
  # stdexec is configured for packaging, and a source tree that went through an
  # archive step may not even have it: the leading "._" looks like AppleDouble
  # metadata, which macOS tar and friends can strip.
  option(STDEXEC_BUILD_CLANGD_HELPER
         "Build the helper translation unit that gives clangd compile commands"
         ON)
  set(stdexec_clangd_helper_file
      "${CMAKE_CURRENT_SOURCE_DIR}/include/._clangd_helper_file.cpp")
  if(STDEXEC_BUILD_CLANGD_HELPER AND EXISTS "${stdexec_clangd_helper_file}")
    add_executable(_clangd_helper_file "${stdexec_clangd_helper_file}")
    target_link_libraries(
      _clangd_helper_file
      PRIVATE STDEXEC::stdexec
              $<TARGET_NAME_IF_EXISTS:STDEXEC::asioexec>
              $<TARGET_NAME_IF_EXISTS:STDEXEC::tbbexec>
              $<TARGET_NAME_IF_EXISTS:STDEXEC::taskflowexec>
              $<TARGET_NAME_IF_EXISTS:STDEXEC::nvexec>)
  elseif(STDEXEC_BUILD_CLANGD_HELPER)
    message(STATUS "stdexec: ${stdexec_clangd_helper_file} is missing, "
                   "skipping the clangd helper target")
  endif()
endif()

# ##############################################################################
# Install targets ------------------------------------------------------------
# TODO: this is broken in the modules build
if(STDEXEC_INSTALL)
  include(CPack)

  set(stdexec_install_targets stdexec)
  if(STDEXEC_BUILD_PARALLEL_SCHEDULER)
    list(APPEND stdexec_install_targets parallel_scheduler)
  endif()

  if(STDEXEC_BUILD_MODULES)
    install(
      TARGETS ${stdexec_install_targets}
      EXPORT stdexec-exports
      FILE_SET headers FILE_SET version_config
      # I cargo-culted this modules-handling stuff from Beman
      FILE_SET CXX_MODULES
      DESTINATION "${CMAKE_INSTALL_DATADIR}/stdexec/modules"
      CXX_MODULES_BMI
      DESTINATION
        ${CMAKE_INSTALL_DATADIR}/stdexec/bmi-${CMAKE_CXX_COMPILER_ID}_$<CONFIG>
      COMPONENT stdexec_Development)
  else()
    install(
      TARGETS ${stdexec_install_targets}
      EXPORT stdexec-exports
      FILE_SET headers FILE_SET version_config)
  endif()

  # ############################################################################
  # Install exports ------------------------------------------------------------

  set(code_string "")

  # Install side of the export set
  rapids_export(
    INSTALL
    ${stdexec_export_targets}
    EXPORT_SET
    stdexec-exports
    GLOBAL_TARGETS
    ${stdexec_export_targets}
    NAMESPACE
    STDEXEC::
    FINAL_CODE_BLOCK
    code_string)

  # Build side of the export set so a user can use the build dir as a CMake
  # package root
  rapids_export(
    BUILD
    ${stdexec_export_targets}
    EXPORT_SET
    stdexec-exports
    GLOBAL_TARGETS
    ${stdexec_export_targets}
    NAMESPACE
    STDEXEC::
    FINAL_CODE_BLOCK
    code_string)
endif()
