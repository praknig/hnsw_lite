cmake_minimum_required(VERSION 3.20)

# The version is written in one place, the Python package (python/hnsw_lite_lib/__init__.py);
# the wheels, the CMake package, vcpkg and Conan all read it from there.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/python/hnsw_lite_lib/__init__.py" HNSW_LITE_VERSION_LINE
        REGEX "^__version__ = \"[0-9]+\\.[0-9]+\\.[0-9]+\"")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" HNSW_LITE_VERSION "${HNSW_LITE_VERSION_LINE}")
if(NOT HNSW_LITE_VERSION)
  message(FATAL_ERROR "No __version__ = \"X.Y.Z\" line in python/hnsw_lite_lib/__init__.py")
endif()
project(hnsw-lite VERSION ${HNSW_LITE_VERSION} LANGUAGES CXX)
include(GNUInstallDirs)
include(CheckCXXSourceCompiles)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Tests, benchmarks and examples are built only when hnsw-lite is the main
# project, not when another project includes it with add_subdirectory or FetchContent.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(HNSW_LITE_IS_MAIN_PROJECT ON)
else()
  set(HNSW_LITE_IS_MAIN_PROJECT OFF)
endif()
option(HNSW_LITE_BUILD_TESTS "Build the test suite" ${HNSW_LITE_IS_MAIN_PROJECT})
option(HNSW_LITE_BUILD_BENCHMARKS "Build the benchmarks" ${HNSW_LITE_IS_MAIN_PROJECT})
option(HNSW_LITE_BUILD_EXAMPLES "Build the example programs" ${HNSW_LITE_IS_MAIN_PROJECT})
option(HNSW_LITE_BUILD_TOOLS "Build the hnsw-lite command-line tool" ${HNSW_LITE_IS_MAIN_PROJECT})
# The C interface (include/hnsw_lite_c.h) is in the library itself; this builds it as a shared
# library of its own as well, for languages that load one (Go, Python's ctypes, ...).
if(HNSW_LITE_IS_MAIN_PROJECT AND NOT HNSW_LITE_BUILD_PYTHON)
  set(HNSW_LITE_C_DEFAULT ON)
else()
  set(HNSW_LITE_C_DEFAULT OFF)
endif()
option(HNSW_LITE_BUILD_C "Build the C interface as a shared library (hnsw_lite_c)" ${HNSW_LITE_C_DEFAULT})
option(HNSW_LITE_BUILD_SERVER "Build the HTTP server (server.h, hnsw-lite serve) into the library" ON)
option(HNSW_LITE_SANITIZE "Build with AddressSanitizer + UBSan (GCC/Clang, Linux/macOS)" OFF)
option(HNSW_LITE_BUILD_PYTHON "Build the Python extension module (hnsw_lite_lib._core)" OFF)
# Installing the library and its CMake package (for find_package, vcpkg and Conan). Off for
# the Python build, whose install step makes the wheel, and when included in another project.
if(HNSW_LITE_IS_MAIN_PROJECT AND NOT HNSW_LITE_BUILD_PYTHON)
  set(HNSW_LITE_INSTALL_DEFAULT ON)
else()
  set(HNSW_LITE_INSTALL_DEFAULT OFF)
endif()
option(HNSW_LITE_INSTALL "Install the library, headers and CMake package" ${HNSW_LITE_INSTALL_DEFAULT})

find_package(Threads REQUIRED)  # batch search runs on a thread pool

# ---------------------------------------------------------------------------
# Library: Layer 1 headers, Layer 2 kernels, Layer 3 indexes
# ---------------------------------------------------------------------------
file(GLOB HNSW_LITE_HEADERS CONFIGURE_DEPENDS include/*.h src/*.h)
add_library(hnsw_lite STATIC
        src/dispatch.cpp src/distance_scalar.cpp src/distance_neon.cpp   # Layer 2
        src/flat_index.cpp src/hnsw_index.cpp src/query_planner.cpp src/persistence.cpp src/mapped.cpp      # Layer 3
        src/kmeans.cpp src/codec.cpp src/facets.cpp src/text_analysis.cpp src/vamana.cpp src/disk_index.cpp src/health.cpp src/upkeep.cpp src/rebuild.cpp src/wal.cpp src/wal_ops.cpp src/wal_replay.cpp src/durable.cpp src/observe.cpp src/json.cpp src/json_api.cpp src/c_api.cpp src/vector_files.cpp src/sparse.cpp src/multivector.cpp src/collection.cpp src/scoring.cpp  # ..., durability, sparse and hybrid search, collections
        ${HNSW_LITE_HEADERS})
# Installed headers go into include/hnsw_lite/ (their names, such as common.h, are generic);
# #include "hnsw_index.h" works in every setup; #include <hnsw_lite/hnsw_index.h> only against an
# installed package (FetchContent and add_subdirectory use include/ as it is in the source tree).
target_include_directories(hnsw_lite PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hnsw_lite>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(hnsw_lite PUBLIC Threads::Threads)
target_compile_features(hnsw_lite PUBLIC cxx_std_20)  # its headers need C++20: so do the programs that use it
if(HNSW_LITE_BUILD_SERVER)
  target_sources(hnsw_lite PRIVATE src/server.cpp src/http.cpp src/openapi.cpp)
  if(WIN32)
    target_link_libraries(hnsw_lite PUBLIC ws2_32)
  endif()
endif()
add_library(hnsw_lite::hnsw_lite ALIAS hnsw_lite)

# Each SIMD file gets only its own CPU flags; dispatch.cpp checks the CPU at runtime.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_sources(hnsw_lite PRIVATE src/distance_avx2.cpp src/distance_avx512.cpp src/crc32_pclmul.cpp)
  target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_AVX2 HNSW_LITE_HAVE_AVX512 HNSW_LITE_HAVE_PCLMUL)
  if(MSVC)
    set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/distance_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/distance_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma;-mf16c")
    set_source_files_properties(src/crc32_pclmul.cpp PROPERTIES COMPILE_OPTIONS "-mpclmul;-msse4.1")
  endif()
  # Newer instructions, each only if the compiler (and its assembler) knows them: GCC 12 and
  # Clang 14 for FP16. Without them the library builds and runs the same, with older kernels.
  if(MSVC)
    set(HNSW_LITE_VNNI_FLAGS "/arch:AVX512")
    set(HNSW_LITE_FP16_FLAGS "/arch:AVX512")
  else()
    set(HNSW_LITE_VNNI_FLAGS "-mavx512f;-mavx512bw;-mavx512vnni")
    set(HNSW_LITE_FP16_FLAGS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vpopcntdq;-mavx512fp16")
  endif()
  set(CMAKE_REQUIRED_FLAGS "${HNSW_LITE_VNNI_FLAGS}")
  string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
  check_cxx_source_compiles("#include <immintrin.h>
    int main() { __m512i a = _mm512_setzero_si512(); return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(a, a, a)); }" HNSW_LITE_COMPILER_AVX512VNNI)
  string(REPLACE ";" " " CMAKE_REQUIRED_FLAGS "${HNSW_LITE_FP16_FLAGS}")
  check_cxx_source_compiles("#include <immintrin.h>
    int main() { __m512h a = _mm512_setzero_ph(); a = _mm512_fmadd_ph(a, a, a);
      return _mm512_reduce_add_epi32(_mm512_popcnt_epi32(_mm512_castph_si512(a))); }" HNSW_LITE_COMPILER_AVX512FP16)
  unset(CMAKE_REQUIRED_FLAGS)
  if(HNSW_LITE_COMPILER_AVX512VNNI)
    target_sources(hnsw_lite PRIVATE src/distance_avx512vnni.cpp)
    target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_AVX512VNNI)
    set_source_files_properties(src/distance_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "${HNSW_LITE_VNNI_FLAGS}")
    if(HNSW_LITE_COMPILER_AVX512FP16)
      target_sources(hnsw_lite PRIVATE src/distance_avx512fp16.cpp)
      target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_AVX512FP16)
      set_source_files_properties(src/distance_avx512fp16.cpp PROPERTIES COMPILE_OPTIONS "${HNSW_LITE_FP16_FLAGS}")
    endif()
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_NEON)
  # DotProd, and FP16 with FHM: only where the system can be asked for them (Linux, macOS).
  if(NOT MSVC AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE))
    set(CMAKE_REQUIRED_FLAGS "-march=armv8.2-a+dotprod")
    check_cxx_source_compiles("#include <arm_neon.h>
      int main() { int32x4_t a = vdupq_n_s32(0); return vaddvq_s32(vdotq_s32(a, vdupq_n_s8(0), vdupq_n_s8(0))); }" HNSW_LITE_COMPILER_NEON_DOT)
    set(CMAKE_REQUIRED_FLAGS "-march=armv8.2-a+fp16fml")
    check_cxx_source_compiles("#include <arm_neon.h>
      int main() { float16x8_t h = vdupq_n_f16(0); return int(vaddvq_f32(vfmlalq_high_f16(vdupq_n_f32(0), vsubq_f16(h, h), h))); }" HNSW_LITE_COMPILER_NEON_FP16)
    unset(CMAKE_REQUIRED_FLAGS)
    if(HNSW_LITE_COMPILER_NEON_DOT)
      target_sources(hnsw_lite PRIVATE src/distance_neondot.cpp)
      target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_NEON_DOT)
      set_source_files_properties(src/distance_neondot.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
      if(HNSW_LITE_COMPILER_NEON_FP16)
        target_sources(hnsw_lite PRIVATE src/distance_neonfp16.cpp)
        target_compile_definitions(hnsw_lite PRIVATE HNSW_LITE_HAVE_NEON_FP16)
        set_source_files_properties(src/distance_neonfp16.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16fml")
      endif()
    endif()
  endif()
endif()

# Training and codecs must give bit-identical results on every CPU (their output
# is saved in index files), so a*b + c is never fused into one instruction:
# GCC does that by default on ARM, changing rounding there. MSVC's default
# (/fp:precise) does not fuse.
if(NOT MSVC)
  set_source_files_properties(src/kmeans.cpp src/codec.cpp src/sparse.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# Warnings and optional sanitizers for every target we build
function(hnsw_lite_setup target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  # Windows object files (COFF) hold at most 65,279 sections unless built in the larger
  # format: a large test file can exceed it under MSVC (error C1128). Harmless for smaller files; MinGW's assembler has the same limit.
  if(MSVC)
    # Source files and string literals as UTF-8, as GCC and Clang read them: without it,
    # MSVC uses the system's code page, and literals such as the tests' "\u2019" or
    # "École" become other bytes (often '?').
    target_compile_options(${target} PRIVATE /bigobj /utf-8)
  elseif(MINGW)
    target_compile_options(${target} PRIVATE -Wa,-mbig-obj)
  endif()
  if(HNSW_LITE_SANITIZE AND NOT MSVC)
    # -O1 as the sanitizers' documentation recommends: the same checks, many times
    # faster than an unoptimized build (frame pointers keep the reports' stacks).
    target_compile_options(${target} PRIVATE -fsanitize=address,undefined -O1 -g -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()
hnsw_lite_setup(hnsw_lite)
set_source_files_properties(src/c_api.cpp src/server.cpp PROPERTIES COMPILE_DEFINITIONS HNSW_LITE_VERSION="${PROJECT_VERSION}")

# The C interface as a shared library: only its functions are visible from outside.
if(HNSW_LITE_BUILD_C)
  set_target_properties(hnsw_lite PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(hnsw_lite_c SHARED src/c_api.cpp)
  add_library(hnsw_lite::hnsw_lite_c ALIAS hnsw_lite_c)
  set_target_properties(hnsw_lite_c PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
          VERSION ${PROJECT_VERSION} SOVERSION 1)  # HNSW_LITE_C_ABI_VERSION
  target_compile_definitions(hnsw_lite_c PRIVATE HNSW_LITE_C_BUILD INTERFACE HNSW_LITE_C_SHARED)
  target_include_directories(hnsw_lite_c PRIVATE src INTERFACE
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hnsw_lite>)
  target_link_libraries(hnsw_lite_c PRIVATE $<BUILD_INTERFACE:hnsw_lite>)
  if(APPLE)
    target_link_options(hnsw_lite_c PRIVATE "LINKER:-exported_symbol,_hnsw_lite_*")
  elseif(NOT WIN32)
    target_link_options(hnsw_lite_c PRIVATE "LINKER:--exclude-libs,ALL")
  endif()
  hnsw_lite_setup(hnsw_lite_c)
endif()

# ---------------------------------------------------------------------------
# Tests, benchmarks and examples
# ---------------------------------------------------------------------------
if(HNSW_LITE_BUILD_TESTS)
  enable_testing()
  # One test program containing every test. Each group has its own source file,
  # tests/comprehensive/test_<group>.cpp, and is registered as its own CTest entry
  # (its own process), e.g. "ctest -R comprehensive.hnsw". A new group: add its file
  # and its name here.
  set(HNSW_LITE_TEST_GROUPS
          layer1 layer2 helpers flat hnsw robustness deletion concurrency metadata
          filter planner payload batch range search_e2e update hardening persistence
          add_batch bulk records control codec sq8 matryoshka lean review codes_only
          binary pq ivf edges vamana disk health upkeep rebuild wal durable sparse
          collection maintenance presets acorn reorder scoring features half facets
          stress e2e metrics mapped layout small_codes tuning multivector named tenants observe json c_api vector_files matrix models corners)
  if(HNSW_LITE_BUILD_SERVER)
    list(APPEND HNSW_LITE_TEST_GROUPS server)
  endif()
  list(TRANSFORM HNSW_LITE_TEST_GROUPS REPLACE "(.+)" "tests/comprehensive/test_\\1.cpp" OUTPUT_VARIABLE HNSW_LITE_TEST_FILES)
  add_executable(test_comprehensive tests/comprehensive/test_main.cpp ${HNSW_LITE_TEST_FILES})
  target_include_directories(test_comprehensive PRIVATE src)  # json.h and json_api.h are internal
  target_precompile_headers(test_comprehensive PRIVATE tests/comprehensive/helpers.h)  # every file starts with it
  if(NOT MSVC)  # its exact reference sums as src/sparse.cpp does (see there), to the last bit
    set_source_files_properties(tests/comprehensive/test_sparse.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  target_compile_definitions(test_comprehensive PRIVATE HNSW_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  target_link_libraries(test_comprehensive PRIVATE hnsw_lite)
  hnsw_lite_setup(test_comprehensive)
  foreach(group ${HNSW_LITE_TEST_GROUPS})
    # The heaviest groups run as several CTest entries (shards), so that a
    # parallel run (ctest -j) is not held up by one long group; they start first.
    set(shards 1)
    if(group STREQUAL "disk")
      set(shards 4)
    elseif(group MATCHES "^(pq|binary|codes_only|sq8|add_batch|deletion|control|upkeep|durable|concurrency|hnsw|collection|maintenance)$")
      set(shards 2)
    endif()
    if(shards EQUAL 1)
      add_test(NAME comprehensive.${group} COMMAND test_comprehensive --group ${group})
    else()
      foreach(k RANGE 1 ${shards})
        add_test(NAME comprehensive.${group}.${k}of${shards} COMMAND test_comprehensive --group ${group} --shard ${k}/${shards})
        set_tests_properties(comprehensive.${group}.${k}of${shards} PROPERTIES COST 100)
      endforeach()
    endif()
  endforeach()

  # The C interface from a C program, through the shared library.
  if(HNSW_LITE_BUILD_C)
    enable_language(C)
    add_executable(test_c_abi tests/test_c_abi.c)
    set_target_properties(test_c_abi PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
            LINKER_LANGUAGE CXX)  # the C++ compiler's flags (its standard library, sanitizers) are for it
    target_link_libraries(test_c_abi PRIVATE hnsw_lite_c)
    if(NOT MSVC)
      target_compile_options(test_c_abi PRIVATE -Wall -Wextra -Wpedantic)
      if(HNSW_LITE_SANITIZE)
        target_link_options(test_c_abi PRIVATE -fsanitize=address,undefined)
      endif()
    endif()
    if(WIN32)  # the DLL beside the program
      add_custom_command(TARGET test_c_abi POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:hnsw_lite_c> $<TARGET_FILE_DIR:test_c_abi>)
    endif()
    add_test(NAME c_abi COMMAND test_c_abi)
  endif()

  # A separate program that tries to break the library: absurd sizes, leaks and
  # unbounded growth, hostile numbers, structural abuse, corrupt files, concurrent
  # misuse (tests/test_adversarial.cpp). Most telling under the sanitizers.
  add_executable(test_adversarial tests/test_adversarial.cpp)
  target_link_libraries(test_adversarial PRIVATE hnsw_lite)
  hnsw_lite_setup(test_adversarial)
  add_test(NAME adversarial COMMAND test_adversarial)
  set_tests_properties(adversarial PROPERTIES COST 50)

  # Race-condition tests: threads deliberately colliding on every kind of shared
  # state (tests/test_races.cpp). Written for ThreadSanitizer (CI's thread-sanitizer job).
  add_executable(test_races tests/test_races.cpp)
  target_link_libraries(test_races PRIVATE hnsw_lite)
  hnsw_lite_setup(test_races)
  add_test(NAME races COMMAND test_races)
  set_tests_properties(races PROPERTIES COST 50)
endif()

if(HNSW_LITE_BUILD_BENCHMARKS)
  foreach(name bench_distance bench_search bench_baseline bench_codecs bench_durability bench_locality)
    add_executable(${name} bench/${name}.cpp)
    target_link_libraries(${name} PRIVATE hnsw_lite)
    hnsw_lite_setup(${name})
  endforeach()
endif()

# hnsw-lite: inspect, verify, health and export, for any file or durable directory.
if(HNSW_LITE_BUILD_TOOLS)
  add_executable(hnsw-lite tools/hnsw_lite_cli.cpp tools/convert.cpp)
  if(HNSW_LITE_BUILD_SERVER)
    target_sources(hnsw-lite PRIVATE tools/serve.cpp)
    target_compile_definitions(hnsw-lite PRIVATE HNSW_LITE_SERVER)
  endif()
  target_include_directories(hnsw-lite PRIVATE src)  # json.h and json_api.h are internal
  target_link_libraries(hnsw-lite PRIVATE hnsw_lite)
  hnsw_lite_setup(hnsw-lite)
  if(HNSW_LITE_BUILD_TESTS)
    add_executable(test_cli tests/test_cli.cpp)
    target_link_libraries(test_cli PRIVATE hnsw_lite)
    target_compile_definitions(test_cli PRIVATE HNSW_LITE_CLI="$<TARGET_FILE:hnsw-lite>")
    add_dependencies(test_cli hnsw-lite)
    hnsw_lite_setup(test_cli)
    add_test(NAME cli COMMAND test_cli)
  endif()
endif()

if(HNSW_LITE_BUILD_EXAMPLES)
  foreach(name example_basics example_filters example_batch_range)
    add_executable(${name} examples/${name}.cpp)
    target_link_libraries(${name} PRIVATE hnsw_lite)
    hnsw_lite_setup(${name})
  endforeach()
endif()

# The Python extension module, built by scikit-build-core (pip install .): the
# library compiled position-independent and linked into hnsw_lite_lib._core.
if(HNSW_LITE_BUILD_PYTHON)
  set_target_properties(hnsw_lite PROPERTIES POSITION_INDEPENDENT_CODE ON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core python/src/bindings.cpp)
  target_link_libraries(_core PRIVATE hnsw_lite)
  # A smaller module at the same speed: Python needs one symbol of it, so the library's own are
  # not exported (nor called through the tables exporting takes), and what nothing calls is left
  # out. (MSVC exports nothing unasked and drops unused functions by itself.) Compiling the
  # bindings for size as well was measured: a tenth less, but short calls a third slower.
  set_target_properties(hnsw_lite PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  if(NOT MSVC)
    foreach(part hnsw_lite _core)
      target_compile_options(${part} PRIVATE -ffunction-sections -fdata-sections)
    endforeach()
    target_link_options(_core PRIVATE -ffunction-sections -fdata-sections)  # pybind11 compiles _core at link time
    if(APPLE)
      target_link_options(_core PRIVATE "LINKER:-dead_strip")
    else()
      target_link_options(_core PRIVATE "LINKER:--gc-sections" "LINKER:--exclude-libs,ALL")
    endif()
  endif()
  if(HNSW_LITE_BUILD_SERVER)
    target_compile_definitions(_core PRIVATE HNSW_LITE_SERVER)
  endif()
  if(MSVC)
    target_compile_options(_core PRIVATE /bigobj)
  endif()
  install(TARGETS _core LIBRARY DESTINATION hnsw_lite_lib)
endif()

# ---------------------------------------------------------------------------
# Installing: the library, its headers and a CMake package (find_package(hnsw_lite))
# ---------------------------------------------------------------------------
if(HNSW_LITE_INSTALL)
  include(CMakePackageConfigHelpers)
  set(HNSW_LITE_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/hnsw_lite)
  install(TARGETS hnsw_lite EXPORT hnsw_liteTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(HNSW_LITE_BUILD_C)
    install(TARGETS hnsw_lite_c EXPORT hnsw_liteTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    # Relative to the file itself, so that "cmake --install --prefix" and moving it work.
    file(RELATIVE_PATH HNSW_LITE_PC_PREFIX "/p/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/p")
    configure_file(cmake/hnsw_lite_c.pc.in ${CMAKE_CURRENT_BINARY_DIR}/hnsw_lite_c.pc @ONLY)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/hnsw_lite_c.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
  endif()
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hnsw_lite FILES_MATCHING PATTERN "*.h")
  install(EXPORT hnsw_liteTargets NAMESPACE hnsw_lite:: DESTINATION ${HNSW_LITE_CMAKE_DIR})
  configure_package_config_file(cmake/hnsw_liteConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/hnsw_liteConfig.cmake
          INSTALL_DESTINATION ${HNSW_LITE_CMAKE_DIR})
  # 0.x: a new minor version may change the API, so only the same minor version is accepted.
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/hnsw_liteConfigVersion.cmake
          VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/hnsw_liteConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/hnsw_liteConfigVersion.cmake
          DESTINATION ${HNSW_LITE_CMAKE_DIR})
  if(TARGET hnsw-lite)
    install(TARGETS hnsw-lite RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endif()