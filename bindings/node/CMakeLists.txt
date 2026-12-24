# The Node.js addon: addon.cpp and the library, in one file (hnsw_lite.node). Built by build.js.
cmake_minimum_required(VERSION 3.20)
project(hnsw_lite_node LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(HNSW_LITE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "hnsw-lite's sources")
set(NODE_INCLUDE_DIR "" CACHE PATH "The directory of node_api.h")

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${HNSW_LITE_SOURCE_DIR}" hnsw_lite EXCLUDE_FROM_ALL)
add_library(addon MODULE addon.cpp)
target_include_directories(addon PRIVATE "${NODE_INCLUDE_DIR}")
target_compile_features(addon PRIVATE cxx_std_20)
target_compile_options(addon PRIVATE -Wall -Wextra)
target_link_libraries(addon PRIVATE hnsw_lite::hnsw_lite)
set_target_properties(addon PROPERTIES PREFIX "" OUTPUT_NAME hnsw_lite SUFFIX .node CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/out")
if(APPLE)
  target_link_options(addon PRIVATE "SHELL:-undefined dynamic_lookup")  # node itself has the N-API functions
else()
  target_link_options(addon PRIVATE "LINKER:--exclude-libs,ALL")
endif()
