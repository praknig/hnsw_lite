cmake_minimum_required(VERSION 3.20)
project(test_package CXX)
# No C++ standard is set here: hnsw_lite::hnsw_lite asks for C++20 itself.
find_package(hnsw_lite REQUIRED)
add_executable(test_package test_package.cpp)
target_link_libraries(test_package PRIVATE hnsw_lite::hnsw_lite)
