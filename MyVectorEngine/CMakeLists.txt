cmake_minimum_required(VERSION 3.20)
project(vecengine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(vecengine STATIC
    src/hnsw.cpp
    src/ivf_pq.cpp
    src/distance.cpp
    src/brute_index.cpp
)

target_include_directories(vecengine
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(vecengine PRIVATE /W4 /permissive-)
else()
    target_compile_options(vecengine PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
option(VECENGINE_BUILD_TESTS "Build vecengine unit tests" ON)

if(VECENGINE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
