include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# Match the MSVC runtime used by the rest of the project.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(vecengine_tests
    test_distance.cpp
    test_brute_index.cpp
)

target_link_libraries(vecengine_tests PRIVATE vecengine GTest::gtest_main)

if(MSVC)
    target_compile_options(vecengine_tests PRIVATE /W4 /permissive-)
else()
    target_compile_options(vecengine_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(GoogleTest)
gtest_discover_tests(vecengine_tests)
