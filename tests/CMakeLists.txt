cmake_minimum_required(VERSION 3.24)

project(tatami_python_test
    VERSION 1.0.0
    DESCRIPTION "Building the tatami_python_test shared library"
    LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(
    lib_tatami_python_test
    lib/bindings.cpp
)

target_include_directories(lib_tatami_python_test PRIVATE "../build/_deps/sanisizer-src/include")
target_include_directories(lib_tatami_python_test PRIVATE "../build/_deps/subpar-src/include")
target_include_directories(lib_tatami_python_test PRIVATE "../build/_deps/tatami-src/include")
target_include_directories(lib_tatami_python_test PRIVATE "../build/_deps/tatami_chunked-src/include")
target_include_directories(lib_tatami_python_test PRIVATE "../include")

target_compile_definitions(lib_tatami_python_test PRIVATE TEST_CUSTOM_PARALLEL=1)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(lib_tatami_python_test PRIVATE -Wall -Wpedantic -Wextra -Werror)
endif()

set_property(TARGET lib_tatami_python_test PROPERTY CXX_STANDARD 17)
install(TARGETS lib_tatami_python_test LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
