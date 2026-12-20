cmake_minimum_required(VERSION 3.16)

project(RoboInfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# CPU optimisations
add_compile_options(-mavx2 -mfma)

# Release optimisation
add_compile_options(
    $<$<CONFIG:Release>:-O3>
)

# Core library
add_library(roboinfer
    src/tensor.cpp
    src/ops.cpp
    src/model.cpp
    src/io.cpp
    src/memory_pool.cpp
)

target_include_directories(roboinfer PUBLIC include)

target_link_libraries(roboinfer PUBLIC Threads::Threads)

# Application
add_executable(roboinfer_app src/main.cpp)
target_link_libraries(roboinfer_app PRIVATE roboinfer)

# Tests
add_executable(test_tensor tests/test_tensor.cpp)
add_executable(test_matmul tests/test_matmul.cpp)
add_executable(test_relu tests/test_relu.cpp)
add_executable(test_softmax tests/test_softmax.cpp)
add_executable(test_linear tests/test_linear.cpp)
add_executable(test_model tests/test_model.cpp)
add_executable(test_io tests/test_io.cpp)
add_executable(test_memory_pool tests/test_memory_pool.cpp)
add_executable(test_thread_pool tests/test_thread_pool.cpp)

set(TEST_TARGETS
    test_tensor
    test_matmul
    test_relu
    test_softmax
    test_linear
    test_model
    test_io
    test_memory_pool
    test_thread_pool
)

foreach(test_target IN LISTS TEST_TARGETS)
    target_link_libraries(${test_target} PRIVATE roboinfer)
    target_compile_options(${test_target} PRIVATE -UNDEBUG)
endforeach()

# Benchmarks
add_executable(benchmark_matmul benchmarks/benchmark_matmul.cpp)
add_executable(benchmark_memory_pool benchmarks/benchmark_memory_pool.cpp)
add_executable(benchmark_tensor benchmarks/benchmark_tensor.cpp)
add_executable(benchmark_inference benchmarks/benchmark_inference.cpp)
add_executable(benchmark_profile benchmarks/benchmark_profile.cpp)
add_executable(benchmark_batch benchmarks/benchmark_batch.cpp)

set(BENCHMARK_TARGETS
    benchmark_matmul
    benchmark_memory_pool
    benchmark_tensor
    benchmark_inference
    benchmark_profile
    benchmark_batch
)

foreach(target IN LISTS BENCHMARK_TARGETS)
    target_link_libraries(${target} PRIVATE roboinfer)
endforeach()