cmake_minimum_required(VERSION 3.16)

project(RoboInfer LANGUAGES CXX)
find_package(Threads REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-O3 -mavx2 -mfma)
set(CMAKE_BUILD_TYPE Release)

add_library(roboinfer
    src/tensor.cpp
    src/ops.cpp
    src/model.cpp
    src/io.cpp
    src/memory_pool.cpp
)
add_executable(benchmark_batch benchmarks/benchmark_batch.cpp)
target_link_libraries(benchmark_batch roboinfer)

target_include_directories(roboinfer PUBLIC include)
target_link_libraries(roboinfer PUBLIC Threads::Threads)
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE roboinfer)

add_executable(test_matmul tests/test_matmul.cpp)
target_link_libraries(test_matmul PRIVATE roboinfer)

add_executable(test_relu tests/test_relu.cpp)
target_link_libraries(test_relu PRIVATE roboinfer)

add_executable(test_softmax tests/test_softmax.cpp)
target_link_libraries(test_softmax PRIVATE roboinfer)

add_executable(test_linear tests/test_linear.cpp)
target_link_libraries(test_linear PRIVATE roboinfer)

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE roboinfer)

add_executable(test_io tests/test_io.cpp)
target_link_libraries(test_io PRIVATE roboinfer)

add_executable(roboinfer_app src/main.cpp)
target_link_libraries(roboinfer_app PRIVATE roboinfer)

add_executable(benchmark_matmul benchmarks/benchmark_matmul.cpp)
target_link_libraries(benchmark_matmul PRIVATE roboinfer)

add_executable(test_memory_pool tests/test_memory_pool.cpp)
target_link_libraries(test_memory_pool roboinfer)

add_executable(benchmark_memory_pool benchmarks/benchmark_memory_pool.cpp)
target_link_libraries(benchmark_memory_pool roboinfer)
add_executable(benchmark_tensor benchmarks/benchmark_tensor.cpp)
target_link_libraries(benchmark_tensor roboinfer)
add_executable(benchmark_inference benchmarks/benchmark_inference.cpp)
target_link_libraries(benchmark_inference roboinfer)
add_executable(benchmark_profile benchmarks/benchmark_profile.cpp)
target_link_libraries(benchmark_profile roboinfer)
add_executable(test_thread_pool tests/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE roboinfer)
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
    target_compile_options(${test_target} PRIVATE -UNDEBUG)
endforeach()