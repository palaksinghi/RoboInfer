# RoboInfer

A lightweight CPU-based neural network inference engine written in C++17.

RoboInfer explores how neural network inference can be implemented and optimized at a lower level using custom memory management, SIMD instructions and multithreading.

## Features

- Custom Tensor implementation with shape and memory management.
- Memory pool for reusing allocated memory.
- Matrix multiplication optimized with AVX2 and FMA.
- Multithreaded computation using a persistent thread pool.
- ReLU and Softmax activation functions.
- Linear layers with bias.
- Fused Linear + ReLU operation.
- Model loading and inference.
- Benchmarks for matrix multiplication, memory allocation and inference.

## Project Structure

```text
RoboInfer/
├── src/                  # Core implementation
├── include/roboinfer/    # Header files
├── tests/                # Unit tests
├── benchmarks/           # Performance benchmarks
├── models/               # Model parameters
├── results/              # Benchmark results
├── docs/                 # Documentation
├── CMakeLists.txt
└── .gitignore
```

## Requirements

- Linux
- C++17 compatible compiler
- CMake 3.16 or newer
- CPU supporting AVX2 and FMA

## Build

Clone the repository:

```bash
git clone https://github.com/palaksinghi/RoboInfer.git
cd RoboInfer
```

Create a build directory:

```bash
mkdir build
cd build
```

Configure and compile:

```bash
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j$(nproc)
```

## Run

Run the main executable:

```bash
./roboinfer
```

## Run Tests

Build the project and run:

```bash
ctest --output-on-failure
```

The project includes tests for:

- Tensor operations
- Matrix multiplication
- ReLU
- Softmax
- Linear layers
- Model inference
- Model I/O
- Memory pool
- Thread pool

## Benchmarks

RoboInfer includes benchmarks for:

- Matrix multiplication
- Tensor allocation
- Memory pool performance
- End-to-end inference
- Individual operation profiling
- Batched inference

Run a benchmark from the build directory:

```bash
./benchmark_matmul
./benchmark_inference
./benchmark_profile
./benchmark_batch
./benchmark_memory_pool
./benchmark_tensor
```

## Performance

Tested on an AMD Ryzen 7 7435HS CPU with AVX2 and FMA support.

| Metric                                   |                  Result |
| ---------------------------------------- | ----------------------: |
| Single-sample inference latency (median) |              \~49.94 µs |
| Single-sample inference throughput       | \~20,023 inferences/sec |
| Batch-64 per-sample latency              |               \~3.19 µs |
| Batch-64 throughput                      |   \~313,143 samples/sec |

These results are from local benchmarks and may vary depending on hardware, CPU frequency and system conditions.

## Testing

The project was tested in:

- Release mode
- Debug mode
- AddressSanitizer (ASan)
- UndefinedBehaviorSanitizer (UBSan)

All 9 test suites passed across these configurations.

## Limitations

- CPU inference only; no CUDA or GPU support.
- Currently optimized for x86 CPUs supporting AVX2 and FMA.
- Supports a limited set of neural network operations.
- Does not include model training or automatic differentiation.
- ARM and embedded-device support have not been implemented or validated.

## Purpose

The goal of RoboInfer is to understand and explore the systems-level aspects of neural network inference, particularly computation, memory management and parallel execution on CPUs.

## License

See the repository for license information.
# RoboInfer

A lightweight CPU-based neural network inference engine written in C++17.

RoboInfer explores how neural network inference can be implemented and optimized at a lower level using custom memory management, SIMD instructions and multithreading.

## Features

- Custom Tensor implementation with shape and memory management.
- Memory pool for reusing allocated memory.
- Matrix multiplication optimized with AVX2 and FMA.
- Multithreaded computation using a persistent thread pool.
- ReLU and Softmax activation functions.
- Linear layers with bias.
- Fused Linear + ReLU operation.
- Model loading and inference.
- Benchmarks for matrix multiplication, memory allocation and inference.

## Project Structure

```text
RoboInfer/
├── src/                  # Core implementation
├── include/roboinfer/    # Header files
├── tests/                # Unit tests
├── benchmarks/           # Performance benchmarks
├── models/               # Model parameters
├── results/              # Benchmark results
├── docs/                 # Documentation
├── CMakeLists.txt
└── .gitignore
```

## Requirements

- Linux
- C++17 compatible compiler
- CMake 3.16 or newer
- CPU supporting AVX2 and FMA

## Build

Clone the repository:

```bash
git clone https://github.com/palaksinghi/RoboInfer.git
cd RoboInfer
```

Create a build directory:

```bash
mkdir build
cd build
```

Configure and compile:

```bash
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j$(nproc)
```

## Run

Run the main executable:

```bash
./roboinfer
```

## Run Tests

Build the project and run:

```bash
ctest --output-on-failure
```

The project includes tests for:

- Tensor operations
- Matrix multiplication
- ReLU
- Softmax
- Linear layers
- Model inference
- Model I/O
- Memory pool
- Thread pool

## Benchmarks

RoboInfer includes benchmarks for:

- Matrix multiplication
- Tensor allocation
- Memory pool performance
- End-to-end inference
- Individual operation profiling
- Batched inference

Run a benchmark from the build directory:

```bash
./benchmark_matmul
./benchmark_inference
./benchmark_profile
./benchmark_batch
./benchmark_memory_pool
./benchmark_tensor
```

## Performance

Tested on an AMD Ryzen 7 7435HS CPU with AVX2 and FMA support.

| Metric                                   |                  Result |
| ---------------------------------------- | ----------------------: |
| Single-sample inference latency (median) |              \~49.94 µs |
| Single-sample inference throughput       | \~20,023 inferences/sec |
| Batch-64 per-sample latency              |               \~3.19 µs |
| Batch-64 throughput                      |   \~313,143 samples/sec |

These results are from local benchmarks and may vary depending on hardware, CPU frequency and system conditions.

## Testing

The project was tested in:

- Release mode
- Debug mode
- AddressSanitizer (ASan)
- UndefinedBehaviorSanitizer (UBSan)

All 9 test suites passed across these configurations.

## Limitations

- CPU inference only; no CUDA or GPU support.
- Currently optimized for x86 CPUs supporting AVX2 and FMA.
- Supports a limited set of neural network operations.
- Does not include model training or automatic differentiation.
- ARM and embedded-device support have not been implemented or validated.

## Purpose

The goal of RoboInfer is to understand and explore the systems-level aspects of neural network inference, particularly computation, memory management and parallel execution on CPUs.

## License

See the repository for license information.
