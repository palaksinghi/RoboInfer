#include "roboinfer/tensor.hpp"

#include <iostream>
#include <chrono>
#include <vector>

using Clock = std::chrono::steady_clock;

int main() {
    const int iterations = 1000000;
    const std::vector<std::size_t> shape = {1024};

    volatile float checksum = 0.0f;

    auto start = Clock::now();

    for (int i = 0; i < iterations; ++i) {
        roboinfer::Tensor tensor(shape);
        tensor[0] = static_cast<float>(i);
        checksum += tensor[0];
    }

    auto end = Clock::now();

    double elapsed = std::chrono::duration<double, std::milli>(
        end - start
    ).count();

    std::cout << "Tensor Allocation Benchmark\n";
    std::cout << "Iterations: " << iterations << '\n';
    std::cout << "Tensor size: 1024 floats\n";
    std::cout << "Total time: " << elapsed << " ms\n";
    std::cout << "Average time: "
              << elapsed * 1000.0 / iterations << " microseconds\n";
    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}

