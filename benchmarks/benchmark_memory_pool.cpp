#include "roboinfer/memory_pool.hpp"

#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>

using Clock = std::chrono::high_resolution_clock;

int main() {
    const std::size_t allocation_size = 1024;
    const int iterations = 1000000;

    volatile float checksum = 0.0f;

    // Benchmark 1: Standard heap allocation
    auto start = Clock::now();

    for (int i = 0; i < iterations; ++i) {
        float* data = new float[allocation_size];

        data[0] = static_cast<float>(i);
        checksum += data[0];

        delete[] data;
    }

    auto end = Clock::now();

    double heap_time =
        std::chrono::duration<double, std::milli>(end - start).count();

    // Benchmark 2: Custom memory pool
    auto& pool = roboinfer::MemoryPool::instance();

    start = Clock::now();

    for (int i = 0; i < iterations; ++i) {
        float* data = pool.allocate(allocation_size);

        data[0] = static_cast<float>(i);
        checksum += data[0];

        pool.deallocate(data, allocation_size);
    }

    end = Clock::now();

    double pool_time =
        std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "\nMemory Pool Benchmark\n";
    std::cout << "=====================\n";
    std::cout << "Iterations: " << iterations << "\n";
    std::cout << "Allocation size: " << allocation_size << " floats\n\n";

    std::cout << "Standard heap: " << heap_time << " ms\n";
    std::cout << "Memory pool:   " << pool_time << " ms\n";

    std::cout << "Speedup: "
              << heap_time / pool_time << "x\n";

    std::cout << "Checksum: " << checksum << "\n";

    return 0;
}
