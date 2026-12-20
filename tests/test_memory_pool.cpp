#include "roboinfer/memory_pool.hpp"

#include <iostream>
#include <stdexcept>
#include <atomic>
#include <thread>
#include <vector>

using namespace roboinfer;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        MemoryPool& pool = MemoryPool::instance();

        // Test 1: Allocation
        float* first = pool.allocate(100);
        check(first != nullptr, "Allocation returned null");

        for (int i = 0; i < 100; ++i) {
            first[i] = static_cast<float>(i);
        }

        // Test 2: Deallocation and reuse
        pool.deallocate(first, 100);

        float* reused = pool.allocate(100);
        check(reused == first, "Memory block was not reused");

        pool.deallocate(reused, 100);

        // Test 3: Zero-sized allocation
        check(pool.allocate(0) == nullptr,
              "Zero-sized allocation should return null");

        // Test 4: Concurrent allocations
        constexpr int thread_count = 8;
        constexpr int iterations = 1000;

        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;

        for (int t = 0; t < thread_count; ++t) {
            threads.emplace_back([&pool, &failed]() {
                for (int i = 0; i < iterations; ++i) {
                    float* ptr = pool.allocate(64);

                    if (ptr == nullptr) {
                        failed = true;
                        continue;
                    }

                    ptr[0] = 42.0f;
                    pool.deallocate(ptr, 64);
                }
            });
        }

        for (auto& thread : threads) {
            thread.join();
        }

        check(!failed, "Concurrent allocation failed");

        std::cout << "Allocation test passed\n";
        std::cout << "Memory reuse test passed\n";
        std::cout << "Zero-size allocation test passed\n";
        std::cout << "Concurrent allocation test passed\n";
        std::cout << "\nAll MemoryPool tests passed!\n";
    }
    catch (const std::exception& e) {
        std::cerr << "MemoryPool test failed: "
                  << e.what() << '\n';
        return 1;
    }

    return 0;
}