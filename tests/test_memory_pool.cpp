#include "roboinfer/thread_pool.hpp"

#include <iostream>
#include <atomic>
#include <cassert>
#include <stdexcept>
#include <vector>

int main() {

    // Test 1: Tasks execute successfully
    {
        roboinfer::ThreadPool pool(4);
        std::atomic<int> counter{0};

        std::vector<std::future<void>> futures;

        for (int i = 0; i < 100; i++) {
            futures.push_back(pool.enqueue([&counter]() {
                counter++;
            }));
        }

        for (auto& future : futures) {
            future.get();
        }

        assert(counter == 100);
    }

    // Test 2: Return values are propagated
    {
        roboinfer::ThreadPool pool(2);

        auto result = pool.enqueue([]() {
            return 42;
        });

        assert(result.get() == 42);
    }

    // Test 3: Exceptions are propagated through futures
    {
        roboinfer::ThreadPool pool(2);

        auto result = pool.enqueue([]() -> int {
            throw std::runtime_error("Expected test exception");
        });

        bool caught = false;

        try {
            result.get();
        } catch (const std::runtime_error&) {
            caught = true;
        }

        assert(caught);
    }

    // Test 4: Zero workers must be rejected
    {
        bool caught = false;

        try {
            roboinfer::ThreadPool pool(0);
        } catch (const std::invalid_argument&) {
            caught = true;
        }

        assert(caught);
    }

    std::cout << "All ThreadPool tests passed!\n";

    return 0;
}