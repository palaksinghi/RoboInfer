#include "roboinfer/thread_pool.hpp"

#include <iostream>
#include <atomic>
#include <stdexcept>
#include <vector>

using namespace roboinfer;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        // Test 1: All submitted tasks execute.
        {
            ThreadPool pool(4);
            std::atomic<int> counter{0};
            std::vector<std::future<void>> futures;

            for (int i = 0; i < 100; ++i) {
                futures.push_back(pool.enqueue([&counter]() {
                    counter++;
                }));
            }

            for (auto& future : futures) {
                future.get();
            }

            check(counter == 100, "Not all tasks executed");
        }

        // Test 2: Return values are propagated.
        {
            ThreadPool pool(2);

            auto result = pool.enqueue([]() {
                return 42;
            });

            check(result.get() == 42, "Incorrect return value");
        }

        // Test 3: Exceptions are propagated.
        {
            ThreadPool pool(2);

            auto result = pool.enqueue([]() -> int {
                throw std::runtime_error("Expected exception");
            });

            bool caught = false;

            try {
                result.get();
            }
            catch (const std::runtime_error&) {
                caught = true;
            }

            check(caught, "Task exception was not propagated");
        }

        // Test 4: Zero workers are rejected.
        {
            bool caught = false;

            try {
                ThreadPool pool(0);
            }
            catch (const std::invalid_argument&) {
                caught = true;
            }

            check(caught, "Zero-worker pool was accepted");
        }

        // Test 5: Destructor waits for queued tasks.
        {
            std::atomic<int> counter{0};

            {
                ThreadPool pool(2);

                for (int i = 0; i < 500; ++i) {
                    pool.enqueue([&counter]() {
                        counter++;
                    });
                }
            }

            check(counter == 500,
                  "Destructor did not finish queued tasks");
        }

        std::cout << "Task execution passed\n";
        std::cout << "Return value test passed\n";
        std::cout << "Exception propagation passed\n";
        std::cout << "Zero-worker rejection passed\n";
        std::cout << "Shutdown drain test passed\n";

        std::cout << "\nAll ThreadPool tests passed!\n";
    }
    catch (const std::exception& e) {
        std::cerr << "ThreadPool test failed: "
                  << e.what() << '\n';
        return 1;
    }

    return 0;
}