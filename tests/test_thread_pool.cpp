#include "roboinfer/thread_pool.hpp"

#include <iostream>
#include <atomic>
#include <stdexcept>
#include <vector>
#include <thread>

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

            for (auto& future : futures)
                future.get();

            check(counter == 100, "Not all tasks executed");
        }

        // Test 2: Return values.
        {
            ThreadPool pool(2);
            auto result = pool.enqueue([]() { return 42; });

            check(result.get() == 42, "Incorrect return value");
        }

        // Test 3: Exception propagation.
        {
            ThreadPool pool(2);

            auto result = pool.enqueue([]() -> int {
                throw std::runtime_error("Expected exception");
            });

            bool caught = false;

            try {
                result.get();
            } catch (const std::runtime_error&) {
                caught = true;
            }

            check(caught, "Task exception was not propagated");
        }

        // Test 4: Zero workers rejected.
        {
            bool caught = false;

            try {
                ThreadPool pool(0);
            } catch (const std::invalid_argument&) {
                caught = true;
            }

            check(caught, "Zero-worker pool was accepted");
        }

        // Test 5: Destructor drains queued tasks.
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

            check(counter == 500, "Destructor did not finish queued tasks");
        }

        // Test 6: Multiple producers submit concurrently.
        {
            constexpr int producers = 8;
            constexpr int tasks_per_producer = 1000;

            ThreadPool pool(4);
            std::atomic<int> counter{0};

            std::vector<std::thread> producer_threads;
            std::vector<std::vector<std::future<void>>> futures(producers);

            for (int p = 0; p < producers; ++p) {
                producer_threads.emplace_back([&, p]() {
                    for (int i = 0; i < tasks_per_producer; ++i) {
                        futures[p].push_back(
                            pool.enqueue([&counter]() {
                                counter.fetch_add(1);
                            })
                        );
                    }
                });
            }

            for (auto& thread : producer_threads)
                thread.join();

            for (auto& producer_futures : futures) {
                for (auto& future : producer_futures)
                    future.get();
            }

            check(
                counter == producers * tasks_per_producer,
                "Concurrent task submission failed"
            );
        }

        std::cout << "All ThreadPool tests passed!\n";
    }
    catch (const std::exception& e) {
        std::cerr << "ThreadPool test failed: "
                  << e.what() << '\n';
        return 1;
    }

    return 0;
}