#ifndef ROBOINFER_THREAD_POOL_HPP
#define ROBOINFER_THREAD_POOL_HPP

#include <vector>
#include <thread>
#include <queue>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <future>
#include <stdexcept>

namespace roboinfer {

class ThreadPool {

private:
    std::vector<std::thread> workers_;

    std::queue<std::function<void()>> tasks_;

    std::mutex queue_mutex_;

    std::condition_variable condition_;

    bool stop_;

public:

    explicit ThreadPool(std::size_t num_threads)
        : stop_(false) {

        for (std::size_t i = 0; i < num_threads; i++) {

            workers_.emplace_back([this]() {

                while (true) {

                    std::function<void()> task;

                    {
                        std::unique_lock<std::mutex> lock(
                            queue_mutex_
                        );

                        condition_.wait(lock, [this]() {
                            return stop_ || !tasks_.empty();
                        });

                        if (stop_ && tasks_.empty()) {
                            return;
                        }

                        task = std::move(tasks_.front());
                        tasks_.pop();
                    }

                    task();
                }
            });
        }
    }

    template <typename F>
    auto enqueue(F&& function)
        -> std::future<decltype(function())> {

        using ReturnType = decltype(function());

        auto task = std::make_shared<
            std::packaged_task<ReturnType()>
        >(std::forward<F>(function));

        std::future<ReturnType> result = task->get_future();

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);

            if (stop_) {
                throw std::runtime_error("ThreadPool stopped");
            }

            tasks_.emplace([task]() {
                (*task)();
            });
        }

        condition_.notify_one();

        return result;
    }

    ~ThreadPool() {

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stop_ = true;
        }

        condition_.notify_all();

        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
};

}

#endif

