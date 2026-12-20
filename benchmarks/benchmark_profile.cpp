#include "roboinfer/ops.hpp"

#include <iostream>
#include <chrono>

using Clock = std::chrono::steady_clock;

template <typename Function>
double measure(Function function, int iterations) {
    for (int i = 0; i < 100; ++i)
        function();

    auto start = Clock::now();

    for (int i = 0; i < iterations; ++i)
        function();

    auto end = Clock::now();

    return std::chrono::duration<double, std::micro>(
        end - start
    ).count() / iterations;
}

int main() {
    const int iterations = 10000;

    roboinfer::Tensor input({1, 784});
    roboinfer::Tensor w1({784, 256});
    roboinfer::Tensor b1({256});
    roboinfer::Tensor w2({256, 10});
    roboinfer::Tensor b2({10});

    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = 1.0f;

    for (std::size_t i = 0; i < w1.size(); ++i)
        w1[i] = 0.001f;

    for (std::size_t i = 0; i < w2.size(); ++i)
        w2[i] = 0.001f;

    auto hidden = roboinfer::linear(input, w1, b1);
    auto activated = roboinfer::relu(hidden);
    auto logits = roboinfer::linear(activated, w2, b2);

    volatile float checksum = 0.0f;

    double first = measure([&]() {
        auto result = roboinfer::matmul(input, w1);
        checksum += result[0];
    }, iterations);

    double relu_time = measure([&]() {
        auto result = roboinfer::relu(hidden);
        checksum += result[0];
    }, iterations);

    double second = measure([&]() {
        auto result = roboinfer::matmul(activated, w2);
        checksum += result[0];
    }, iterations);

    double softmax_time = measure([&]() {
        auto result = roboinfer::softmax(logits);
        checksum += result[0];
    }, iterations);

    std::cout << "\nOperation Profiling\n";
    std::cout << "-------------------\n";
    std::cout << "First MatMul:  " << first << " us\n";
    std::cout << "ReLU:          " << relu_time << " us\n";
    std::cout << "Second MatMul: " << second << " us\n";
    std::cout << "Softmax:       " << softmax_time << " us\n";
    std::cout << "Checksum:      " << checksum << '\n';

    return 0;
}

