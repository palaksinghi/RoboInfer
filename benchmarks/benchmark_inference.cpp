#include "roboinfer/model.hpp"

#include <iostream>
#include <chrono>
#include <vector>

using Clock = std::chrono::steady_clock;

int main() {

    const std::size_t input_size = 784;
    const std::size_t hidden_size = 256;
    const std::size_t output_size = 10;

    const int warmup = 100;
    const int iterations = 10000;

    roboinfer::Tensor w1({input_size, hidden_size});
    roboinfer::Tensor b1({hidden_size});

    roboinfer::Tensor w2({hidden_size, output_size});
    roboinfer::Tensor b2({output_size});

    roboinfer::Tensor input({1, input_size});

    // Initialize deterministic values
    for (std::size_t i = 0; i < w1.size(); ++i)
        w1[i] = 0.001f;

    for (std::size_t i = 0; i < w2.size(); ++i)
        w2[i] = 0.001f;

    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = 1.0f;

    roboinfer::Model model(w1, b1, w2, b2);

    volatile float checksum = 0.0f;

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        roboinfer::Tensor output = model.forward(input);
        checksum += output[0];
    }

    auto start = Clock::now();

    for (int i = 0; i < iterations; ++i) {
        roboinfer::Tensor output = model.forward(input);
        checksum += output[0];
    }

    auto end = Clock::now();

    double total_ms =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    double avg_us = total_ms * 1000.0 / iterations;
    double throughput = iterations / (total_ms / 1000.0);

    std::cout << "\nRoboInfer Inference Benchmark\n";
    std::cout << "-----------------------------\n";
    std::cout << "Architecture: 784 -> 256 -> 10\n";
    std::cout << "Batch size: 1\n";
    std::cout << "Iterations: " << iterations << '\n';
    std::cout << "Total time: " << total_ms << " ms\n";
    std::cout << "Average latency: " << avg_us << " us\n";
    std::cout << "Throughput: " << throughput << " inferences/sec\n";
    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}

