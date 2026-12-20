#include "roboinfer/model.hpp"

#include <iostream>
#include <chrono>

using Clock = std::chrono::steady_clock;

int main() {

    const std::size_t input_size = 784;
    const std::size_t hidden_size = 256;
    const std::size_t output_size = 10;

    roboinfer::Tensor w1({input_size, hidden_size});
    roboinfer::Tensor b1({hidden_size});
    roboinfer::Tensor w2({hidden_size, output_size});
    roboinfer::Tensor b2({output_size});

    for (std::size_t i = 0; i < w1.size(); ++i)
        w1[i] = 0.001f;

    for (std::size_t i = 0; i < w2.size(); ++i)
        w2[i] = 0.001f;

    roboinfer::Model model(w1, b1, w2, b2);
    volatile float checksum = 0.0f;
    for (std::size_t batch : {1, 8, 32, 64}) {

        roboinfer::Tensor input({batch, input_size});

        for (std::size_t i = 0; i < input.size(); ++i)
            input[i] = 1.0f;

        const int iterations = 1000;

        for (int i = 0; i < 50; ++i) {
            auto output = model.forward(input);
            checksum += output[0];
        }

        auto start = Clock::now();

        for (int i = 0; i < iterations; ++i) {
            auto output = model.forward(input);
            checksum += output[0];
        }

        auto end = Clock::now();

        double total_ms =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        double latency_us = total_ms * 1000.0 / iterations;
        double per_sample_us = latency_us / batch;

        std::cout << "Batch: " << batch
                  << " | Batch latency: " << latency_us << " us"
                  << " | Per sample: " << per_sample_us << " us"
                  << " | Throughput: "
                  << batch * iterations / (total_ms / 1000.0)
                  << " samples/sec\n";
    }

    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}
