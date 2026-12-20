#include <iostream>
#include <chrono>
#include "roboinfer/ops.hpp"

int main() {

    int sizes[] = {64, 128, 256, 512};

    for (int N : sizes) {

        roboinfer::Tensor A({static_cast<std::size_t>(N), static_cast<std::size_t>(N)});
        roboinfer::Tensor B({static_cast<std::size_t>(N), static_cast<std::size_t>(N)});

        for (std::size_t i = 0; i < A.size(); i++) {
            A[i] = 0.5f;
            B[i] = 0.2f;
        }

        // Warm-up
        for (int i = 0; i < 5; i++) {
            roboinfer::matmul(A, B);
        }

        const int iterations = 50;

        auto start = std::chrono::high_resolution_clock::now();

        for (int i = 0; i < iterations; i++) {
            roboinfer::matmul(A, B);
        }

        auto end = std::chrono::high_resolution_clock::now();

        double total_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        double avg_ms = total_ms / iterations;

        double operations = 2.0 * N * N * N;

        double gflops = operations / (avg_ms * 1e6);

        std::cout << "Size: " << N << "x" << N
                  << " | Average: " << avg_ms << " ms"
                  << " | GFLOPS: " << gflops
                  << std::endl;
    }

    return 0;
}
