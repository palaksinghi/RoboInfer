#include <iostream>
#include <chrono>
#include <vector>
#include <cstddef>
#include "roboinfer/ops.hpp"

struct Shape {
    int M;
    int K;
    int N;
    const char* name;
};

int main() {

    std::vector<Shape> shapes = {
        {1, 784, 256, "First layer - batch 1"},
        {1, 256, 10,  "Second layer - batch 1"},
        {8, 784, 256, "First layer - batch 8"},
        {32, 784, 256, "First layer - batch 32"},
        {64, 784, 256, "First layer - batch 64"}
    };

    volatile float checksum = 0.0f;

    for (const auto& s : shapes) {

        roboinfer::Tensor A({
            static_cast<std::size_t>(s.M),
            static_cast<std::size_t>(s.K)
        });

        roboinfer::Tensor B({
            static_cast<std::size_t>(s.K),
            static_cast<std::size_t>(s.N)
        });

        for (std::size_t i = 0; i < A.size(); i++)
            A[i] = 0.5f;

        for (std::size_t i = 0; i < B.size(); i++)
            B[i] = 0.2f;

        for (int i = 0; i < 10; i++) {
            auto output = roboinfer::matmul(A, B);
            checksum += output[0];
        }

        const int iterations = 200;

        auto start = std::chrono::steady_clock::now();

        for (int i = 0; i < iterations; i++) {
            auto output = roboinfer::matmul(A, B);
            checksum += output[0];
        }

        auto end = std::chrono::steady_clock::now();

        double avg_us =
            std::chrono::duration<double, std::micro>(
                end - start
            ).count() / iterations;

        std::cout << s.name
                  << " | " << s.M << "x" << s.K
                  << " * " << s.K << "x" << s.N
                  << " | " << avg_us << " us\n";
    }

    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}