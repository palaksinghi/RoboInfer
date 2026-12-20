#include "roboinfer/ops.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <cstddef>
#include <random>
#include <vector>

using namespace roboinfer;

void check_close(float actual, float expected) {
    assert(std::abs(actual - expected) < 1e-3f);
}

void test_basic_matmul() {
    Tensor A({2, 3});
    Tensor B({3, 2});

    float a[] = {1, 2, 3, 4, 5, 6};
    float b[] = {7, 8, 9, 10, 11, 12};

    for (std::size_t i = 0; i < 6; ++i) {
        A[i] = a[i];
        B[i] = b[i];
    }

    Tensor C = matmul(A, B);

    check_close(C[0], 58);
    check_close(C[1], 64);
    check_close(C[2], 139);
    check_close(C[3], 154);
}

void test_single_row() {
    Tensor A({1, 3});
    Tensor B({3, 2});

    A[0] = 1; A[1] = 2; A[2] = 3;

    B[0] = 1; B[1] = 2;
    B[2] = 3; B[3] = 4;
    B[4] = 5; B[5] = 6;

    Tensor C = matmul(A, B);

    check_close(C[0], 22);
    check_close(C[1], 28);
}

void test_rectangular_matmul() {
    Tensor A({3, 5});
    Tensor B({5, 7});

    for (std::size_t i = 0; i < A.size(); ++i)
        A[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.1f;

    for (std::size_t i = 0; i < B.size(); ++i)
        B[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.2f;

    Tensor C = matmul(A, B);

    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 7; ++c) {
            float expected = 0.0f;

            for (std::size_t k = 0; k < 5; ++k)
                expected += A[r * 5 + k] * B[k * 7 + c];

            check_close(C[r * 7 + c], expected);
        }
    }
}

void test_tiled_matmul() {
    Tensor A({16, 32});
    Tensor B({32, 24});

    for (std::size_t i = 0; i < A.size(); ++i)
        A[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.1f;

    for (std::size_t i = 0; i < B.size(); ++i)
        B[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.1f;

    Tensor C = matmul(A, B);

    for (std::size_t r = 0; r < 16; ++r) {
        for (std::size_t c = 0; c < 24; ++c) {
            float expected = 0.0f;

            for (std::size_t k = 0; k < 32; ++k)
                expected += A[r * 32 + k] * B[k * 24 + c];

            check_close(C[r * 24 + c], expected);
        }
    }
}

void test_parallel_matmul() {
    Tensor A({64, 128});
    Tensor B({128, 128});

    for (std::size_t i = 0; i < A.size(); ++i)
        A[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.01f;

    for (std::size_t i = 0; i < B.size(); ++i)
        B[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.01f;

    Tensor C = matmul(A, B);

    for (std::size_t r : {0U, 17U, 63U}) {
        for (std::size_t c : {0U, 31U, 127U}) {
            float expected = 0.0f;

            for (std::size_t k = 0; k < 128; ++k)
                expected += A[r * 128 + k] * B[k * 128 + c];

            check_close(C[r * 128 + c], expected);
        }
    }
}

// Randomized comparison against a simple scalar reference.
void test_randomized_matmul() {
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    const std::vector<std::vector<std::size_t>> shapes = {
        {1, 7, 5},
        {3, 11, 9},
        {8, 16, 12},
        {16, 32, 24},
        {32, 64, 48},
        {64, 128, 128},
        {40, 73, 35}
    };

    for (const auto& shape : shapes) {
        std::size_t rows = shape[0];
        std::size_t inner = shape[1];
        std::size_t cols = shape[2];

        Tensor A({rows, inner});
        Tensor B({inner, cols});

        for (std::size_t i = 0; i < A.size(); ++i)
            A[i] = distribution(generator);

        for (std::size_t i = 0; i < B.size(); ++i)
            B[i] = distribution(generator);

        Tensor C = matmul(A, B);

        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                float expected = 0.0f;

                for (std::size_t k = 0; k < inner; ++k)
                    expected += A[r * inner + k] * B[k * cols + c];

                check_close(C[r * cols + c], expected);
            }
        }
    }
}

void test_invalid_dimensions() {
    Tensor A({2, 3});
    Tensor B({4, 2});

    bool threw = false;

    try {
        Tensor C = matmul(A, B);
    } catch (const std::invalid_argument&) {
        threw = true;
    }

    assert(threw);
}

int main() {
    test_basic_matmul();
    test_single_row();
    test_rectangular_matmul();
    test_tiled_matmul();
    test_parallel_matmul();
    test_randomized_matmul();
    test_invalid_dimensions();

    std::cout << "All MatMul tests passed!" << std::endl;

    return 0;
}