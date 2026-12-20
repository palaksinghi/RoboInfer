#include "roboinfer/ops.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <immintrin.h>
#include <thread>
namespace roboinfer {

// Matrix Multiplication (Cache-friendly)
Tensor matmul(const Tensor& A, const Tensor& B) {

    const auto& a_shape = A.shape();
    const auto& b_shape = B.shape();

    if (a_shape.size() != 2 || b_shape.size() != 2) {
        throw std::invalid_argument("Matmul requires 2D tensors");
    }

    std::size_t rows_A = a_shape[0];
    std::size_t cols_A = a_shape[1];
    std::size_t rows_B = b_shape[0];
    std::size_t cols_B = b_shape[1];

    if (cols_A != rows_B) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    Tensor C({rows_A, cols_B});

    unsigned int num_threads = std::thread::hardware_concurrency();

    if (num_threads == 0) {
        num_threads = 1;
    }

    num_threads = std::min(
        static_cast<std::size_t>(num_threads),
        rows_A
    );

    auto compute_rows = [&](std::size_t start, std::size_t end) {

    for (std::size_t i = start; i < end; i++) {

        std::size_t j = 0;

        // Process 8 output columns at a time
        for (; j + 8 <= cols_B; j += 8) {

            __m256 acc = _mm256_setzero_ps();

            for (std::size_t k = 0; k < cols_A; k++) {

                __m256 a = _mm256_set1_ps(
                    A[i * cols_A + k]
                );

                __m256 b = _mm256_loadu_ps(
                    &B[k * cols_B + j]
                );

                acc = _mm256_fmadd_ps(a, b, acc);
            }

            _mm256_storeu_ps(
                &C[i * cols_B + j], acc
            );
        }

        // Handle remaining columns
        for (; j < cols_B; j++) {

            float sum = 0.0f;

            for (std::size_t k = 0; k < cols_A; k++) {
                sum += A[i * cols_A + k] *
                       B[k * cols_B + j];
            }

            C[i * cols_B + j] = sum;
        }
    }
};
   // Avoid thread creation overhead for small matrices.
std::size_t work = rows_A * cols_A * cols_B;

if (work < 1000000) {
    compute_rows(0, rows_A);
    return C;
}
    std::vector<std::thread> workers;

    std::size_t rows_per_thread = rows_A / num_threads;
    std::size_t extra_rows = rows_A % num_threads;

    std::size_t start = 0;

    for (unsigned int t = 0; t < num_threads; t++) {

        std::size_t count = rows_per_thread + (t < extra_rows);

        std::size_t end = start + count;

        workers.emplace_back(compute_rows, start, end);

        start = end;
    }

    for (auto& worker : workers) {
        worker.join();
    }

    return C;
}
// ReLU Activation
Tensor relu(const Tensor& input) {

    Tensor output(input.shape());

    for (std::size_t i = 0; i < input.size(); i++) {
        output[i] = std::max(0.0f, input[i]);
    }

    return output;
}

// Softmax Activation
Tensor softmax(const Tensor& input) {

    Tensor output(input.shape());

    float max_value = input[0];

    for (std::size_t i = 1; i < input.size(); i++) {
        max_value = std::max(max_value, input[i]);
    }

    float sum = 0.0f;

    for (std::size_t i = 0; i < input.size(); i++) {
        output[i] = std::exp(input[i] - max_value);
        sum += output[i];
    }

    for (std::size_t i = 0; i < input.size(); i++) {
        output[i] /= sum;
    }

    return output;
}

// Linear Layer
Tensor linear(
    const Tensor& input,
    const Tensor& weights,
    const Tensor& bias
) {

    if (input.shape().size() != 2 ||
        weights.shape().size() != 2 ||
        bias.shape().size() != 1) {

        throw std::invalid_argument("Invalid tensor dimensions");
    }

    if (input.shape()[1] != weights.shape()[0] ||
        weights.shape()[1] != bias.shape()[0]) {

        throw std::invalid_argument("Incompatible linear dimensions");
    }

    Tensor output = matmul(input, weights);

    std::size_t batch_size = input.shape()[0];
    std::size_t output_features = weights.shape()[1];

    for (std::size_t i = 0; i < batch_size; i++) {
        for (std::size_t j = 0; j < output_features; j++) {
            output[i * output_features + j] += bias[j];
        }
    }

    return output;
}

}
