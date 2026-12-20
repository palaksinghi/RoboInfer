#include "roboinfer/ops.hpp"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <immintrin.h>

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

    for (std::size_t i = 0; i < rows_A; i++) {

        for (std::size_t k = 0; k < cols_A; k++) {

            __m256 a = _mm256_set1_ps(A[i * cols_A + k]);

            std::size_t j = 0;

            for (; j + 8 <= cols_B; j += 8) {

                __m256 b = _mm256_loadu_ps(&B[k * cols_B + j]);

                __m256 c = _mm256_loadu_ps(&C[i * cols_B + j]);

                c = _mm256_fmadd_ps(a, b, c);

                _mm256_storeu_ps(&C[i * cols_B + j], c);
            }

            for (; j < cols_B; j++) {
                C[i * cols_B + j] +=
                    A[i * cols_A + k] * B[k * cols_B + j];
            }
        }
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
