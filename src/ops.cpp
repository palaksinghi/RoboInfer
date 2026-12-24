#include "roboinfer/ops.hpp"
#include "roboinfer/thread_pool.hpp"

#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <future>

namespace roboinfer {

static ThreadPool& get_thread_pool() {
    static ThreadPool pool(
        std::max(1u, std::thread::hardware_concurrency())
    );
    return pool;
}

Tensor matmul(const Tensor& A, const Tensor& B) {

    const auto& shape_A = A.shape();
    const auto& shape_B = B.shape();

    if (shape_A.size() != 2 || shape_B.size() != 2) {
        throw std::invalid_argument("MatMul requires 2D tensors");
    }

    const std::size_t rows_A = shape_A[0];
    const std::size_t cols_A = shape_A[1];
    const std::size_t rows_B = shape_B[0];
    const std::size_t cols_B = shape_B[1];

    if (cols_A != rows_B) {
        throw std::invalid_argument("Incompatible MatMul dimensions");
    }

    Tensor C({rows_A, cols_B});

    const float* a_data = A.data();
    const float* b_data = B.data();
    float* c_data = C.data();
        auto compute_original = [&](std::size_t start,
                                std::size_t end) {

        for (std::size_t i = start; i < end; i++) {

            const float* a_row = a_data + i * cols_A;
            float* c_row = c_data + i * cols_B;

            std::size_t j = 0;

            for (; j + 8 <= cols_B; j += 8) {

                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();

                std::size_t k = 0;

                for (; k + 4 <= cols_A; k += 4) {

                    __m256 a0 = _mm256_set1_ps(a_row[k]);
                    __m256 a1 = _mm256_set1_ps(a_row[k + 1]);
                    __m256 a2 = _mm256_set1_ps(a_row[k + 2]);
                    __m256 a3 = _mm256_set1_ps(a_row[k + 3]);

                    __m256 b0 = _mm256_loadu_ps(
                        b_data + k * cols_B + j);

                    __m256 b1 = _mm256_loadu_ps(
                        b_data + (k + 1) * cols_B + j);

                    __m256 b2 = _mm256_loadu_ps(
                        b_data + (k + 2) * cols_B + j);

                    __m256 b3 = _mm256_loadu_ps(
                        b_data + (k + 3) * cols_B + j);

                    acc0 = _mm256_fmadd_ps(a0, b0, acc0);
                    acc1 = _mm256_fmadd_ps(a1, b1, acc1);
                    acc2 = _mm256_fmadd_ps(a2, b2, acc2);
                    acc3 = _mm256_fmadd_ps(a3, b3, acc3);
                }

                __m256 acc = _mm256_add_ps(
                    _mm256_add_ps(acc0, acc1),
                    _mm256_add_ps(acc2, acc3)
                );

                for (; k < cols_A; k++) {

                    __m256 a = _mm256_set1_ps(a_row[k]);

                    __m256 b = _mm256_loadu_ps(
                        b_data + k * cols_B + j);

                    acc = _mm256_fmadd_ps(a, b, acc);
                }

                _mm256_storeu_ps(c_row + j, acc);
            }

            for (; j < cols_B; j++) {

                float sum = 0.0f;

                for (std::size_t k = 0; k < cols_A; k++) {
                    sum += a_row[k] * b_data[k * cols_B + j];
                }

                c_row[j] = sum;
            }
        }
    };

    auto compute_tiled = [&](std::size_t start,
                             std::size_t end) {

        constexpr std::size_t ROW_TILE = 4;
        constexpr std::size_t COL_TILE = 8;
        constexpr std::size_t K_TILE = 64;

        for (std::size_t i = start;
             i + ROW_TILE <= end;
             i += ROW_TILE) {

            const float* row0 = a_data + i * cols_A;
            const float* row1 = a_data + (i + 1) * cols_A;
            const float* row2 = a_data + (i + 2) * cols_A;
            const float* row3 = a_data + (i + 3) * cols_A;

            std::size_t j = 0;

            for (; j + COL_TILE <= cols_B; j += COL_TILE) {

                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();

                for (std::size_t kb = 0;
                     kb < cols_A;
                     kb += K_TILE) {

                    const std::size_t kend =
                        std::min(kb + K_TILE, cols_A);

                    for (std::size_t k = kb; k < kend; k++) {

                        __m256 b = _mm256_loadu_ps(
                            b_data + k * cols_B + j
                        );

                        acc0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(row0[k]), b, acc0
                        );

                        acc1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(row1[k]), b, acc1
                        );

                        acc2 = _mm256_fmadd_ps(
                            _mm256_set1_ps(row2[k]), b, acc2
                        );

                        acc3 = _mm256_fmadd_ps(
                            _mm256_set1_ps(row3[k]), b, acc3
                        );
                    }
                }

                _mm256_storeu_ps(
                    c_data + i * cols_B + j, acc0
                );

                _mm256_storeu_ps(
                    c_data + (i + 1) * cols_B + j, acc1
                );

                _mm256_storeu_ps(
                    c_data + (i + 2) * cols_B + j, acc2
                );

                _mm256_storeu_ps(
                    c_data + (i + 3) * cols_B + j, acc3
                );
            }

            for (; j < cols_B; j++) {

                for (std::size_t r = 0; r < ROW_TILE; r++) {

                    const float* a_row =
                        a_data + (i + r) * cols_A;

                    float sum = 0.0f;

                    for (std::size_t k = 0;
                         k < cols_A;
                         k++) {

                        sum += a_row[k] *
                               b_data[k * cols_B + j];
                    }

                    c_data[(i + r) * cols_B + j] = sum;
                }
            }
        }

        compute_original(
            start + ((end - start) / ROW_TILE) * ROW_TILE,
            end
        );
    };

    auto compute_selected = [&](std::size_t start,
                                std::size_t end) {

        if (rows_A >= 8) {
            compute_tiled(start, end);
        } else {
            compute_original(start, end);
        }
    };

    const std::size_t work = rows_A * cols_A * cols_B;

    const unsigned int num_threads =
        std::max(1u, std::thread::hardware_concurrency());

    constexpr std::size_t PARALLEL_THRESHOLD = 1000000;

    if (work < PARALLEL_THRESHOLD || num_threads <= 1) {

        compute_selected(0, rows_A);

    } else {

        ThreadPool& pool = get_thread_pool();

        const std::size_t threads =
            rows_A >= 8
                ? std::min<std::size_t>(num_threads, rows_A / 4)
                : std::min<std::size_t>(num_threads, rows_A);
        

        const std::size_t rows_per_thread =
            (rows_A + threads - 1) / threads;

        std::vector<std::future<void>> futures;

        for (std::size_t t = 0; t < threads; t++) {

            const std::size_t start = t * rows_per_thread;

            const std::size_t end =
                std::min(start + rows_per_thread, rows_A);

            if (start >= end) break;

            futures.emplace_back(
                pool.enqueue([&, start, end]() {
                    compute_selected(start, end);
                })
            );
        }

        for (auto& future : futures) {
            future.get();
        }
    }

    return C;
}

Tensor relu(const Tensor& input) {

    Tensor output(input.shape());

    const float* in = input.data();
    float* out = output.data();

    const std::size_t n = input.size();

    const __m256 zero = _mm256_setzero_ps();

    std::size_t i = 0;

    for (; i + 8 <= n; i += 8) {

        __m256 values = _mm256_loadu_ps(in + i);

        values = _mm256_max_ps(values, zero);

        _mm256_storeu_ps(out + i, values);
    }

    for (; i < n; i++) {
        out[i] = std::max(0.0f, in[i]);
    }

    return output;
}

Tensor softmax(const Tensor& input) {

    Tensor output(input.shape());

    const float* in = input.data();
    float* out = output.data();

    const std::size_t n = input.size();

    float max_value = in[0];

    for (std::size_t i = 1; i < n; i++) {
        max_value = std::max(max_value, in[i]);
    }

    float sum = 0.0f;

    for (std::size_t i = 0; i < n; i++) {

        out[i] = std::exp(in[i] - max_value);

        sum += out[i];
    }

    for (std::size_t i = 0; i < n; i++) {
        out[i] /= sum;
    }

    return output;
}

Tensor linear(const Tensor& input,
              const Tensor& weights,
              const Tensor& bias) {

    Tensor output = matmul(input, weights);

    const auto& output_shape = output.shape();

    if (bias.shape().size() != 1 ||
        bias.size() != output_shape[1]) {

        throw std::invalid_argument(
            "Invalid bias dimensions for linear"
        );
    }

    float* out = output.data();
    const float* b = bias.data();

    const std::size_t rows = output_shape[0];
    const std::size_t cols = output_shape[1];

    for (std::size_t i = 0; i < rows; i++) {

        float* row = out + i * cols;

        for (std::size_t j = 0; j < cols; j++) {
            row[j] += b[j];
        }
    }

    return output;
}

Tensor linear_relu(const Tensor& input,
                   const Tensor& weights,
                   const Tensor& bias) {

    const auto& input_shape = input.shape();
    const auto& weight_shape = weights.shape();
    const auto& bias_shape = bias.shape();

    if (input_shape.size() != 2 ||
        weight_shape.size() != 2 ||
        bias_shape.size() != 1) {

        throw std::invalid_argument(
            "Invalid tensor dimensions for linear_relu"
        );
    }

    if (input_shape[1] != weight_shape[0] ||
        weight_shape[1] != bias_shape[0]) {

        throw std::invalid_argument(
            "Incompatible linear_relu dimensions"
        );
    }

    Tensor output = matmul(input, weights);

    float* out = output.data();
    const float* b = bias.data();

    const std::size_t rows = input_shape[0];
    const std::size_t cols = weight_shape[1];

    const __m256 zero = _mm256_setzero_ps();

    for (std::size_t i = 0; i < rows; i++) {

        float* row = out + i * cols;

        std::size_t j = 0;

        for (; j + 8 <= cols; j += 8) {

            __m256 values = _mm256_loadu_ps(row + j);
            __m256 biases = _mm256_loadu_ps(b + j);

            values = _mm256_add_ps(values, biases);
            values = _mm256_max_ps(values, zero);

            _mm256_storeu_ps(row + j, values);
        }

        for (; j < cols; j++) {
            row[j] = std::max(0.0f, row[j] + b[j]);
        }
    }

    return output;
}

}