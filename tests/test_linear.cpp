#include "roboinfer/ops.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

int main() {

    // Input: 1 batch, 3 features
    roboinfer::Tensor input({1, 3});

    input[0] = 1.0f;
    input[1] = 2.0f;
    input[2] = 3.0f;

    // Weights: 3 input features, 2 output features
    roboinfer::Tensor weights({3, 2});

    float w[] = {
        1, 2,
        3, 4,
        5, 6
    };

    for (int i = 0; i < 6; i++) {
        weights[i] = w[i];
    }

    // Bias: 2 output features
    roboinfer::Tensor bias({2});

    bias[0] = 1.0f;
    bias[1] = 1.0f;

    roboinfer::Tensor output =
        roboinfer::linear(input, weights, bias);

    // Expected: [23, 29]
    assert(std::abs(output[0] - 23.0f) < 1e-5);
    assert(std::abs(output[1] - 29.0f) < 1e-5);

    std::cout << "Linear output: "
              << output[0] << " "
              << output[1] << "\n";

    std::cout << "Linear layer tests passed!\n";

    return 0;
}

