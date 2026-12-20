#include "roboinfer/ops.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

int main() {

    roboinfer::Tensor input({3});

    input[0] = 2.0f;
    input[1] = 1.0f;
    input[2] = 0.1f;

    roboinfer::Tensor output = roboinfer::softmax(input);

    float sum = 0.0f;

    for (int i = 0; i < 3; i++) {
        std::cout << output[i] << " ";
        sum += output[i];
    }

    assert(std::abs(sum - 1.0f) < 1e-5);

    std::cout << "\nSoftmax tests passed!\n";

    return 0;
}
