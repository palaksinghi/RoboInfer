#include "roboinfer/ops.hpp"
#include <iostream>
#include <cassert>

int main() {

    roboinfer::Tensor input({5});

    input[0] = -3.0f;
    input[1] = -1.0f;
    input[2] = 0.0f;
    input[3] = 2.0f;
    input[4] = 5.0f;

    roboinfer::Tensor output = roboinfer::relu(input);

    float expected[] = {0, 0, 0, 2, 5};

    for (int i = 0; i < 5; i++) {
        assert(output[i] == expected[i]);
        std::cout << output[i] << " ";
    }

    std::cout << "\nReLU tests passed!\n";

    return 0;
}

