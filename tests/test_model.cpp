#include "roboinfer/model.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

int main() {

    // First layer: 3 inputs -> 4 hidden neurons
    roboinfer::Tensor weights1({3, 4});
    roboinfer::Tensor bias1({4});

    // Second layer: 4 hidden neurons -> 2 outputs
    roboinfer::Tensor weights2({4, 2});
    roboinfer::Tensor bias2({2});

    // Initialize weights
    for (std::size_t i = 0; i < weights1.size(); i++) {
        weights1[i] = 0.1f;
    }

    for (std::size_t i = 0; i < weights2.size(); i++) {
        weights2[i] = 0.2f;
    }

    // Initialize biases
    for (std::size_t i = 0; i < bias1.size(); i++) {
        bias1[i] = 0.1f;
    }

    for (std::size_t i = 0; i < bias2.size(); i++) {
        bias2[i] = 0.0f;
    }

    roboinfer::Model model(
        "models/weights1.txt",
	 "models/bias1.txt",
	 "models/weights2.txt",
	 "models/bias2.txt"
    );

    roboinfer::Tensor input({1, 3});

    input[0] = 1.0f;
    input[1] = 2.0f;
    input[2] = 3.0f;

    roboinfer::Tensor output = model.forward(input);

    float sum = 0.0f;

    for (std::size_t i = 0; i < output.size(); i++) {
        std::cout << output[i] << " ";
        sum += output[i];
    }

    assert(std::abs(sum - 1.0f) < 1e-5);

    std::cout << "\nModel forward pass successful!\n";

    return 0;
}

