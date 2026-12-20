#include "roboinfer/model.hpp"
#include <iostream>

int main() {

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

    std::cout << "Prediction probabilities:\n";

    for (std::size_t i = 0; i < output.size(); i++) {
        std::cout << output[i] << " ";
    }

    std::cout << std::endl;

    return 0;
}
