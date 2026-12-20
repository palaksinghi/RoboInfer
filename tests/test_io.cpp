#include "roboinfer/io.hpp"
#include <iostream>
#include <cassert>

int main() {

    roboinfer::Tensor tensor =
        roboinfer::load_tensor("models/sample_weights.txt");

    assert(tensor.shape().size() == 2);
    assert(tensor.shape()[0] == 2);
    assert(tensor.shape()[1] == 3);

    assert(tensor[0] == 1.0f);
    assert(tensor[5] == 6.0f);

    std::cout << "Loaded tensor shape: ";

    for (auto dim : tensor.shape()) {
        std::cout << dim << " ";
    }

    std::cout << "\nTensor values: ";

    for (std::size_t i = 0; i < tensor.size(); i++) {
        std::cout << tensor[i] << " ";
    }

    std::cout << "\nTensor loader tests passed!\n";

    return 0;
}
