#include "roboinfer/tensor.hpp"
#include <iostream>
#include <cassert>

int main() {

    roboinfer::Tensor tensor({2, 3});

    assert(tensor.size() == 6);

    tensor[0] = 1.0f;
    tensor[1] = 2.0f;
    tensor[2] = 3.0f;
    tensor[3] = 4.0f;
    tensor[4] = 5.0f;
    tensor[5] = 6.0f;

    assert(tensor[0] == 1.0f);
    assert(tensor[5] == 6.0f);

    std::cout << "Tensor shape: ";

    for (auto dimension : tensor.shape()) {
        std::cout << dimension << " ";
    }

    std::cout << "\nTensor size: " << tensor.size();
    std::cout << "\nAll tensor tests passed!\n";

    return 0;
}
