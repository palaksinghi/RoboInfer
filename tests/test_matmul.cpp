#include "roboinfer/ops.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

int main() {

    roboinfer::Tensor A({2, 3});
    roboinfer::Tensor B({3, 2});

    float a[] = {1, 2, 3, 4, 5, 6};
    float b[] = {7, 8, 9, 10, 11, 12};

    for (int i = 0; i < 6; i++) {
        A[i] = a[i];
        B[i] = b[i];
    }

    roboinfer::Tensor C = roboinfer::matmul(A, B);

    assert(C.shape()[0] == 2);
    assert(C.shape()[1] == 2);

    assert(std::abs(C[0] - 58.0f) < 1e-5);
    assert(std::abs(C[1] - 64.0f) < 1e-5);
    assert(std::abs(C[2] - 139.0f) < 1e-5);
    assert(std::abs(C[3] - 154.0f) < 1e-5);

    std::cout << "Matrix multiplication result:\n";

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            std::cout << C[i * 2 + j] << " ";
        }
        std::cout << "\n";
    }

    std::cout << "All matrix multiplication tests passed!\n";

    return 0;
}
