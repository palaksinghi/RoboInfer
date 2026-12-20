#ifndef ROBOINFER_OPS_HPP
#define ROBOINFER_OPS_HPP

#include "roboinfer/tensor.hpp"

namespace roboinfer {

Tensor matmul(const Tensor& A, const Tensor& B);
Tensor relu(const Tensor& input);
Tensor softmax(const Tensor& input);
Tensor linear(
    const Tensor& input,
    const Tensor& weights,
    const Tensor& bias
);
Tensor linear_relu(
    const Tensor& input,
    const Tensor& weights,
    const Tensor& bias
);


}

#endif

