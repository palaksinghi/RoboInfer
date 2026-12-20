#ifndef ROBOINFER_MODEL_HPP
#define ROBOINFER_MODEL_HPP

#include "roboinfer/ops.hpp"
#include <string>

namespace roboinfer {

class Model {

private:
    Tensor weights1_;
    Tensor bias1_;

    Tensor weights2_;
    Tensor bias2_;

public:

    // Constructor using manually supplied tensors
    Model(
        const Tensor& weights1,
        const Tensor& bias1,
        const Tensor& weights2,
        const Tensor& bias2
    );

    // Constructor loading tensors from files
    Model(
        const std::string& weights1_path,
        const std::string& bias1_path,
        const std::string& weights2_path,
        const std::string& bias2_path
    );

    // Execute the neural network
    Tensor forward(const Tensor& input);
};

}

#endif
