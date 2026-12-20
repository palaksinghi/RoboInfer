#include "roboinfer/model.hpp"
#include "roboinfer/io.hpp"

namespace roboinfer {

// Constructor using manually supplied tensors
Model::Model(
    const Tensor& weights1,
    const Tensor& bias1,
    const Tensor& weights2,
    const Tensor& bias2
)
    : weights1_(weights1),
      bias1_(bias1),
      weights2_(weights2),
      bias2_(bias2) {
}

// Constructor loading tensors from files
Model::Model(
    const std::string& weights1_path,
    const std::string& bias1_path,
    const std::string& weights2_path,
    const std::string& bias2_path
)
    : weights1_(load_tensor(weights1_path)),
      bias1_(load_tensor(bias1_path)),
      weights2_(load_tensor(weights2_path)),
      bias2_(load_tensor(bias2_path)) {
}

// Execute the neural network
Tensor Model::forward(const Tensor& input) {

    // Fused Linear + Bias + ReLU
    Tensor hidden = linear_relu(input, weights1_, bias1_);

    // Output layer
    Tensor output = linear(hidden, weights2_, bias2_);

    // Final probability distribution
    output = softmax(output);

    return output;
}

}
