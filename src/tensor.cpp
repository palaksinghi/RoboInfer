#include "roboinfer/tensor.hpp"
#include <stdexcept>
#include <limits>

namespace roboinfer {

Tensor::Tensor(const std::vector<std::size_t>& shape)
    : shape_(shape) {

    if (shape.empty()) {
        throw std::invalid_argument("Tensor shape cannot be empty");
    }

    std::size_t total = 1;

    for (std::size_t dimension : shape) {
        if (dimension == 0) {
            throw std::invalid_argument("Tensor dimensions cannot be zero");
        }

        if (total > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::overflow_error("Tensor size overflow");
        }

        total *= dimension;
    }

    data_.resize(total, 0.0f);
}

const std::vector<std::size_t>& Tensor::shape() const {
    return shape_;
}

std::size_t Tensor::size() const {
    return data_.size();
}

float& Tensor::operator[](std::size_t index) {
    return data_.at(index);
}

const float& Tensor::operator[](std::size_t index) const {
    return data_.at(index);
}

}

