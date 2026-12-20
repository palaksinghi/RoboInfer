#ifndef ROBOINFER_TENSOR_HPP
#define ROBOINFER_TENSOR_HPP

#include <vector>
#include <cstddef>

namespace roboinfer {

class Tensor {
private:
    std::vector<float> data_;
    std::vector<std::size_t> shape_;

public:
    Tensor(const std::vector<std::size_t>& shape);

    const std::vector<std::size_t>& shape() const;
    std::size_t size() const;

    float& operator[](std::size_t index);
    const float& operator[](std::size_t index) const;
};

}

#endif
