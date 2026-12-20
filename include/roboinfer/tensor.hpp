#ifndef ROBOINFER_TENSOR_HPP
#define ROBOINFER_TENSOR_HPP

#include <vector>
#include <cstddef>

namespace roboinfer {

class Tensor {

private:
    float* data_;
    std::vector<std::size_t> shape_;
    std::size_t size_;

public:
    Tensor(const std::vector<std::size_t>& shape);

    ~Tensor();

    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    void swap(Tensor& other) noexcept;

    const std::vector<std::size_t>& shape() const;
    std::size_t size() const;

    // Direct contiguous memory access
    float* data() noexcept {
        return data_;
    }

    const float* data() const noexcept {
        return data_;
    }

    // Bounds-checked access
    float& operator[](std::size_t index);
    const float& operator[](std::size_t index) const;
};

}

#endif