#include "roboinfer/tensor.hpp"
#include "roboinfer/memory_pool.hpp"

#include <stdexcept>
#include <limits>
#include <utility>

namespace roboinfer {

Tensor::Tensor(const std::vector<std::size_t>& shape)
    : data_(nullptr), shape_(shape), size_(1) {

    if (shape_.empty()) {
        throw std::invalid_argument(
            "Tensor shape cannot be empty"
        );
    }

    for (std::size_t dimension : shape_) {

        if (dimension == 0) {
            throw std::invalid_argument(
                "Tensor dimensions cannot be zero"
            );
        }

        if (size_ >
            std::numeric_limits<std::size_t>::max() / dimension) {

            throw std::overflow_error(
                "Tensor size overflow"
            );
        }

        size_ *= dimension;
    }

    data_ = MemoryPool::instance().allocate(size_);

    for (std::size_t i = 0; i < size_; ++i) {
        data_[i] = 0.0f;
    }
}

Tensor::~Tensor() {

    if (data_ != nullptr) {
        MemoryPool::instance().deallocate(data_, size_);
    }
}

Tensor::Tensor(const Tensor& other)
    : data_(nullptr),
      shape_(other.shape_),
      size_(other.size_) {

    data_ = MemoryPool::instance().allocate(size_);

    for (std::size_t i = 0; i < size_; ++i) {
        data_[i] = other.data_[i];
    }
}

Tensor& Tensor::operator=(const Tensor& other) {

    if (this != &other) {

        Tensor temporary(other);

        swap(temporary);
    }

    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_),
      shape_(std::move(other.shape_)),
      size_(other.size_) {

    other.data_ = nullptr;
    other.size_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {

    if (this != &other) {

        if (data_ != nullptr) {
            MemoryPool::instance().deallocate(data_, size_);
        }

        data_ = other.data_;
        shape_ = std::move(other.shape_);
        size_ = other.size_;

        other.data_ = nullptr;
        other.size_ = 0;
    }

    return *this;
}

void Tensor::swap(Tensor& other) noexcept {

    std::swap(data_, other.data_);
    shape_.swap(other.shape_);
    std::swap(size_, other.size_);
}

const std::vector<std::size_t>& Tensor::shape() const {
    return shape_;
}

std::size_t Tensor::size() const {
    return size_;
}

float& Tensor::operator[](std::size_t index) {

    if (index >= size_) {
        throw std::out_of_range(
            "Tensor index out of range"
        );
    }

    return data_[index];
}

const float& Tensor::operator[](std::size_t index) const {

    if (index >= size_) {
        throw std::out_of_range(
            "Tensor index out of range"
        );
    }

    return data_[index];
}

}