#include "roboinfer/memory_pool.hpp"

#include <new>

namespace roboinfer {

MemoryPool& MemoryPool::instance() {
    static MemoryPool pool;
    return pool;
}

float* MemoryPool::allocate(std::size_t count) {
    if (count == 0) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    auto& blocks = free_blocks_[count];

    if (!blocks.empty()) {
        float* pointer = static_cast<float*>(blocks.back());
        blocks.pop_back();
        return pointer;
    }

    return new float[count]();
}

void MemoryPool::deallocate(
    float* pointer,
    std::size_t count
) noexcept {

    if (pointer == nullptr) {
        return;
    }

    try {
        std::lock_guard<std::mutex> lock(mutex_);
        free_blocks_[count].push_back(pointer);
    }
    catch (...) {
        // If caching fails, release the memory directly.
        delete[] pointer;
    }
}

MemoryPool::~MemoryPool() {
    for (auto& entry : free_blocks_) {
        for (void* block : entry.second) {
            delete[] static_cast<float*>(block);
        }
    }
}

}