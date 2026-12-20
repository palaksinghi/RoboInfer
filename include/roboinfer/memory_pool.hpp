#ifndef ROBOINFER_MEMORY_POOL_HPP
#define ROBOINFER_MEMORY_POOL_HPP

#include <cstddef>
#include <unordered_map>
#include <vector>
#include <mutex>

namespace roboinfer {

class MemoryPool {
private:
    std::unordered_map<std::size_t, std::vector<void*>> free_blocks_;
    std::mutex mutex_;

    MemoryPool() = default;

public:
    MemoryPool(const MemoryPool&) = delete;
    MemoryPool& operator=(const MemoryPool&) = delete;

    static MemoryPool& instance();

    float* allocate(std::size_t count);
    void deallocate(float* pointer, std::size_t count) noexcept;
    ~MemoryPool();
};

}

#endif
