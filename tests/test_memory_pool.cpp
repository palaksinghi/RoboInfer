#include "roboinfer/tensor.hpp"
#include "roboinfer/memory_pool.hpp"

#include <cassert>
#include <iostream>

int main() {
    // Test 1: Allocation and reuse
    float* reused = roboinfer::MemoryPool::instance().allocate(10);
    for (int i = 0; i < 10; ++i) {
        reused[i] = 99.0f;
    }
    roboinfer::MemoryPool::instance().deallocate(reused, 10);
    roboinfer::Tensor fresh({10});
    for (int i = 0; i < 10; ++i) {
        assert(fresh[i] == 0.0f);
    }
    float* first = roboinfer::MemoryPool::instance().allocate(10);
    assert(first != nullptr);

    roboinfer::MemoryPool::instance().deallocate(first, 10);

    float* second = roboinfer::MemoryPool::instance().allocate(10);
    assert(first == second);

    roboinfer::MemoryPool::instance().deallocate(second, 10);

    // Test 2: Deep copy
    roboinfer::Tensor original({3});
    original[0] = 10.0f;

    roboinfer::Tensor copy(original);
    copy[0] = 20.0f;

    assert(original[0] == 10.0f);
    assert(copy[0] == 20.0f);

    // Test 3: Move ownership
    roboinfer::Tensor moved(std::move(original));

    assert(moved[0] == 10.0f);
    assert(moved.size() == 3);

    std::cout << "All memory pool tests passed!\n";

    return 0;
}
