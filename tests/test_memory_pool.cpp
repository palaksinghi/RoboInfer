#include "roboinfer/tensor.hpp"
#include "roboinfer/memory_pool.hpp"

#include <cassert>
#include <iostream>

int main() {
    // Test 1: Allocation and reuse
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
