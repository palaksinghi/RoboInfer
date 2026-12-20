#include "roboinfer/tensor.hpp"

#include <iostream>
#include <stdexcept>
#include <limits>
#include <string>

using namespace roboinfer;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void expect_exception(Function function, const std::string& message) {
    bool thrown = false;

    try {
        function();
    }
    catch (const Exception&) {
        thrown = true;
    }

    check(thrown, message);
}

int main() {
    try {
        // Normal construction
        Tensor A({2, 3});

        check(A.size() == 6, "Incorrect tensor size");
        check(A.shape().size() == 2, "Incorrect tensor dimensions");

        for (std::size_t i = 0; i < A.size(); ++i) {
            check(A[i] == 0.0f, "Tensor should initialize to zero");
            A[i] = static_cast<float>(i + 1);
        }

        // Deep copy construction
        Tensor B(A);
        check(B.size() == A.size(), "Copy size mismatch");

        B[0] = 99.0f;
        check(A[0] == 1.0f, "Copy must not share memory");

        // Copy assignment
        Tensor C({1});
        C = A;

        check(C.size() == A.size(), "Copy assignment size mismatch");
        check(C[2] == A[2], "Copy assignment data mismatch");

        // Move construction
        Tensor D(std::move(B));
        check(D.size() == 6, "Move construction size mismatch");
        check(D[0] == 99.0f, "Move construction data mismatch");

        // Move assignment
        Tensor E({2, 2});
        E = std::move(D);

        check(E.size() == 6, "Move assignment size mismatch");
        check(E[0] == 99.0f, "Move assignment data mismatch");

        // Swap
        Tensor F({2});
        F[0] = 42.0f;
        F[1] = 43.0f;

        E.swap(F);

        check(E.size() == 2, "Swap size mismatch");
        check(E[0] == 42.0f, "Swap data mismatch");
        check(F.size() == 6, "Swap other size mismatch");

        // Invalid shapes
        expect_exception<std::invalid_argument>(
            [] { Tensor invalid({}); },
            "Empty shape should throw"
        );

        expect_exception<std::invalid_argument>(
            [] { Tensor invalid({2, 0, 3}); },
            "Zero dimension should throw"
        );

        // Size overflow
        expect_exception<std::overflow_error>(
            [] {
                Tensor invalid({
                    std::numeric_limits<std::size_t>::max(),
                    2
                });
            },
            "Overflowing shape should throw"
        );

        // Bounds checking
        expect_exception<std::out_of_range>(
            [&] { (void)A[6]; },
            "Out-of-range access should throw"
        );

        expect_exception<std::out_of_range>(
            [&] { (void)A[0 - 1]; },
            "Invalid index should throw"
        );

        std::cout << "All Tensor edge-case tests passed!\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Tensor test failed: " << e.what() << '\n';
        return 1;
    }

    return 0;
}