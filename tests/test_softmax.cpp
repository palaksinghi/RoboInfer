#include "roboinfer/ops.hpp"

#include <iostream>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace roboinfer;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_softmax(
    const std::vector<float>& values,
    const std::string& name
) {
    Tensor input({values.size()});

    for (std::size_t i = 0; i < values.size(); ++i) {
        input[i] = values[i];
    }

    Tensor output = softmax(input);

    float sum = 0.0f;

    for (std::size_t i = 0; i < output.size(); ++i) {
        check(std::isfinite(output[i]),
              name + ": output is not finite");

        check(output[i] >= 0.0f && output[i] <= 1.0f,
              name + ": probability out of range");

        sum += output[i];
    }

    check(std::abs(sum - 1.0f) < 1e-5f,
          name + ": probabilities do not sum to 1");

    std::cout << "Passed: " << name << '\n';
}

int main() {
    try {
        test_softmax({2.0f, 1.0f, 0.1f}, "Normal inputs");

        test_softmax(
            {1000.0f, 1001.0f, 1002.0f},
            "Large positive inputs"
        );

        test_softmax(
            {-1000.0f, -1001.0f, -1002.0f},
            "Large negative inputs"
        );

        test_softmax(
            {0.0f, 0.0f, 0.0f},
            "Equal inputs"
        );

        test_softmax(
            {10000.0f, -10000.0f, 0.0f},
            "Extreme input range"
        );

        std::cout << "\nAll Softmax tests passed!\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Softmax test failed: "
                  << e.what() << '\n';
        return 1;
    }

    return 0;
}