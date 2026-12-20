#include "roboinfer/io.hpp"
#include <fstream>
#include <stdexcept>
#include <vector>

namespace roboinfer {

Tensor load_tensor(const std::string& filepath) {

    std::ifstream file(filepath);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open tensor file");
    }

    // Read number of dimensions
    std::size_t num_dimensions;
    file >> num_dimensions;

    if (!file || num_dimensions == 0) {
        throw std::runtime_error("Invalid tensor file");
    }

    // Read tensor shape
    std::vector<std::size_t> shape(num_dimensions);

    for (std::size_t i = 0; i < num_dimensions; i++) {
        file >> shape[i];

        if (!file) {
            throw std::runtime_error("Invalid tensor shape");
        }
    }

    Tensor tensor(shape);

    // Read tensor values
    for (std::size_t i = 0; i < tensor.size(); i++) {
        file >> tensor[i];

        if (!file) {
            throw std::runtime_error("Not enough tensor values");
        }
    }

    return tensor;
}

}
