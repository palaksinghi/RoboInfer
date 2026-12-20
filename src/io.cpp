#include "roboinfer/io.hpp"

#include <fstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <cmath>
#include <limits>

namespace roboinfer {

static std::size_t parse_dimension(const std::string& token) {
    if (token.empty() || token[0] == '-') {
        throw std::runtime_error("Invalid tensor dimension");
    }

    try {
        std::size_t pos = 0;
        unsigned long long value = std::stoull(token, &pos);

        if (pos != token.size() ||
            value == 0 ||
            value > std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("Invalid tensor dimension");
        }

        return static_cast<std::size_t>(value);
    } catch (const std::invalid_argument&) {
        throw std::runtime_error("Invalid tensor dimension");
    } catch (const std::out_of_range&) {
        throw std::runtime_error("Tensor dimension out of range");
    }
}

Tensor load_tensor(const std::string& filepath) {

    std::ifstream file(filepath);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open tensor file");
    }

    std::string token;

    if (!(file >> token)) {
        throw std::runtime_error("Missing tensor dimensions");
    }

    std::size_t num_dimensions;

    try {
        std::size_t pos = 0;
        unsigned long long value = std::stoull(token, &pos);

        if (token[0] == '-' ||
            pos != token.size() ||
            value == 0 ||
            value > 32) {
            throw std::runtime_error("Invalid number of dimensions");
        }

        num_dimensions = static_cast<std::size_t>(value);

    } catch (const std::invalid_argument&) {
        throw std::runtime_error("Invalid number of dimensions");
    } catch (const std::out_of_range&) {
        throw std::runtime_error("Number of dimensions out of range");
    }

    std::vector<std::size_t> shape(num_dimensions);

    for (std::size_t i = 0; i < num_dimensions; ++i) {
        if (!(file >> token)) {
            throw std::runtime_error("Incomplete tensor shape");
        }

        shape[i] = parse_dimension(token);
    }

    Tensor tensor(shape);

    for (std::size_t i = 0; i < tensor.size(); ++i) {
        if (!(file >> tensor[i])) {
            throw std::runtime_error("Not enough tensor values");
        }

        if (!std::isfinite(tensor[i])) {
            throw std::runtime_error("Tensor contains non-finite values");
        }
    }

    if (file >> token) {
        throw std::runtime_error("Unexpected extra data in tensor file");
    }

    return tensor;
}

}