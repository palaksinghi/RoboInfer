#ifndef ROBOINFER_IO_HPP
#define ROBOINFER_IO_HPP

#include "roboinfer/tensor.hpp"
#include <string>

namespace roboinfer {

Tensor load_tensor(const std::string& filepath);

}

#endif
