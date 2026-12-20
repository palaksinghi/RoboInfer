#include "roboinfer/io.hpp"

#include <iostream>
#include <fstream>
#include <cassert>
#include <stdexcept>
#include <string>

using namespace roboinfer;

const std::string TEST_FILE = "/tmp/roboinfer_io_test.txt";

void write_file(const std::string& content) {
    std::ofstream file(TEST_FILE);
    file << content;
}

void expect_failure(const std::string& content) {
    write_file(content);

    bool threw = false;

    try {
        Tensor tensor = load_tensor(TEST_FILE);
    } catch (const std::exception&) {
        threw = true;
    }

    assert(threw);
}

void test_valid_file() {
    Tensor tensor = load_tensor("models/sample_weights.txt");

    assert(tensor.shape().size() == 2);
    assert(tensor.shape()[0] == 2);
    assert(tensor.shape()[1] == 3);

    assert(tensor[0] == 1.0f);
    assert(tensor[5] == 6.0f);
}

void test_missing_file() {
    bool threw = false;

    try {
        Tensor tensor = load_tensor("/tmp/nonexistent_roboinfer_file.txt");
    } catch (const std::runtime_error&) {
        threw = true;
    }

    assert(threw);
}

void test_empty_file() {
    expect_failure("");
}

void test_invalid_dimensions() {
    expect_failure("0\n");
    expect_failure("-2\n");
    expect_failure("abc\n");
    expect_failure("2\n3\n");
}

void test_invalid_shape() {
    expect_failure("2\n2\n");
    expect_failure("2\n2\n0\n");
    expect_failure("2\n2\n-3\n");
    expect_failure("2\n2\nabc\n");
}

void test_incomplete_values() {
    expect_failure("2\n2 3\n1 2 3 4 5\n");
}

void test_invalid_values() {
    expect_failure("2\n2 2\n1 2 abc 4\n");
    expect_failure("2\n2 2\n1 2 nan 4\n");
    expect_failure("2\n2 2\n1 2 inf 4\n");
}

void test_extra_values() {
    expect_failure("2\n2 2\n1 2 3 4 5\n");
}

void test_overflow_dimension() {
    expect_failure("2\n18446744073709551615 2\n");
}

int main() {

    test_valid_file();
    test_missing_file();
    test_empty_file();
    test_invalid_dimensions();
    test_invalid_shape();
    test_incomplete_values();
    test_invalid_values();
    test_extra_values();
    test_overflow_dimension();

    std::remove(TEST_FILE.c_str());

    std::cout << "All I/O robustness tests passed!\n";

    return 0;
}