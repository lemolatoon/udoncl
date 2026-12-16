#ifndef UDONCL_TESTS_NATIVE_TENSOR_H
#define UDONCL_TESTS_NATIVE_TENSOR_H

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace udoncl::testing {

template <typename T> class Tensor {
  static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool>,
                "Tensor needs a contiguous arithmetic element type");

public:
  Tensor(std::vector<std::size_t> dimensions, std::vector<T> values)
      : dimensions(std::move(dimensions)), elements(std::move(values)) {
    if (elements.size() != elementCount(this->dimensions))
      throw std::invalid_argument("Tensor data does not match its shape");
  }

  const std::vector<std::size_t> &shape() const { return dimensions; }
  const std::vector<T> &values() const { return elements; }

  void Write(const std::filesystem::path &path) const {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!elements.empty())
      output.write(reinterpret_cast<const char *>(elements.data()),
                   byteCount(elements.size()));
    output.close();
    if (!output)
      throw std::runtime_error("Cannot write tensor file: " + path.string());
  }

  static Tensor Read(const std::filesystem::path &path,
                     std::vector<std::size_t> dimensions) {
    const std::size_t count = elementCount(dimensions);
    const std::streamsize bytes = byteCount(count);
    if (std::filesystem::file_size(path) != static_cast<std::uintmax_t>(bytes))
      throw std::runtime_error("Tensor file size does not match shape: " +
                               path.string());

    std::vector<T> data(count);
    std::ifstream input(path, std::ios::binary);
    if (bytes)
      input.read(reinterpret_cast<char *>(data.data()), bytes);
    if (!input || input.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("Cannot read tensor file: " + path.string());
    return {std::move(dimensions), std::move(data)};
  }

private:
  static std::size_t elementCount(const std::vector<std::size_t> &shape) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
      return 0;

    std::size_t count = 1;
    for (std::size_t dimension : shape) {
      if (dimension > std::numeric_limits<std::size_t>::max() / count)
        throw std::length_error("Tensor element count overflows size_t");
      count *= dimension;
    }
    return count;
  }

  static std::streamsize byteCount(std::size_t count) {
    if (count > std::numeric_limits<std::streamsize>::max() / sizeof(T))
      throw std::length_error("Tensor byte count overflows streamsize");
    return static_cast<std::streamsize>(count * sizeof(T));
  }

  std::vector<std::size_t> dimensions;
  std::vector<T> elements;
};

inline std::string formatShape(const std::vector<std::size_t> &shape) {
  std::ostringstream text;
  text << '[';
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index != 0)
      text << ", ";
    text << shape[index];
  }
  text << ']';
  return text.str();
}

template <typename T>
::testing::AssertionResult ExpectExact(const Tensor<T> &actual,
                                       const Tensor<T> &expected) {
  if (actual.shape() != expected.shape())
    return ::testing::AssertionFailure()
           << "Shape " << formatShape(actual.shape()) << " differs from "
           << formatShape(expected.shape());
  for (std::size_t index = 0; index < actual.values().size(); ++index) {
    if (actual.values()[index] != expected.values()[index])
      return ::testing::AssertionFailure()
             << "Shape " << formatShape(actual.shape()) << ", index " << index
             << ": expected " << +expected.values()[index] << ", actual "
             << +actual.values()[index];
  }
  return ::testing::AssertionSuccess();
}

template <typename T>
::testing::AssertionResult ExpectBitwiseEqual(const Tensor<T> &actual,
                                              const Tensor<T> &expected) {
  if (actual.shape() != expected.shape())
    return ::testing::AssertionFailure()
           << "Shape " << formatShape(actual.shape()) << " differs from "
           << formatShape(expected.shape());
  for (std::size_t index = 0; index < actual.values().size(); ++index) {
    if (std::memcmp(&actual.values()[index], &expected.values()[index],
                    sizeof(T)) != 0)
      return ::testing::AssertionFailure()
             << "Shape " << formatShape(actual.shape()) << ", index " << index
             << ": bytes differ, expected value " << +expected.values()[index]
             << ", actual value " << +actual.values()[index];
  }
  return ::testing::AssertionSuccess();
}

template <typename T>
::testing::AssertionResult
ExpectNear(const Tensor<T> &actual, const Tensor<T> &expected,
           long double absoluteTolerance, long double relativeTolerance) {
  static_assert(std::is_floating_point_v<T>);
  if (!std::isfinite(absoluteTolerance) || absoluteTolerance < 0 ||
      !std::isfinite(relativeTolerance) || relativeTolerance < 0)
    return ::testing::AssertionFailure()
           << "Tolerances must be finite and nonnegative";
  if (actual.shape() != expected.shape())
    return ::testing::AssertionFailure()
           << "Shape " << formatShape(actual.shape()) << " differs from "
           << formatShape(expected.shape());

  const std::size_t size = actual.values().size();
  std::size_t firstMismatch = size;
  long double maximumError = 0;
  for (std::size_t index = 0; index < size; ++index) {
    const long double want = expected.values()[index];
    const long double got = actual.values()[index];
    if (want == got)
      continue;
    const bool finite = std::isfinite(want) && std::isfinite(got);
    const long double error =
        finite ? std::abs(want - got)
               : std::numeric_limits<long double>::infinity();
    maximumError = std::max(maximumError, error);
    if ((!finite ||
         error > absoluteTolerance + relativeTolerance * std::abs(want)) &&
        firstMismatch == size)
      firstMismatch = index;
  }
  if (firstMismatch == size)
    return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure()
         << "Shape " << formatShape(actual.shape()) << ", index "
         << firstMismatch << ": expected " << expected.values()[firstMismatch]
         << ", actual " << actual.values()[firstMismatch] << ", maximum error "
         << maximumError << " (atol=" << absoluteTolerance
         << ", rtol=" << relativeTolerance << ')';
}

} // namespace udoncl::testing

#endif
