#ifndef UDONCL_TEST_ONNX_REFERENCE_H
#define UDONCL_TEST_ONNX_REFERENCE_H

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace udoncl::testing {

using OnnxInputData =
    std::variant<std::span<float>, std::span<int32_t>, std::span<int64_t>>;
using OnnxOutputData = std::variant<std::vector<float>, std::vector<int32_t>,
                                    std::vector<int64_t>>;

struct OnnxInput {
  std::string name;
  std::span<const int64_t> shape;
  OnnxInputData data;
};

struct OnnxOutput {
  std::string name;
  std::vector<int64_t> shape;
  OnnxOutputData data;
};

std::vector<OnnxOutput> runOnnxReference(const std::filesystem::path &model,
                                         std::span<const OnnxInput> inputs);

} // namespace udoncl::testing

#endif
