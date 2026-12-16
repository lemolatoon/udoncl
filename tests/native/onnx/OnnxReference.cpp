#include "OnnxReference.h"
#include <onnxruntime_cxx_api.h>
#include <stdexcept>

namespace udoncl::testing {
namespace {

template <typename T>
std::vector<T> copyTensor(const Ort::Value &tensor, size_t elements) {
  if (elements == 0)
    return {};
  const T *data = tensor.GetTensorData<T>();
  return std::vector<T>(data, data + elements);
}

OnnxOutputData outputData(const Ort::Value &value,
                          const Ort::TensorTypeAndShapeInfo &info) {
  const size_t elements = info.GetElementCount();
  switch (info.GetElementType()) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return copyTensor<float>(value, elements);
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return copyTensor<int32_t>(value, elements);
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return copyTensor<int64_t>(value, elements);
  default:
    throw std::runtime_error("Unsupported ONNX reference output element type " +
                             std::to_string(info.GetElementType()));
  }
}

} // namespace

std::vector<OnnxOutput> runOnnxReference(const std::filesystem::path &model,
                                         std::span<const OnnxInput> inputs) {
  Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "udoncl-native-test");
  Ort::SessionOptions options;
  // Compare to the ONNX operators, without ORT's operator rewrites.
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
  options.SetIntraOpNumThreads(1);
  Ort::Session session(environment, model.c_str(), options);
  Ort::MemoryInfo memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::AllocatorWithDefaultOptions allocator;

  std::vector<const char *> inputNames;
  std::vector<Ort::Value> inputValues;
  for (const OnnxInput &input : inputs) {
    inputNames.push_back(input.name.c_str());
    inputValues.push_back(std::visit(
        [&](auto data) {
          using Element = typename decltype(data)::element_type;
          if (data.empty())
            return Ort::Value::CreateTensor<Element>(
                allocator, input.shape.data(), input.shape.size());
          return Ort::Value::CreateTensor<Element>(
              memory, data.data(), data.size(), input.shape.data(),
              input.shape.size());
        },
        input.data));
  }

  std::vector<std::string> names = session.GetOutputNames();
  std::vector<const char *> outputNames;
  for (const std::string &name : names)
    outputNames.push_back(name.c_str());
  auto outputs = session.Run(Ort::RunOptions{nullptr}, inputNames.data(),
                             inputValues.data(), inputValues.size(),
                             outputNames.data(), outputNames.size());

  std::vector<OnnxOutput> results;
  for (size_t index = 0; index < outputs.size(); ++index) {
    const Ort::Value &value = outputs[index];
    auto info = value.GetTensorTypeAndShapeInfo();
    results.push_back(
        {std::move(names[index]), info.GetShape(), outputData(value, info)});
  }
  return results;
}

} // namespace udoncl::testing
