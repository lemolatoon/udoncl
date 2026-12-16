#include "ModelDeviceTest.h"
#include "OnnxReference.h"
#include "Tensor.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>

namespace udoncl::testing {
namespace {

template <typename Size>
void WriteBinding(std::ostream &header, const char *slot,
                  const std::string &name, std::span<const Size> shape,
                  size_t words) {
  header << "static const char " << slot << "_name[] = " << std::quoted(name)
         << ";\nstatic const int " << slot << "_rank = " << shape.size()
         << ";\nstatic const int64_t " << slot << "_dims[] = {";
  for (const auto dimension : shape)
    header << dimension << ", ";
  if (shape.empty())
    header << "0";
  header << "};\nstatic uint32_t " << slot << "_words[" << words << "];\n";
}

class OnnxTest : public ModelDeviceTest {
protected:
  void CheckModel(const std::string &name, std::span<const OnnxInput> inputs,
                  const std::vector<size_t> &outputShape, float atol,
                  float rtol,
                  const std::vector<std::filesystem::path> &deviceSources = {},
                  unsigned runtimeTimeout = 180) {
    const auto source = sourceDirectory();
    const auto directory = outputDirectory();
    const auto fixtures = source / "tests/native/onnx";
    ASSERT_FALSE(inputs.empty());
    ASSERT_LE(inputs.size(), 2u);
    std::ofstream header(directory / "fixture-model.h");
    if (inputs.size() == 2)
      header << "#define SECOND_INPUT\n";
    std::vector<std::filesystem::path> inputFiles;
    for (size_t index = 0; index < inputs.size(); ++index) {
      const auto &input = inputs[index];
      const std::vector<size_t> shape(input.shape.begin(), input.shape.end());
      const auto file = directory / ("input-" + std::to_string(index) + ".bin");
      const size_t bytes = std::visit(
          [&](auto data) {
            using Element = typename decltype(data)::element_type;
            Tensor<Element>(shape,
                            std::vector<Element>(data.begin(), data.end()))
                .Write(file);
            return data.size_bytes();
          },
          input.data);
      ASSERT_GT(bytes, 0u);
      ASSERT_EQ(bytes % sizeof(uint32_t), 0u);
      WriteBinding(header, index == 0 ? "input" : "second", input.name,
                   input.shape, bytes / sizeof(uint32_t));
      inputFiles.push_back(file);
    }
    const size_t outputWords = std::accumulate(
        outputShape.begin(), outputShape.end(), size_t{1}, std::multiplies{});
    WriteBinding(header, "output", "return_val",
                 std::span<const size_t>(outputShape), outputWords);
    header.close();
    ASSERT_TRUE(header);

    const auto model = directory / "model.onnx";
    auto result =
        Run(python(), {(fixtures / (name + ".py")).string(), model.string()});
    ASSERT_EQ(result.exitCode, 0) << result;

    const auto hostMlir = directory / "model-host.mlirbc";
    const auto metadata = directory / "model-host.json";
    const auto staticData = directory / "static-tensors";
    result =
        Run(python(),
            {(source / "scripts/compile_onnx_mlir.py").string(), model.string(),
             "-o", hostMlir.string(), "--frontend", onnxFrontend().string(),
             "--lower-to-host", "--static-data-directory", staticData.string(),
             "--host-metadata", metadata.string(),
             "--device-texel-format=rgba32_float"});
    ASSERT_EQ(result.exitCode, 0) << result;

    const auto file = llvm::MemoryBuffer::getFile(metadata.string());
    ASSERT_TRUE(file) << file.getError().message();
    auto document = llvm::json::parse((*file)->getBuffer());
    if (!document) {
      FAIL() << llvm::toString(document.takeError());
    }
    const auto *object = document->getAsObject();
    ASSERT_NE(object, nullptr) << metadata;
    const auto capacity = object->getInteger("mutable_handle_capacity");
    ASSERT_TRUE(capacity && *capacity >= 0) << metadata;

    const auto onnxRuntime = source / "libraries/udononnxruntime";
    const auto application = directory / "app.bc";
    const auto onnxObject = directory / "onnx-runtime.bc";
    const auto host = directory / "host.bc";
    ASSERT_NO_FATAL_FAILURE(CompileHost(
        fixtures / "host.c", application,
        {"-I", (onnxRuntime / "include").string(), "-I", directory.string()}));
    ASSERT_NO_FATAL_FAILURE(
        CompileHost(onnxRuntime / "src/udononnxruntime.c", onnxObject,
                    {"-I", (onnxRuntime / "include").string()}));
    result = Run(llvmLink(), {application.string(), onnxObject.string(), "-o",
                              host.string()});
    ASSERT_EQ(result.exitCode, 0) << result;

    std::vector<std::string> artifactOptions = {
        "--host-mlir", hostMlir.string(), "--static-tensor-directory",
        staticData.string(), "--device-texel-format=rgba32_float"};
    if (!deviceSources.empty()) {
      const auto library = directory / "device-library.bc";
      std::vector<std::string> linkOptions;
      for (const auto &kernel : deviceSources) {
        const auto object = directory / (kernel.stem().string() + ".bc");
        result =
            Run(clang(),
                {"-target", "spir-unknown-unknown", "-x", "cl", "-cl-std=CL1.2",
                 "-cl-kernel-arg-info", "-O0", "-Xclang", "-disable-O0-optnone",
                 "-fomit-frame-pointer", "-ffp-contract=off", "-emit-llvm",
                 "-c", kernel.string(), "-o", object.string()});
        ASSERT_EQ(result.exitCode, 0) << result;
        linkOptions.push_back(object.string());
      }
      linkOptions.insert(linkOptions.end(), {"-o", library.string()});
      result = Run(llvmLink(), linkOptions);
      ASSERT_EQ(result.exitCode, 0) << result;
      artifactOptions.insert(artifactOptions.end(),
                             {"--device-llvm", library.string()});
    }
    ASSERT_NO_FATAL_FAILURE(RunNativeModes(
        host, {"--base-mutable-handle-capacity", std::to_string(*capacity)},
        artifactOptions,
        {"-DUDONCL_AOT_ENABLE_ONNX=1", "-I", (onnxRuntime / "src").string()}, 1,
        outputWords, inputFiles, runtimeTimeout));
    CompareReference(inputs, outputShape, atol, rtol);
  }

private:
  void CompareReference(std::span<const OnnxInput> inputs,
                        const std::vector<size_t> &outputShape, float atol,
                        float rtol) {
    const auto root = outputDirectory();
    const auto results = runOnnxReference(root / "model.onnx", inputs);
    ASSERT_EQ(results.size(), 1u);
    ASSERT_EQ(results[0].name, "return_val");
    const std::vector<int64_t> expectedShape(outputShape.begin(),
                                             outputShape.end());
    ASSERT_EQ(results[0].shape, expectedShape);
    const auto *reference = std::get_if<std::vector<float>>(&results[0].data);
    ASSERT_NE(reference, nullptr);
    const Tensor<float> expected(outputShape, *reference);
    const auto sync =
        Tensor<float>::Read(root / "sync-output.f32", outputShape);
    const auto async =
        Tensor<float>::Read(root / "async-output.f32", outputShape);
    EXPECT_TRUE(ExpectNear(sync, expected, atol, rtol)) << "Before async";
    EXPECT_TRUE(ExpectNear(async, expected, atol, rtol)) << "After async";
    EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
  }
};

TEST_F(OnnxTest, ErfSmallAndBoundary) {
  constexpr float boundary = 0.927734375f;
  const std::array<float, 20> values = {0.0f,
                                        -0.0f,
                                        1e-30f,
                                        -1e-30f,
                                        1e-7f,
                                        -3e-5f,
                                        0.01f,
                                        -0.25f,
                                        0.5f,
                                        boundary,
                                        std::nextafter(boundary, 0.0f),
                                        std::nextafter(boundary, 2.0f),
                                        -boundary,
                                        1.0f,
                                        2.0f,
                                        -3.0f,
                                        3.9f,
                                        4.0f,
                                        10.0f,
                                        -1e30f};
  std::vector<float> data;
  for (int repetition = 0; repetition < 8; ++repetition)
    data.insert(data.end(), values.begin(), values.end());
  constexpr int64_t shape[] = {160};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("erf", inputs, {160}, 1e-7f, 4e-7f);
}

TEST_F(OnnxTest, ErfBothRegions) {
  std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);
  std::vector<float> data(4 * 4096);
  for (float &value : data)
    value = distribution(random());
  constexpr int64_t shape[] = {4, 4096};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("erf_both_regions", inputs, {4, 4096}, 1e-7f, 4e-7f);
}

TEST_F(OnnxTest, ErfSpecialValues) {
  constexpr float infinity = std::numeric_limits<float>::infinity();
  std::vector<float> data = {infinity, -infinity, 7.0f, -7.0f};
  constexpr int64_t shape[] = {4};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("erf_special_values", inputs, {4}, 0.0f, 0.0f);
}

TEST_F(OnnxTest, Gelu) {
  std::normal_distribution<float> distribution(0.0f, 3.0f);
  std::vector<float> data(2 * 77 * 320);
  for (float &value : data)
    value = distribution(random());
  constexpr int64_t shape[] = {2, 77, 320};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("gelu", inputs, {2, 77, 320}, 1e-6f, 1e-6f);
}

TEST_F(OnnxTest, MatMulRelu) {
  // These matrices exercise both nonzero results and a negative dot discarded
  // by Relu. Each uses a distinct input binding.
  std::vector<float> x = {1.5f, -2.f, 0.25f, 1.f, 0.5f, -4.f};
  std::vector<float> weights = {2.f, -3.f, -1.f, 2.f, -0.5f, 0.25f};
  const auto libraries = sourceDirectory() / "libraries";
  constexpr int64_t inputShape[] = {2, 3}, weightShape[] = {3, 2};
  const OnnxInput inputs[] = {
      {"x", inputShape, std::span<float>(x)},
      {"weights", weightShape, std::span<float>(weights)}};
  CheckModel("matmul_relu", inputs, {2, 2}, 1e-6f, 1e-6f,
             {libraries / "udonblas/device/arena_sgemm.cl",
              libraries / "udondnn/device/large_pointwise.cl"},
             600);
}

TEST_F(OnnxTest, DivideScalar) {
  std::normal_distribution<float> distribution;
  std::vector<float> data(2 * 1024 * 640);
  for (float &value : data)
    value = distribution(random());
  constexpr int64_t shape[] = {2, 1024, 640};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("divide_scalar", inputs, {2, 1024, 640}, 0.0f, 1e-6f);
}

TEST_F(OnnxTest, DivideBroadcastInputs) {
  std::normal_distribution<float> distribution;
  std::vector<float> data(2 * 3 * 4);
  for (float &value : data)
    value = distribution(random());
  std::vector<float> divisors = {1.25f, -1.75f, 0.625f};
  constexpr int64_t inputShape[] = {2, 3, 4}, divisorShape[] = {3, 1};
  const OnnxInput inputs[] = {{"x", inputShape, std::span<float>(data)},
                              {"d", divisorShape, std::span<float>(divisors)}};
  CheckModel("divide_broadcast", inputs, {2, 3, 4}, 0.0f, 1e-6f);
}

TEST_F(OnnxTest, DivideFusedProduct) {
  std::normal_distribution<float> distribution;
  std::vector<float> data(4 * 300);
  for (float &value : data)
    value = distribution(random());
  constexpr int64_t shape[] = {4, 300};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("divide_product", inputs, {4, 300}, 0.0f, 1e-6f);
}

} // namespace
} // namespace udoncl::testing
