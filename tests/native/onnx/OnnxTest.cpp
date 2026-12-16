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

struct OutputBinding {
  std::string name;
  std::vector<size_t> shape;
  float atol;
  float rtol;

  size_t words() const {
    return std::accumulate(shape.begin(), shape.end(), size_t{1},
                           std::multiplies{});
  }
};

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
                  unsigned runtimeTimeout = 180,
                  const std::string &variant = {}) {
    const OutputBinding outputs[] = {{"return_val", outputShape, atol, rtol}};
    CheckPorts(name, inputs, outputs, deviceSources, runtimeTimeout, variant);
  }

  void CheckPorts(const std::string &name, std::span<const OnnxInput> inputs,
                  std::span<const OutputBinding> outputs,
                  const std::vector<std::filesystem::path> &deviceSources = {},
                  unsigned runtimeTimeout = 180,
                  const std::string &variant = {},
                  bool omitIntermediateIR = false) {
    const auto source = sourceDirectory();
    const auto directory = outputDirectory();
    const auto fixtures = source / "tests/native/onnx";
    ASSERT_FALSE(inputs.empty());
    ASSERT_LE(inputs.size(), 2u);
    ASSERT_FALSE(outputs.empty());
    ASSERT_LE(outputs.size(), 2u);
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
    if (outputs.size() == 2)
      header << "#define SECOND_OUTPUT\n";
    size_t outputWords = 0;
    for (size_t index = 0; index < outputs.size(); ++index) {
      const auto &output = outputs[index];
      WriteBinding(header, index == 0 ? "output" : "second_output", output.name,
                   std::span<const size_t>(output.shape), output.words());
      outputWords += output.words();
    }
    header.close();
    ASSERT_TRUE(header);

    const auto model = directory / "model.onnx";
    std::vector<std::string> generate = {(fixtures / (name + ".py")).string(),
                                         model.string()};
    if (!variant.empty())
      generate.push_back(variant);
    auto result = Run(python(), generate);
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
    if (omitIntermediateIR)
      artifactOptions.emplace_back("--omit-intermediate-ir");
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
    CompareReference(inputs, outputs, outputWords);
  }

  void CheckReduceMean(
      const std::string &name, const std::vector<int64_t> &inputShape,
      const std::vector<size_t> &outputShape, float mean,
      const std::vector<std::filesystem::path> &deviceSources = {}) {
    const size_t words = std::accumulate(inputShape.begin(), inputShape.end(),
                                         size_t{1}, std::multiplies{});
    std::normal_distribution<float> distribution(mean);
    std::vector<float> data(words);
    for (float &value : data)
      value = distribution(random());
    const OnnxInput inputs[] = {{"x", inputShape, std::span<float>(data)}};
    CheckModel("reduce_mean", inputs, outputShape, 1e-6f, 1e-5f, deviceSources,
               180, name);
  }

  void CheckResize(const std::string &variant,
                   const std::vector<int64_t> &inputShape,
                   const std::vector<size_t> &outputShape,
                   unsigned runtimeTimeout = 180,
                   bool omitIntermediateIR = false) {
    const size_t words = std::accumulate(inputShape.begin(), inputShape.end(),
                                         size_t{1}, std::multiplies{});
    std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);
    std::vector<float> data(words);
    for (float &value : data)
      value = distribution(random());
    const OnnxInput inputs[] = {{"x", inputShape, std::span<float>(data)}};
    const OutputBinding outputs[] = {{"y", outputShape, 0.0f, 0.0f}};
    CheckPorts("resize", inputs, outputs, {}, runtimeTimeout, variant,
               omitIntermediateIR);
  }

  void CheckNormalization(const std::string &variant,
                          const std::vector<int64_t> &shape,
                          const std::vector<size_t> &parameterShape, float atol,
                          unsigned runtimeTimeout = 180) {
    const std::vector<size_t> outputShape(shape.begin(), shape.end());
    const size_t words = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                         std::multiplies{});
    const size_t parameters =
        std::accumulate(parameterShape.begin(), parameterShape.end(), size_t{1},
                        std::multiplies{});
    std::normal_distribution<float> activations(0.5f, 2.0f);
    std::normal_distribution<float> coefficients;
    std::vector<float> data(words), scale(parameters), bias(parameters);
    for (float &value : data)
      value = activations(random());
    for (float &value : scale)
      value = coefficients(random());
    for (float &value : bias)
      value = coefficients(random());
    Tensor<float>(parameterShape, std::move(scale))
        .Write(outputDirectory() / "scale.f32");
    Tensor<float>(parameterShape, std::move(bias))
        .Write(outputDirectory() / "bias.f32");
    const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
    const OutputBinding outputs[] = {{"y", outputShape, atol, 1e-4f}};
    CheckPorts("normalization", inputs, outputs, {}, runtimeTimeout, variant);
  }

  std::filesystem::path OpTensorDeviceSource() {
    return sourceDirectory() / "libraries/udondnn/device/large_pointwise.cl";
  }

  void CheckConvolution(const std::string &variant,
                        std::array<int64_t, 4> shape,
                        const std::vector<size_t> &outputShape,
                        float tolerance = 1e-5f) {
    const auto words = std::accumulate(shape.begin(), shape.end(), size_t{1},
                                       std::multiplies{});
    std::vector<float> values(words);
    std::normal_distribution<float> distribution;
    for (float &value : values)
      value = distribution(random());
    const std::array inputs{OnnxInput{"x", shape, std::span<float>(values)}};
    std::vector<std::filesystem::path> deviceSources;
    if (variant == "strided" || variant == "padded" || variant == "bias")
      deviceSources.push_back(sourceDirectory() /
                              "libraries/udondnn/device/large_convolution.cl");
    if (variant == "bias")
      deviceSources.push_back(OpTensorDeviceSource());
    CheckModel("convolution", inputs, outputShape, tolerance, tolerance,
               deviceSources, 240, variant);
  }

  void RejectConvolution(const std::string &variant, const char *diagnostic) {
    const auto source = sourceDirectory();
    const auto output = outputDirectory();
    const auto model = output / "model.onnx";
    auto result =
        Run(python(), {(source / "tests/native/onnx/convolution.py").string(),
                       model.string(), variant});
    ASSERT_EQ(result.exitCode, 0) << result;
    result = Run(python(),
                 {(source / "scripts/compile_onnx_mlir.py").string(),
                  model.string(), "-o", (output / "model.mlirbc").string(),
                  "--frontend", onnxFrontend().string(), "--lower-to-host",
                  "--static-data-directory", (output / "static").string()});
    EXPECT_NE(result.exitCode, 0) << result;
    EXPECT_NE(result.error.find(diagnostic), std::string::npos) << result;
  }

  template <typename Index>
  void CheckGather(const std::string &variant, size_t rows, size_t width,
                   std::span<const int64_t> indexShape, std::span<Index> ids,
                   const std::vector<size_t> &outputShape) {
    std::normal_distribution<float> distribution;
    std::vector<float> table(rows * width);
    for (float &value : table)
      value = distribution(random());
    Tensor<float>({rows, width}, std::move(table))
        .Write(outputDirectory() / "table.f32");
    const OnnxInput inputs[] = {{"ids", indexShape, ids}};
    CheckModel("gather", inputs, outputShape, 0.0f, 0.0f, {}, 180, variant);
  }

  void CheckConstantPower(float exponent, bool positiveValues, float atol,
                          float rtol) {
    std::uniform_real_distribution<float> magnitude(0.05f, 4.0f);
    std::vector<float> data(3 * 1000);
    auto &generator = random();
    for (float &value : data) {
      value = magnitude(generator);
      if (!positiveValues && generator() % 2)
        value = -value;
    }
    Tensor<float>({}, {exponent}).Write(outputDirectory() / "initializer.f32");
    constexpr int64_t shape[] = {3, 1000};
    const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
    CheckModel("elementwise", inputs, {3, 1000}, atol, rtol, {}, 180,
               "pow_constant");
  }

private:
  void CompareReference(std::span<const OnnxInput> inputs,
                        std::span<const OutputBinding> outputs,
                        size_t outputWords) {
    const auto root = outputDirectory();
    const auto results = runOnnxReference(root / "model.onnx", inputs);
    ASSERT_EQ(results.size(), outputs.size());
    const auto sync =
        Tensor<float>::Read(root / "sync-output.f32", {outputWords});
    const auto async =
        Tensor<float>::Read(root / "async-output.f32", {outputWords});
    EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
    auto firstSync = sync.values().begin();
    auto firstAsync = async.values().begin();
    for (size_t index = 0; index < outputs.size(); ++index) {
      const auto &port = outputs[index];
      SCOPED_TRACE(port.name);
      ASSERT_EQ(results[index].name, port.name);
      const std::vector<int64_t> expectedShape(port.shape.begin(),
                                               port.shape.end());
      ASSERT_EQ(results[index].shape, expectedShape);
      const auto *reference =
          std::get_if<std::vector<float>>(&results[index].data);
      ASSERT_NE(reference, nullptr);
      const Tensor<float> expected(port.shape, *reference);
      const size_t words = port.words();
      const Tensor<float> syncPort(
          port.shape, std::vector<float>(firstSync, firstSync + words));
      const Tensor<float> asyncPort(
          port.shape, std::vector<float>(firstAsync, firstAsync + words));
      EXPECT_TRUE(ExpectNear(syncPort, expected, port.atol, port.rtol))
          << "Before async";
      EXPECT_TRUE(ExpectNear(asyncPort, expected, port.atol, port.rtol))
          << "After async";
      firstSync += words;
      firstAsync += words;
    }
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

TEST_F(OnnxTest, MatMulBatchedBroadcast) {
  const std::array<int64_t, 3> leftShape{2, 3, 5};
  const std::array<int64_t, 3> rightShape{1, 5, 4};
  std::array<float, 2 * 3 * 5> left;
  std::array<float, 1 * 5 * 4> right;
  std::normal_distribution<float> distribution;
  for (float &value : left)
    value = distribution(random());
  for (float &value : right)
    value = distribution(random());
  const std::array inputs{
      OnnxInput{"x", leftShape, std::span<float>(left)},
      OnnxInput{"weights", rightShape, std::span<float>(right)}};
  CheckModel("batched_matmul", inputs, {2, 3, 4}, 1e-5f, 1e-5f,
             {sourceDirectory() / "libraries/udonblas/device/arena_sgemm.cl"});
}

TEST_F(OnnxTest, ConvolutionStridedTwoBatches) {
  CheckConvolution("strided", {2, 4, 8, 8}, {2, 3, 4, 4});
}

TEST_F(OnnxTest, ConvolutionPadded) {
  CheckConvolution("padded", {1, 4, 8, 8}, {1, 8, 8, 8});
}

TEST_F(OnnxTest, ConvolutionLargeInput) {
  CheckConvolution("large_input", {1, 2, 100, 100}, {1, 1, 50, 50});
}

TEST_F(OnnxTest, ConvolutionLargeOutput) {
  CheckConvolution("large_output", {1, 1, 64, 64}, {1, 8, 64, 64});
}

TEST_F(OnnxTest, ConvolutionLargeFilter) {
  CheckConvolution("large_filter", {1, 16, 4, 4}, {1, 128, 4, 4});
}

TEST_F(OnnxTest, ConvolutionLongReduction) {
  CheckConvolution("long_reduction", {1, 32, 6, 6}, {1, 2, 6, 6});
}

TEST_F(OnnxTest, ConvolutionLongReduction512Channels) {
  CheckConvolution("long_reduction_512", {1, 512, 4, 4}, {1, 4, 4, 4}, 1e-4f);
}

TEST_F(OnnxTest, ConvolutionAsymmetricDilated) {
  CheckConvolution("asymmetric_dilated", {2, 3, 11, 9}, {2, 5, 5, 7});
}

TEST_F(OnnxTest, ConvolutionBias) {
  CheckConvolution("bias", {2, 4, 8, 8}, {2, 8, 8, 8});
}

TEST_F(OnnxTest, RejectsGroupedConvolution) {
  RejectConvolution("grouped", "ONNX Conv with group 2 is not supported");
}

TEST_F(OnnxTest, RejectsConvolutionAutoPadding) {
  RejectConvolution("same_padding",
                    "ONNX Conv with auto_pad SAME_UPPER is not supported");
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

TEST_F(OnnxTest, ReduceMeanLastAxis) {
  CheckReduceMean("last_axis", {1, 77, 64}, {1, 77, 1}, 0.5f);
}

TEST_F(OnnxTest, ReduceMeanNonAdjacentAxes) {
  CheckReduceMean("middle_axes", {2, 3, 4, 5}, {2, 4}, 0.5f);
}

TEST_F(OnnxTest, ReduceMeanEveryAxis) {
  CheckReduceMean("every_axis", {3, 5, 7}, {1, 1, 1}, 0.5f);
}

TEST_F(OnnxTest, ReduceMeanLongRows) {
  CheckReduceMean("long_rows", {8, 4096}, {8, 1}, 0.5f);
}

TEST_F(OnnxTest, ReduceMeanAxesInput) {
  CheckReduceMean("axes_input", {4, 6, 5}, {5}, 0.0f, {OpTensorDeviceSource()});
}

TEST_F(OnnxTest, ReduceMeanOpset18EveryAxis) {
  CheckReduceMean("v18_every_axis", {4, 6, 5}, {1, 1, 1}, 0.0f,
                  {OpTensorDeviceSource()});
}

TEST_F(OnnxTest, ReduceMeanEmptyAxesIdentity) {
  CheckReduceMean("noop_with_empty_axes", {4, 6, 5}, {4, 6, 5}, 0.0f,
                  {OpTensorDeviceSource()});
}

TEST_F(OnnxTest, GatherInt64Ids) {
  std::uniform_int_distribution<int64_t> distribution(0, 4095);
  std::vector<int64_t> ids(3 * 100);
  for (int64_t &id : ids)
    id = distribution(random());
  ids[0] = 0;
  ids[1] = 4095;
  ids[2] = -1;
  ids[3] = -4096;
  constexpr int64_t shape[] = {3, 100};
  CheckGather("int64", 4096, 96, shape, std::span<int64_t>(ids), {3, 100, 96});
}

TEST_F(OnnxTest, GatherInt32Ids) {
  std::uniform_int_distribution<int32_t> distribution(-500, 499);
  std::vector<int32_t> ids(2 * 2 * 77);
  for (int32_t &id : ids)
    id = distribution(random());
  ids[0] = -500;
  ids[1] = -1;
  ids[2] = 499;
  constexpr int64_t shape[] = {2, 2, 77};
  CheckGather("int32", 500, 64, shape, std::span<int32_t>(ids), {2, 2, 77, 64});
}

TEST_F(OnnxTest, SubtractBroadcastInputs) {
  std::normal_distribution<float> distribution;
  std::vector<float> a(77 * 64), b(77);
  for (float &value : a)
    value = distribution(random());
  for (float &value : b)
    value = distribution(random());
  constexpr int64_t leftShape[] = {1, 77, 64}, rightShape[] = {1, 77, 1};
  const OnnxInput inputs[] = {{"a", leftShape, std::span<float>(a)},
                              {"b", rightShape, std::span<float>(b)}};
  CheckModel("elementwise", inputs, {1, 77, 64}, 0.0f, 1e-6f, {}, 180,
             "sub_broadcast");
}

TEST_F(OnnxTest, SubtractConstant) {
  std::normal_distribution<float> distribution;
  std::vector<float> a(4 * 20000), b(20000);
  for (float &value : a)
    value = distribution(random());
  for (float &value : b)
    value = distribution(random());
  Tensor<float>({20000}, std::move(b))
      .Write(outputDirectory() / "initializer.f32");
  constexpr int64_t shape[] = {4, 20000};
  const OnnxInput inputs[] = {{"a", shape, std::span<float>(a)}};
  CheckModel("elementwise", inputs, {4, 20000}, 0.0f, 1e-6f,
             {OpTensorDeviceSource()}, 180, "sub_constant");
}

TEST_F(OnnxTest, SqrtMagnitudesAndZeros) {
  std::uniform_real_distribution<float> exponent(-80.0f, 80.0f);
  std::vector<float> data(4096);
  for (float &value : data)
    value = std::exp(exponent(random()));
  data.insert(data.end(), {0.0f, -0.0f, 1.0f, 4.0f, 1.2e-38f, 3.4e38f});
  constexpr int64_t shape[] = {4102};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("elementwise", inputs, {4102}, 0.0f, 2.5e-7f, {}, 180,
             "sqrt_values");
}

TEST_F(OnnxTest, SqrtOfVariance) {
  std::uniform_real_distribution<float> distribution(0.0f, 3.0f);
  std::vector<float> data(77);
  for (float &value : data)
    value = distribution(random());
  constexpr int64_t shape[] = {1, 77, 1};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  CheckModel("elementwise", inputs, {1, 77, 1}, 0.0f, 2.5e-7f, {}, 180,
             "sqrt_of_variance");
}

TEST_F(OnnxTest, PowOne) { CheckConstantPower(1.0f, false, 0.0f, 2.5e-7f); }

TEST_F(OnnxTest, PowThree) { CheckConstantPower(3.0f, false, 0.0f, 4e-7f); }

TEST_F(OnnxTest, PowNegativeOne) {
  CheckConstantPower(-1.0f, false, 0.0f, 2.5e-7f);
}

TEST_F(OnnxTest, PowNegativeTwo) {
  CheckConstantPower(-2.0f, false, 0.0f, 4e-7f);
}

TEST_F(OnnxTest, PowHalf) { CheckConstantPower(0.5f, true, 0.0f, 2.5e-7f); }

TEST_F(OnnxTest, PowNegativeHalf) {
  CheckConstantPower(-0.5f, true, 0.0f, 4e-7f);
}

TEST_F(OnnxTest, PowZero) { CheckConstantPower(0.0f, false, 0.0f, 2.5e-7f); }

TEST_F(OnnxTest, PowFour) { CheckConstantPower(4.0f, false, 1e-6f, 2e-6f); }

TEST_F(OnnxTest, PowNegativeThree) {
  CheckConstantPower(-3.0f, false, 1e-6f, 2e-6f);
}

TEST_F(OnnxTest, PowFractionalConstant) {
  CheckConstantPower(1.7f, true, 1e-6f, 2e-6f);
}

TEST_F(OnnxTest, PowNegativeFractionalConstant) {
  CheckConstantPower(-2.25f, true, 1e-6f, 2e-6f);
}

TEST_F(OnnxTest, PowBroadcastIntegers) {
  std::uniform_real_distribution<float> magnitude(0.05f, 3.0f);
  std::uniform_int_distribution<int> exponent(-3, 4);
  std::vector<float> x(64 * 16), e(16);
  auto &generator = random();
  for (float &value : x)
    value = magnitude(generator) * (generator() % 2 ? 1.0f : -1.0f);
  for (float &value : e)
    value = static_cast<float>(exponent(generator));
  constexpr int64_t baseShape[] = {64, 16}, exponentShape[] = {16};
  const OnnxInput inputs[] = {{"x", baseShape, std::span<float>(x)},
                              {"e", exponentShape, std::span<float>(e)}};
  CheckModel("elementwise", inputs, {64, 16}, 1e-6f, 2e-6f, {}, 180,
             "pow_integer_exponents");
}

TEST_F(OnnxTest, PowBroadcastFractional) {
  std::uniform_real_distribution<float> base(0.1f, 3.0f), exponent(-2.5f, 2.5f);
  std::vector<float> x(64 * 16), e(64);
  for (float &value : x)
    value = base(random());
  for (float &value : e)
    value = exponent(random());
  constexpr int64_t baseShape[] = {64, 16}, exponentShape[] = {64, 1};
  const OnnxInput inputs[] = {{"x", baseShape, std::span<float>(x)},
                              {"e", exponentShape, std::span<float>(e)}};
  CheckModel("elementwise", inputs, {64, 16}, 1e-6f, 2e-6f, {}, 180,
             "pow_fractional_exponents");
}

TEST_F(OnnxTest, GraphOutputForwardsInput) {
  std::vector<float> data = {0, 1, 2, 3, 4, 5};
  constexpr int64_t shape[] = {2, 3};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"y", {2, 3}, 0, 0}};
  CheckPorts("graph_outputs", inputs, outputs, {}, 180, "identity");
}

TEST_F(OnnxTest, GraphOutputsInputAndProduct) {
  std::vector<float> data(12);
  for (size_t index = 0; index < data.size(); ++index)
    data[index] = 2.0f * index / 11.0f - 1.0f;
  constexpr int64_t shape[] = {3, 4};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"copy", {3, 4}, 0, 0},
                                   {"square", {3, 4}, 0, 0}};
  CheckPorts("graph_outputs", inputs, outputs, {OpTensorDeviceSource()}, 180,
             "input_and_product");
}

TEST_F(OnnxTest, GraphOutputsRepeatProduct) {
  std::vector<float> data(12);
  for (size_t index = 0; index < data.size(); ++index)
    data[index] = 2.0f * index / 11.0f - 1.0f;
  constexpr int64_t shape[] = {3, 4};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"square", {3, 4}, 0, 0},
                                   {"again", {3, 4}, 0, 0}};
  CheckPorts("graph_outputs", inputs, outputs, {OpTensorDeviceSource()}, 180,
             "repeated_output");
}

TEST_F(OnnxTest, GraphOutputConstant) {
  std::vector<float> data(12);
  for (size_t index = 0; index < data.size(); ++index)
    data[index] = 2.0f * index / 11.0f - 1.0f;
  constexpr int64_t shape[] = {3, 4};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"y", {3, 4}, 0, 0}};
  CheckPorts("graph_outputs", inputs, outputs, {}, 180, "constant_output");
}

TEST_F(OnnxTest, ResizeNearestAsymmetricUpsample) {
  CheckResize("asymmetric_floor", {1, 3, 5, 4}, {1, 3, 10, 8});
}

TEST_F(OnnxTest, ResizeNearestOpset19Upsample) {
  CheckResize("opset19", {2, 3, 5, 4}, {2, 3, 10, 8});
}

TEST_F(OnnxTest, ResizeNearestHalfPixelUpsample) {
  CheckResize("half_pixel", {1, 2, 4, 6}, {1, 2, 8, 12});
}

TEST_F(OnnxTest, ResizeNearestPyTorchHalfPixelUpsample) {
  CheckResize("pytorch_half_pixel", {1, 2, 3, 3}, {1, 2, 9, 9});
}

TEST_F(OnnxTest, ResizeNearestAsymmetricDownsample) {
  CheckResize("downsample_asymmetric", {1, 2, 8, 6}, {1, 2, 4, 6});
}

TEST_F(OnnxTest, ResizeNearestHalfPixelDownsample) {
  CheckResize("downsample_offset", {1, 2, 8, 6}, {1, 2, 4, 3});
}

TEST_F(OnnxTest, ResizeNearestOutputSizes) {
  CheckResize("sizes", {1, 2, 3, 5}, {1, 2, 6, 10});
}

TEST_F(OnnxTest, ResizeNearestMaximumDeviceBuffer) {
  CheckResize("largest_buffer", {1, 256, 256, 256}, {1, 256, 512, 512}, 420,
              /*omitIntermediateIR=*/true);
}

TEST_F(OnnxTest, NormalizeLayerLastAxis) {
  CheckNormalization("layer_last_axis", {2, 5, 64}, {64}, 1e-5f);
}

TEST_F(OnnxTest, NormalizeLayerTrailingAxes) {
  CheckNormalization("layer_trailing_axes", {2, 3, 4, 8}, {4, 8}, 1e-5f);
}

TEST_F(OnnxTest, NormalizeInstanceSpatialAxes) {
  CheckNormalization("instance", {2, 3, 5, 4}, {3}, 1e-5f);
}

TEST_F(OnnxTest, NormalizeGroupFromExportedPattern) {
  CheckNormalization("group", {1, 8, 8, 8}, {8, 1, 1}, 1e-4f);
}

TEST_F(OnnxTest, NormalizeGroupRowsOf131072) {
  CheckNormalization("group_long_rows", {1, 64, 256, 256}, {64, 1, 1}, 1e-4f,
                     420);
}

TEST_F(OnnxTest, NormalizeGroupRowsOf262144) {
  CheckNormalization("group_longer_rows", {1, 32, 256, 256}, {32, 1, 1}, 1e-4f,
                     420);
}

} // namespace
} // namespace udoncl::testing
