#include "ModelDeviceTest.h"
#include "OnnxReference.h"
#include "Tensor.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <string_view>
#include <set>

namespace udoncl::testing {
namespace {

struct OutputBinding {
  std::string name;
  std::vector<size_t> shape;
  float atol;
  float rtol;
  bool expectNaNs = false;

  size_t words() const {
    return std::accumulate(shape.begin(), shape.end(), size_t{1},
                           std::multiplies{});
  }
};

struct BoundedPorts {
  std::vector<std::string> frontendOptions;
  std::vector<size_t> inputCapacityWords;
  std::vector<size_t> outputCapacityWords;
};

template <typename Size>
void WriteBinding(std::ostream &header, std::string_view slot,
                  const std::string &name, std::span<const Size> shape,
                  size_t words, size_t capacityWords) {
  header << "static const char " << slot << "_name[] = " << std::quoted(name)
         << ";\nstatic const int " << slot << "_rank = " << shape.size()
         << ";\nstatic const int64_t " << slot << "_dims[] = {";
  for (const auto dimension : shape)
    header << dimension << ", ";
  if (shape.empty())
    header << "0";
  header << "};\nenum { " << slot << "_capacity_words = " << capacityWords
         << " };\nstatic uint32_t " << slot << "_words[" << words << "];\n";
}

void WritePortList(std::ostream &header, const char *macro,
                   std::string_view prefix, size_t ports) {
  header << "#define " << macro << "(apply)";
  for (size_t index = 0; index < ports; ++index)
    header << " " << '\\' << '\n'
           << "  apply(" << prefix << index << ", " << index << ")";
  header << '\n';
}

constexpr float infinity = std::numeric_limits<float>::infinity();
constexpr float maximum = std::numeric_limits<float>::max();
constexpr float smallestNormal = std::numeric_limits<float>::min();
constexpr std::array fusionSpecials = {std::bit_cast<float>(0x7fc00000u),
                                       std::bit_cast<float>(0xffc00000u),
                                       std::bit_cast<float>(0x7fc12345u),
                                       infinity,
                                       -infinity,
                                       -0.0f,
                                       0.0f,
                                       3.0e38f,
                                       -3.0e38f,
                                       1.0e30f,
                                       -1.0e-30f,
                                       100.0f,
                                       -100.0f,
                                       88.8f,
                                       -88.8f,
                                       44.5f,
                                       -44.5f,
                                       1.0e-8f,
                                       maximum,
                                       -maximum};

void SetFusionSpecials(std::span<float> x, std::span<float> y,
                       bool reluOnY = false) {
  for (size_t i = 0; i < fusionSpecials.size(); ++i) {
    const float value = fusionSpecials[i];
    // The GPU and CPU differ for huge finite trigonometric arguments and
    // overflowing tanh intermediates. Use moderate finite x while retaining
    // large finite y in the mixed graph's product.
    x[i] = reluOnY && std::isfinite(value) && std::abs(value) > 16.0f
               ? std::copysign(16.0f, value)
               : value;
    // The Device ReLU maps NaN to zero, while ONNX Runtime propagates it.
    // In the mixed graph, exercise NaN through x's trigonometric operations.
    if (!reluOnY || !std::isnan(fusionSpecials[i]))
      y[64 + i] = fusionSpecials[i];
    x[128 + i] = x[i];
    float adjacent = fusionSpecials[(i + 1) % fusionSpecials.size()];
    // Keep near-zero tanh inputs, but avoid multiplying its rounding error
    // by a huge positive y. Large finite y is exercised with ordinary x.
    if (reluOnY && std::abs(x[i]) < 1.0e-5f && std::isfinite(adjacent) &&
        adjacent > 1.0f)
      adjacent = 1.0f;
    if (!reluOnY || !std::isnan(adjacent))
      y[128 + i] = adjacent;
  }
}

class OnnxTest : public ModelDeviceTest {
protected:
  void CheckModel(const std::string &name, std::span<const OnnxInput> inputs,
                  const std::vector<size_t> &outputShape, float atol,
                  float rtol,
                  const std::vector<std::filesystem::path> &deviceSources = {},
                  unsigned runtimeTimeout = 180,
                  const std::string &variant = {},
                  const std::string &texelFormat = "rgba32_float") {
    const OutputBinding outputs[] = {{"return_val", outputShape, atol, rtol}};
    CheckPorts(name, inputs, outputs, deviceSources, runtimeTimeout, variant,
               texelFormat);
  }

  void CheckPorts(const std::string &name, std::span<const OnnxInput> inputs,
                  std::span<const OutputBinding> outputs,
                  const std::vector<std::filesystem::path> &deviceSources = {},
                  unsigned runtimeTimeout = 180,
                  const std::string &variant = {},
                  const std::string &texelFormat = "rgba32_float",
                  bool omitIntermediateIR = false,
                  const BoundedPorts &bounds = {},
                  const std::string &deviceWorkBudget = {}) {
    const auto source = sourceDirectory();
    const auto directory = outputForFormat(texelFormat);
    std::filesystem::create_directories(directory);
    const auto fixtures = source / "tests/native/onnx";
    ASSERT_FALSE(inputs.empty());
    ASSERT_FALSE(outputs.empty());
    if (!bounds.inputCapacityWords.empty())
      ASSERT_EQ(bounds.inputCapacityWords.size(), inputs.size());
    if (!bounds.outputCapacityWords.empty())
      ASSERT_EQ(bounds.outputCapacityWords.size(), outputs.size());
    std::ofstream header(directory / "fixture-model.h");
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
      ASSERT_EQ(bytes % sizeof(uint32_t), 0u);
      size_t words = bytes / sizeof(uint32_t);
      // OpenCL needs storage even for an empty tensor. Keep its logical shape
      // unchanged for the ONNX binding and the reference.
      if (words == 0) {
        Tensor<uint32_t>({1}, {0}).Write(file);
        words = 1;
      }
      const size_t capacity = bounds.inputCapacityWords.empty()
                                  ? words
                                  : bounds.inputCapacityWords[index];
      ASSERT_GE(capacity, words) << input.name;
      WriteBinding(header, "input_" + std::to_string(index), input.name,
                   input.shape, words, capacity);
      inputFiles.push_back(file);
    }
    size_t outputWords = 0;
    for (size_t index = 0; index < outputs.size(); ++index) {
      const auto &output = outputs[index];
      const size_t words = output.words();
      const size_t capacity = bounds.outputCapacityWords.empty()
                                  ? words
                                  : bounds.outputCapacityWords[index];
      ASSERT_GE(capacity, words) << output.name;
      WriteBinding(header, "output_" + std::to_string(index), output.name,
                   std::span<const size_t>(output.shape), words, capacity);
      outputWords += words;
    }
    WritePortList(header, "UDONCL_TEST_INPUTS", "input_", inputs.size());
    WritePortList(header, "UDONCL_TEST_OUTPUTS", "output_", outputs.size());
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
    std::vector<std::string> compile = {
        (source / "scripts/compile_onnx_mlir.py").string(),
        model.string(),
        "-o",
        hostMlir.string(),
        "--frontend",
        onnxFrontend().string(),
        "--lower-to-host",
        "--static-data-directory",
        staticData.string(),
        "--host-metadata",
        metadata.string(),
        "--device-texel-format=" + texelFormat};
    if (!deviceWorkBudget.empty())
      compile.push_back("--device-work-budget=" + deviceWorkBudget);
    compile.insert(compile.end(), bounds.frontendOptions.begin(),
                   bounds.frontendOptions.end());
    result = Run(python(), compile);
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
        staticData.string(), "--device-texel-format=" + texelFormat};
    if (omitIntermediateIR)
      artifactOptions.emplace_back("--omit-intermediate-ir");
    if (!deviceWorkBudget.empty())
      artifactOptions.push_back("--device-work-budget=" + deviceWorkBudget);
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
        outputWords, inputFiles, runtimeTimeout, {}, directory));
    CompareReference(inputs, outputs, outputWords, directory);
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
               "rgba32_float", omitIntermediateIR);
  }

  void CheckTiledAttention(int64_t rows) {
    constexpr int64_t Keys = 1024;
    constexpr int64_t Depth = 4;
    const std::array<int64_t, 3> queryShape{1, rows, Depth};
    const std::array<int64_t, 3> keyShape{1, Depth, Keys};
    const std::array<int64_t, 3> valueShape{1, Keys, Depth};
    std::vector<float> query(rows * Depth), key(Depth * Keys),
        value(Keys * Depth);
    std::normal_distribution<float> standard;
    std::normal_distribution<float> shifted(0.08f, 1.0f);
    for (float &element : query)
      element = standard(random());
    for (float &element : key)
      element = standard(random());
    for (float &element : value)
      element = shifted(random());
    const OnnxInput inputs[] = {{"query", queryShape, std::span<float>(query)},
                                {"key", keyShape, std::span<float>(key)},
                                {"value", valueShape, std::span<float>(value)}};
    const OutputBinding output[] = {
        {"result", {1, static_cast<size_t>(rows), Depth}, 2e-5f, 2e-4f}};
    CheckPorts("tiled_attention", inputs, output, {OpTensorDeviceSource()}, 240,
               std::to_string(rows), "rgba32_float", true, {},
               "device_cost=2000000,fragment_weight=16");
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

  void CheckGemm(const std::string &variant, std::array<int64_t, 2> shape,
                 const std::vector<size_t> &outputShape,
                 const std::string &texelFormat = "rgba32_float") {
    std::vector<float> values(shape[0] * shape[1]);
    std::normal_distribution<float> distribution;
    for (float &value : values)
      value = distribution(random());
    const std::array inputs{OnnxInput{"a", shape, std::span<float>(values)}};
    CheckModel(
        "gemm", inputs, outputShape, 1e-5f, 1e-4f,
        {sourceDirectory() / "libraries/udonblas/device/arena_sgemm.cl",
         sourceDirectory() / "libraries/udononnxoperators/device/reindex.cl",
         OpTensorDeviceSource()},
        variant == "linear" ? 480 : 240, variant, texelFormat);
  }

  void CheckLargeMatMul(const std::string &variant,
                        const std::vector<int64_t> &leftShape,
                        const std::vector<int64_t> &rightShape,
                        const std::vector<size_t> &outputShape,
                        float tolerance) {
    const auto words = [](const std::vector<int64_t> &shape) {
      return std::accumulate(shape.begin(), shape.end(), size_t{1},
                             std::multiplies{});
    };
    std::normal_distribution<float> distribution;
    std::vector<float> left(words(leftShape));
    const float scale = 1.0f / std::sqrt(static_cast<float>(leftShape.back()));
    for (float &value : left)
      value = distribution(random()) * scale;
    std::vector<OnnxInput> inputs{{"a", leftShape, std::span<float>(left)}};
    std::vector<float> right;
    if (!rightShape.empty()) {
      right.resize(words(rightShape));
      for (float &value : right)
        value = distribution(random());
      inputs.push_back({"b", rightShape, std::span<float>(right)});
    }
    const OutputBinding outputs[] = {
        {"return_val", outputShape, tolerance, tolerance}};
    CheckPorts("large_matmul", inputs, outputs, {}, 600, variant,
               "rgba32_float", true);
  }

  void CheckConvolution(const std::string &variant,
                        std::array<int64_t, 4> shape,
                        const std::vector<size_t> &outputShape,
                        float tolerance = 1e-5f,
                        const std::string &texelFormat = "rgba32_float") {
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
               deviceSources, 240, variant, texelFormat);
  }

  void CheckLibraryTexelFormats(
      const std::vector<size_t> &shape, std::initializer_list<int64_t> kernels,
      const std::function<void(const std::string &)> &run) {
    const auto inputs = random();
    auto runFormat = [&](const std::string &format) {
      SCOPED_TRACE(format);
      random() = inputs;
      ASSERT_NO_FATAL_FAILURE(run(format));
      const auto file = llvm::MemoryBuffer::getFile(
          (outputForFormat(format) / "artifact/sync/manifest.json").string());
      ASSERT_TRUE(file) << file.getError().message();
      auto document = llvm::json::parse((*file)->getBuffer());
      if (!document)
        FAIL() << llvm::toString(document.takeError());
      const auto *root = document->getAsObject();
      ASSERT_NE(root, nullptr);
      const auto *device = root->getObject("device");
      ASSERT_NE(device, nullptr);
      const auto *registered = device->getArray("kernels");
      ASSERT_NE(registered, nullptr);
      for (const int64_t id : kernels) {
        const auto matches = [&](const llvm::json::Value &value) {
          const auto *entry = value.getAsObject();
          return entry && entry->getInteger("id") == id;
        };
        auto entry =
            std::find_if(registered->begin(), registered->end(), matches);
        ASSERT_NE(entry, registered->end()) << "Kernel " << id;
        const auto *texture = entry->getAsObject()->getObject("target_texture");
        ASSERT_NE(texture, nullptr) << "Kernel " << id;
        EXPECT_TRUE(texture->getString("format") == format) << "Kernel " << id;
      }
    };
    ASSERT_NO_FATAL_FAILURE(runFormat("rgba32_float"));
    const auto packedFloats = Tensor<float>::Read(
        outputForFormat("rgba32_float") / "sync-output.f32", shape);
    ASSERT_NO_FATAL_FAILURE(runFormat("rgba8_unorm"));
    const auto packedWords = Tensor<float>::Read(
        outputForFormat("rgba8_unorm") / "sync-output.f32", shape);
    EXPECT_TRUE(ExpectBitwiseEqual(packedFloats, packedWords));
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

  void CheckDequantize(
      const std::string &variant, const std::vector<int64_t> &inputShape,
      const std::vector<size_t> &outputShape,
      const std::vector<size_t> &weightShape,
      const std::vector<size_t> &scaleShape, int32_t low, int32_t high,
      bool hasZeroPoint, bool exactValues,
      const std::vector<std::filesystem::path> &deviceSources = {}) {
    const size_t inputWords = std::accumulate(
        inputShape.begin(), inputShape.end(), size_t{1}, std::multiplies{});
    const size_t weightWords = std::accumulate(
        weightShape.begin(), weightShape.end(), size_t{1}, std::multiplies{});
    const size_t scaleWords = std::accumulate(
        scaleShape.begin(), scaleShape.end(), size_t{1}, std::multiplies{});
    std::uniform_int_distribution<int32_t> quantized(low, high);
    std::uniform_real_distribution<float> coefficients(0.002f, 0.03f);
    std::vector<int32_t> weights(weightWords);
    std::vector<float> scales(scaleWords), input(inputWords);
    for (int32_t &value : weights)
      value = quantized(random());
    weights[0] = low;
    weights[1] = high;
    for (float &value : scales)
      value = coefficients(random());
    Tensor<int32_t>(weightShape, std::move(weights))
        .Write(outputDirectory() / "weights.i32");
    Tensor<float>(scaleShape, std::move(scales))
        .Write(outputDirectory() / "scale.f32");
    if (hasZeroPoint) {
      std::vector<int32_t> zeros(scaleWords);
      for (int32_t &value : zeros)
        value = quantized(random());
      Tensor<int32_t>(scaleShape, std::move(zeros))
          .Write(outputDirectory() / "zero-point.i32");
    }
    if (!exactValues) {
      std::normal_distribution<float> activations;
      for (float &value : input)
        value = activations(random());
    }
    const OnnxInput inputs[] = {{"x", inputShape, std::span<float>(input)}};
    const OutputBinding outputs[] = {{"y", outputShape,
                                      exactValues ? 0.0f : 1e-5f,
                                      exactValues ? 0.0f : 1e-4f}};
    CheckPorts("dequantize", inputs, outputs, deviceSources, 180, variant);
  }

  std::filesystem::path ArenaSgemmDeviceSource() {
    return sourceDirectory() / "libraries/udonblas/device/arena_sgemm.cl";
  }

  void FillNormal(std::span<float> values) {
    std::normal_distribution<float> distribution;
    for (float &value : values)
      value = distribution(random());
  }

  void CheckContribRotary(const std::string &variant, int64_t width) {
    constexpr size_t positions = 128, halfHead = 32;
    std::vector<float> cosine(positions * halfHead), sine(positions * halfHead);
    for (size_t position = 0; position < positions; ++position)
      for (size_t lane = 0; lane < halfHead; ++lane) {
        const double angle = position / std::pow(1e6, double(lane) / halfHead);
        const size_t index = position * halfHead + lane;
        cosine[index] = static_cast<float>(std::cos(angle));
        sine[index] = static_cast<float>(std::sin(angle));
      }
    Tensor<float>({positions, halfHead}, std::move(cosine))
        .Write(outputDirectory() / "cos.f32");
    Tensor<float>({positions, halfHead}, std::move(sine))
        .Write(outputDirectory() / "sin.f32");
    std::vector<float> data(width);
    FillNormal(data);
    std::array<int64_t, 1> position = {97};
    const int64_t shape[] = {1, 1, width}, positionShape[] = {1, 1};
    const OnnxInput inputs[] = {
        {"x", shape, std::span<float>(data)},
        {"position_ids", positionShape, std::span<int64_t>(position)}};
    const OutputBinding outputs[] = {
        {"rotated", {1, 1, static_cast<size_t>(width)}, 1e-6f, 1e-6f}};
    CheckPorts(
        "contrib", inputs, outputs,
        {sourceDirectory() / "libraries/udononnxoperators/device/reindex.cl"},
        180, variant);
  }

  void CheckQ4Projection(int64_t depth, int64_t columns,
                         const std::string &variant,
                         bool explicitZeroPoints = false) {
    WriteQ4Weights("weight", columns, depth, explicitZeroPoints);
    std::vector<float> input(depth);
    FillNormal(input);
    const int64_t shape[] = {1, 1, depth};
    const OnnxInput inputs[] = {{"x", shape, std::span<float>(input)}};
    const OutputBinding outputs[] = {
        {"y", {1, 1, static_cast<size_t>(columns)}, 1e-4f, 1e-5f}};
    const auto device = sourceDirectory() /
                        "libraries/udononnxoperators/device/matmul_nbits.cl";
    CheckPorts("quantized", inputs, outputs, {device}, 300, variant,
               "rgba32_float", explicitZeroPoints);
  }

  void CheckFusedSoftmax(size_t rows, size_t columns,
                         const std::string &variant) {
    std::vector<float> data(rows * columns), mask(columns);
    FillNormal(data);
    for (size_t column = 0; column < columns; ++column)
      mask[column] = column % 7 ? -std::numeric_limits<float>::infinity()
                                : -0.25f * static_cast<float>(column % 13);
    if (columns == 512) {
      for (size_t i = 0; i < fusionSpecials.size(); ++i)
        data[i * 17] = fusionSpecials[i];
      // Near zero these round to the same Softmax exponential. Keep them
      // out of pointwise products with infinities or large normal values,
      // where the Device flushes denormals and the CPU preserves them.
      const size_t finiteRow = 4 * columns + 300;
      data[finiteRow] = 1.0e-40f;
      data[finiteRow + 1] = -1.0e-42f;
      data[finiteRow + 2] = std::numeric_limits<float>::denorm_min();
      data[finiteRow + 3] = smallestNormal;
      data[finiteRow + 4] = -smallestNormal;
      std::fill_n(mask.begin(), 300, -maximum);
      std::fill(mask.begin() + 300, mask.end(), 0.0f);
      std::fill_n(data.begin() + columns, columns, -infinity);
      std::fill_n(data.begin() + 2 * columns, columns, -maximum);
      data[3 * columns + 400] = 80.0f;
    } else {
      std::copy(fusionSpecials.begin(), fusionSpecials.end(), data.begin());
      for (size_t column = 1; column < columns; column += 5)
        mask[column] = -maximum;
      mask[10] = 1.0e-40f;
    }
    const int64_t shape[] = {1, static_cast<int64_t>(rows), 1,
                             static_cast<int64_t>(columns)};
    const int64_t maskShape[] = {1, 1, 1, static_cast<int64_t>(columns)};
    const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)},
                                {"mask", maskShape, std::span<float>(mask)}};
    const OutputBinding outputs[] = {
        {"masked", {1, rows, 1, columns}, 3e-7f, 2e-6f, true}};
    CheckPorts("fusion", inputs, outputs, {}, 180, variant);
  }

  void CheckBoundedGroupedAttention(int64_t past) {
    constexpr int64_t queryHeads = 32, kvHeads = 8, headSize = 64;
    constexpr int64_t queryWidth = queryHeads * headSize;
    constexpr int64_t kvWidth = kvHeads * headSize;
    constexpr int64_t maxPast = 8;
    const int64_t total = past + 1;
    std::vector<float> query(queryWidth), key(kvWidth), value(kvWidth);
    std::vector<float> pastKey(kvWidth * past), pastValue(kvWidth * past);
    FillNormal(query);
    FillNormal(key);
    FillNormal(value);
    FillNormal(pastKey);
    FillNormal(pastValue);
    std::vector<int64_t> mask(total, 1);
    constexpr int64_t qShape[] = {1, 1, queryWidth};
    constexpr int64_t kvShape[] = {1, 1, kvWidth};
    const int64_t maskShape[] = {1, total};
    const int64_t pastShape[] = {1, kvHeads, past, headSize};
    const OnnxInput inputs[] = {
        {"q", qShape, std::span<float>(query)},
        {"k", kvShape, std::span<float>(key)},
        {"v", kvShape, std::span<float>(value)},
        {"attention_mask", maskShape, std::span<int64_t>(mask)},
        {"past_key", pastShape, std::span<float>(pastKey)},
        {"past_value", pastShape, std::span<float>(pastValue)}};
    const std::vector<size_t> presentShape = {
        1, kvHeads, static_cast<size_t>(total), headSize};
    const OutputBinding outputs[] = {
        {"attention", {1, 1, queryWidth}, 1e-5f, 0.0f},
        {"present_key", presentShape, 0.0f, 0.0f},
        {"present_value", presentShape, 0.0f, 0.0f}};
    const BoundedPorts bounds{
        {"--dimension", "batch_size=1", "--dimension-bound",
         "past_sequence_length=" + std::to_string(maxPast), "--dimension-alias",
         "total_sequence_length=past_sequence_length+1"},
        {queryWidth, kvWidth, kvWidth, (maxPast + 1) * 2, kvWidth * maxPast,
         kvWidth * maxPast},
        {queryWidth, kvWidth * (maxPast + 1), kvWidth * (maxPast + 1)}};
    CheckPorts("bounded_gqa", inputs, outputs, {ArenaSgemmDeviceSource()}, 360,
               {}, "rgba8_unorm", false, bounds);
  }

  void WriteQ4Weights(std::string_view name, size_t columns, size_t depth,
                      bool explicitZeroPoints) {
    const size_t blocks = (depth + 31) / 32;
    std::uniform_real_distribution<float> scale(0.005f, 0.045f);
    std::vector<uint8_t> packed(columns * blocks * 16);
    std::vector<float> scales(columns * blocks);
    for (uint8_t &value : packed)
      value = static_cast<uint8_t>(random()());
    for (float &value : scales)
      value = scale(random());
    const std::string stem(name);
    Tensor<uint8_t>({columns, blocks, 16}, std::move(packed))
        .Write(outputDirectory() / (stem + ".u8"));
    Tensor<float>({columns, blocks}, std::move(scales))
        .Write(outputDirectory() / (stem + "-scales.f32"));
    if (explicitZeroPoints) {
      const size_t stride = (blocks + 1) / 2;
      std::vector<uint8_t> zeros(columns * stride);
      for (uint8_t &value : zeros)
        value = static_cast<uint8_t>(random()());
      Tensor<uint8_t>({columns, stride}, std::move(zeros))
          .Write(outputDirectory() / (stem + "-zeros.u8"));
    }
  }

private:
  std::filesystem::path outputForFormat(const std::string &format) const {
    if (format == "rgba32_float")
      return outputDirectory();
    return outputDirectory() / format;
  }

  void CompareReference(std::span<const OnnxInput> inputs,
                        std::span<const OutputBinding> outputs,
                        size_t outputWords, const std::filesystem::path &root) {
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
      const size_t words = port.words();
      auto expectedValues = *reference;
      std::vector<float> syncValues(firstSync, firstSync + words);
      std::vector<float> asyncValues(firstAsync, firstAsync + words);
      if (port.expectNaNs) {
        size_t nanCount = 0;
        for (size_t i = 0; i < words; ++i) {
          if (!std::isnan(expectedValues[i]))
            continue;
          ASSERT_TRUE(std::isnan(syncValues[i])) << "Before async, index " << i;
          ASSERT_TRUE(std::isnan(asyncValues[i])) << "After async, index " << i;
          expectedValues[i] = syncValues[i] = asyncValues[i] = 0.0f;
          ++nanCount;
        }
        EXPECT_GT(nanCount, 0u);
      }
      const Tensor<float> expected(port.shape, std::move(expectedValues));
      const Tensor<float> syncPort(port.shape, std::move(syncValues));
      const Tensor<float> asyncPort(port.shape, std::move(asyncValues));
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

TEST_F(OnnxTest, GemmLinear) { CheckGemm("linear", {2, 32}, {2, 40}); }

TEST_F(OnnxTest, GemmPlain) { CheckGemm("plain", {3, 24}, {3, 16}); }

TEST_F(OnnxTest, GemmTransposedA) {
  CheckGemm("transposed_a", {12, 5}, {5, 7});
}

TEST_F(OnnxTest, GemmBothTransposed) {
  CheckGemm("both_transposed", {9, 4}, {4, 6});
}

TEST_F(OnnxTest, GemmScalarBias) {
  CheckLibraryTexelFormats({4, 6}, {221, 234, 238},
                           [&](const std::string &format) {
                             CheckGemm("scalar_bias", {9, 4}, {4, 6}, format);
                           });
}

TEST_F(OnnxTest, GemmFullBias) { CheckGemm("full_bias", {6, 20}, {6, 10}); }

TEST_F(OnnxTest, GemmDiffusionTimeEmbedding) {
  CheckGemm("time_embedding", {1, 320}, {1, 1280});
}

TEST_F(OnnxTest, TransposePreservesFloatBits) {
  const std::array<int64_t, 4> shape{2, 6, 5, 7};
  const std::vector<size_t> outputShape{2, 5, 6, 7};
  std::vector<float> values(2 * 6 * 5 * 7);
  std::normal_distribution<float> distribution;
  for (float &value : values)
    value = distribution(random());
  values.front() = -0.0f;
  const std::array inputs{OnnxInput{"x", shape, std::span<float>(values)}};
  ASSERT_NO_FATAL_FAILURE(CheckLibraryTexelFormats(
      outputShape, {238}, [&](const std::string &format) {
        CheckModel("transpose", inputs, outputShape, 0.0f, 0.0f,
                   {sourceDirectory() /
                    "libraries/udononnxoperators/device/reindex.cl"},
                   180, {}, format);
      }));
  const auto reference =
      runOnnxReference(outputDirectory() / "model.onnx", inputs);
  const Tensor<float> expected(
      outputShape, std::get<std::vector<float>>(reference.at(0).data));
  const auto sync =
      Tensor<float>::Read(outputDirectory() / "sync-output.f32", outputShape);
  EXPECT_TRUE(ExpectBitwiseEqual(sync, expected));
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

TEST_F(OnnxTest, MatMulBatchedLibraryTexelFormats) {
  const std::array<int64_t, 4> shape{2, 3, 16, 32};
  const std::vector<size_t> outputShape{2, 3, 16, 8};
  std::vector<float> values(2 * 3 * 16 * 32);
  std::normal_distribution<float> distribution;
  for (float &value : values)
    value = distribution(random());
  const std::array inputs{OnnxInput{"x", shape, std::span<float>(values)}};
  CheckLibraryTexelFormats(outputShape, {237}, [&](const std::string &format) {
    CheckModel("batched_matmul", inputs, outputShape, 1e-5f, 1e-4f,
               {sourceDirectory() / "libraries/udonblas/device/arena_sgemm.cl"},
               240, "constant", format);
  });
}

TEST_F(OnnxTest, MatMulBeyondLibraryOutput) {
  CheckLargeMatMul("wide_output", {1, 4096, 512}, {}, {1, 4096, 512}, 1e-4f);
}

TEST_F(OnnxTest, MatMulBeyondLibraryAttentionScores) {
  CheckLargeMatMul("attention_scores", {1, 1, 4096, 64}, {1, 1, 64, 4096},
                   {1, 1, 4096, 4096}, 1e-4f);
}

TEST_F(OnnxTest, MatMulBeyondLibraryReduction) {
  CheckLargeMatMul("long_reduction", {1, 3, 40000}, {}, {1, 3, 5}, 1e-3f);
}

TEST_F(OnnxTest, MatMulBroadcastsBothBatchOperands) {
  CheckLargeMatMul("broadcast_batches", {2, 1, 512, 64}, {3, 64, 512},
                   {2, 3, 512, 512}, 1e-4f);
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
  CheckLibraryTexelFormats({2, 8, 8, 8}, {232}, [&](const std::string &format) {
    CheckConvolution("bias", {2, 4, 8, 8}, {2, 8, 8, 8}, 1e-5f, format);
  });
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

TEST_F(OnnxTest, DequantizeInt8ByNegativeAxis) {
  CheckDequantize("per_axis_int8", {3, 5, 7}, {3, 5, 7}, {3, 5, 7}, {5}, -128,
                  127, true, true);
}

TEST_F(OnnxTest, DequantizeUInt8ByFirstAxis) {
  CheckDequantize("per_axis_uint8", {6, 2, 3, 3}, {6, 2, 3, 3}, {6, 2, 3, 3},
                  {6}, 0, 255, true, true);
}

TEST_F(OnnxTest, DequantizeWithoutZeroPoint) {
  CheckDequantize("no_zero_point", {5, 3, 3}, {5, 3, 3}, {5, 3, 3}, {}, -128,
                  127, false, true);
}

TEST_F(OnnxTest, DequantizeOneElementScale) {
  CheckDequantize("one_element_scale", {4, 9}, {4, 9}, {4, 9}, {1}, 0, 255,
                  true, true);
}

TEST_F(OnnxTest, DequantizeInt8MatMulWeight) {
  CheckDequantize("matmul_weight", {3, 40}, {3, 24}, {40, 24}, {24}, -128, 127,
                  true, false, {ArenaSgemmDeviceSource()});
}

TEST_F(OnnxTest, DequantizeInt8ConvWeight) {
  CheckDequantize("conv_weight", {1, 8, 48, 48}, {1, 8, 48, 48}, {8, 8, 3, 3},
                  {8}, -127, 127, false, false);
}

TEST_F(OnnxTest, DequantizeBlockedInt4) {
  CheckDequantize("blocked_int4", {96, 7}, {96, 7}, {96, 7}, {3, 7}, -8, 7,
                  false, true);
}

TEST_F(OnnxTest, DequantizeBlockedUInt4ZeroPoint) {
  CheckDequantize("blocked_uint4", {5, 48}, {5, 48}, {5, 48}, {5, 3}, 0, 15,
                  true, true);
}

TEST_F(OnnxTest, DequantizeBlockedInt8PartialBlock) {
  CheckDequantize("blocked_partial", {2, 10, 4}, {2, 10, 4}, {2, 10, 4},
                  {2, 4, 4}, -128, 127, true, true);
}

TEST_F(OnnxTest, DequantizeBlockedInt4MatMulWeight) {
  CheckDequantize("blocked_matmul", {3, 64}, {3, 24}, {64, 24}, {2, 24}, -8, 7,
                  false, false, {ArenaSgemmDeviceSource()});
}

TEST_F(OnnxTest, ContribRmsNormAcrossHiddenAndHeadAxes) {
  std::vector<float> data(2048), hiddenWeight(2048), headWeight(64);
  FillNormal(data);
  FillNormal(hiddenWeight);
  FillNormal(headWeight);
  for (float &value : data)
    value *= 3.0f;
  Tensor<float>({2048}, std::move(hiddenWeight))
      .Write(outputDirectory() / "weight.f32");
  Tensor<float>({64}, std::move(headWeight))
      .Write(outputDirectory() / "head-weight.f32");
  constexpr int64_t shape[] = {1, 1, 2048};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"normed", {1, 1, 2048}, 1e-6f, 1e-5f},
                                   {"final", {1, 1, 2048}, 1e-6f, 1e-5f}};
  CheckPorts("contrib", inputs, outputs,
             {sourceDirectory() / "libraries/udonaten/device/arena_rms_norm.cl",
              OpTensorDeviceSource()},
             180, "simplified_layer_norm");
  if (HasFatalFailure())
    return;

  // The default Native D3D compiler expands forced loops before register
  // allocation. Keep the 64-trip reduction loop in the compiled program.
  std::ifstream shader(outputDirectory() /
                       "artifact/sync/kernels/kernel_217.hlsl");
  ASSERT_TRUE(shader.is_open());
  const std::string source{std::istreambuf_iterator<char>(shader), {}};
  EXPECT_NE(source.find("[loop] while"), std::string::npos);
  EXPECT_EQ(source.find("< 64u; ++"), std::string::npos);
}

TEST_F(OnnxTest, ContribSplitFeedsTwoSeparateOutputs) {
  std::vector<float> data(96);
  FillNormal(data);
  constexpr int64_t shape[] = {1, 1, 96};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"bx", {1, 32, 1}, 0.0f, 0.0f},
                                   {"negated", {1, 32, 1}, 0.0f, 0.0f}};
  CheckPorts("contrib", inputs, outputs, {}, 180, "split");
}

TEST_F(OnnxTest, ContribDepthwiseConvolutionWithCache) {
  std::vector<float> past(192), position(64), weights(192);
  FillNormal(past);
  FillNormal(position);
  FillNormal(weights);
  Tensor<float>({64, 1, 3}, std::move(weights))
      .Write(outputDirectory() / "weight.f32");
  constexpr int64_t pastShape[] = {1, 64, 3}, positionShape[] = {1, 64, 1};
  const OnnxInput inputs[] = {
      {"past_conv", pastShape, std::span<float>(past)},
      {"bx", positionShape, std::span<float>(position)}};
  const OutputBinding outputs[] = {{"y", {1, 64, 1}, 1e-6f, 1e-6f},
                                   {"present_conv", {1, 64, 3}, 0.0f, 0.0f}};
  CheckPorts(
      "contrib", inputs, outputs,
      {sourceDirectory() / "libraries/udononnxoperators/device/reindex.cl"},
      180, "depthwise_conv");
}

TEST_F(OnnxTest, ContribRotaryEmbeddingQueryHeads) {
  CheckContribRotary("rotary_query", 2048);
}

TEST_F(OnnxTest, ContribRotaryEmbeddingKeyHeads) {
  CheckContribRotary("rotary_key", 512);
}

TEST_F(OnnxTest, FusionRotarySliceConcatScale) {
  std::vector<float> data(256), cosine(64), sine(64);
  FillNormal(data);
  for (size_t i = 0; i < cosine.size(); ++i) {
    cosine[i] = static_cast<float>(std::cos(double(i) / 16.0));
    sine[i] = static_cast<float>(std::sin(double(i) / 16.0));
  }
  std::copy(fusionSpecials.begin(), fusionSpecials.end(), data.begin());
  std::copy(fusionSpecials.rbegin(), fusionSpecials.rend(), data.begin() + 32);
  cosine[3] = 0.0f;
  cosine[4] = -0.0f;
  cosine[40] = infinity;
  sine[5] = 0.0f;
  sine[41] = -infinity;
  sine[42] = fusionSpecials.front();
  Tensor<float>({1, 1, 1, 64}, std::move(cosine))
      .Write(outputDirectory() / "cos.f32");
  Tensor<float>({1, 1, 1, 64}, std::move(sine))
      .Write(outputDirectory() / "sin.f32");
  constexpr int64_t shape[] = {1, 4, 1, 64};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {
      {"rotated", {1, 4, 1, 64}, 1e-7f, 1e-6f, true}};
  CheckPorts("fusion", inputs, outputs, {}, 180, "rotated");
}

TEST_F(OnnxTest, FusionGatedProduct) {
  std::vector<float> x(256), y(256);
  FillNormal(x);
  FillNormal(y);
  SetFusionSpecials(x, y);
  constexpr int64_t shape[] = {1, 4, 1, 64};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(x)},
                              {"y", shape, std::span<float>(y)}};
  const OutputBinding outputs[] = {
      {"gated", {1, 4, 1, 64}, 1e-6f, 1e-6f, true}};
  CheckPorts("fusion", inputs, outputs, {}, 180, "gated");
}

TEST_F(OnnxTest, FusionKeyExpandReshapeTransposeScale) {
  std::vector<float> input(32);
  FillNormal(input);
  std::copy(fusionSpecials.begin(), fusionSpecials.end(), input.begin());
  constexpr int64_t shape[] = {1, 1, 4, 8};
  const OnnxInput inputs[] = {{"k", shape, std::span<float>(input)}};
  const OutputBinding outputs[] = {{"keys", {1, 8, 12}, 0.0f, 0.0f, true}};
  CheckPorts("fusion", inputs, outputs, {}, 180, "keys");
}

TEST_F(OnnxTest, FusionTrigActivationMix) {
  std::vector<float> x(256), y(256);
  FillNormal(x);
  FillNormal(y);
  SetFusionSpecials(x, y, /*reluOnY=*/true);
  constexpr int64_t shape[] = {1, 4, 1, 64};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(x)},
                              {"y", shape, std::span<float>(y)}};
  // Native exp, sin and cos add independent rounding errors in this graph.
  const OutputBinding outputs[] = {
      {"mixed", {1, 4, 1, 64}, 1e-5f, 1e-6f, true}};
  CheckPorts("fusion", inputs, outputs, {}, 180, "mixed");
}

TEST_F(OnnxTest, FusionMaskedSoftmaxSinglePass) {
  CheckFusedSoftmax(4, 64, "masked");
}

TEST_F(OnnxTest, FusionMaskedSoftmaxTwoPasses) {
  CheckFusedSoftmax(32, 512, "masked_two_pass");
}

TEST_F(OnnxTest, ContribMatMulNBitsDeepSplitK) {
  CheckQ4Projection(8192, 64, "deep_projection");
}

TEST_F(OnnxTest, ContribMatMulNBitsWideOutput) {
  CheckQ4Projection(64, 65536, "wide_projection");
}

TEST_F(OnnxTest, ContribMatMulNBitsFullPackedZeroPointProjection) {
  CheckQ4Projection(2048, 65536, "full_packed_projection",
                    /*explicitZeroPoints=*/true);
}

TEST_F(OnnxTest, ContribQuantizedGatedMlp) {
  constexpr int64_t hidden = 256, intermediate = 8192;
  WriteQ4Weights("gate", intermediate, hidden, false);
  WriteQ4Weights("up", intermediate, hidden, false);
  WriteQ4Weights("down", hidden, intermediate, false);
  std::vector<float> input(hidden);
  FillNormal(input);
  constexpr int64_t shape[] = {1, 1, hidden};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(input)}};
  const OutputBinding outputs[] = {{"h", {1, 1, intermediate}, 1e-4f, 1e-4f},
                                   {"y", {1, 1, hidden}, 1e-4f, 1e-4f}};
  const auto device =
      sourceDirectory() / "libraries/udononnxoperators/device/matmul_nbits.cl";
  CheckPorts("quantized_mlp", inputs, outputs, {device}, 300);
}

TEST_F(OnnxTest, ContribMatMulNBitsPackedOddZeroPointBlock) {
  constexpr int64_t depth = 96, columns = 40;
  WriteQ4Weights("weight", columns, depth, true);
  std::vector<float> data(depth);
  FillNormal(data);
  constexpr int64_t shape[] = {1, 1, depth};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"y", {1, 1, columns}, 1e-4f, 1e-5f}};
  const auto device =
      sourceDirectory() / "libraries/udononnxoperators/device/matmul_nbits.cl";
  CheckPorts("quantized", inputs, outputs, {device}, 240, "odd_zero_point");
}

TEST_F(OnnxTest, ContribMatMulNBitsPartialWeightBlock) {
  constexpr int64_t depth = 65, columns = 37;
  WriteQ4Weights("weight", columns, depth, false);
  std::vector<float> data(depth);
  FillNormal(data);
  constexpr int64_t shape[] = {1, 1, depth};
  const OnnxInput inputs[] = {{"x", shape, std::span<float>(data)}};
  const OutputBinding outputs[] = {{"y", {1, 1, columns}, 1e-4f, 1e-5f}};
  const auto device =
      sourceDirectory() / "libraries/udononnxoperators/device/matmul_nbits.cl";
  CheckPorts("quantized", inputs, outputs, {device}, 240, "partial_weight");
}

TEST_F(OnnxTest, ContribBoundedGroupedAttentionEmptyPast) {
  CheckBoundedGroupedAttention(0);
}

TEST_F(OnnxTest, ContribBoundedGroupedAttentionInteriorPast) {
  CheckBoundedGroupedAttention(3);
}

TEST_F(OnnxTest, ContribBoundedGroupedAttentionMaximumPast) {
  CheckBoundedGroupedAttention(8);
}

TEST_F(OnnxTest, ContribGatherBlockQuantizedThenRms) {
  constexpr int64_t vocabulary = 4096, hidden = 2048;
  WriteQ4Weights("embedding", vocabulary, hidden, true);
  std::vector<float> weight(hidden);
  FillNormal(weight);
  Tensor<float>({hidden}, std::move(weight))
      .Write(outputDirectory() / "rms.f32");
  constexpr int64_t idsShape[] = {1, 4};
  std::array<int64_t, 4> ids = {0, vocabulary - 1, -3, 1234};
  const OnnxInput inputs[] = {{"input_ids", idsShape, std::span<int64_t>(ids)}};
  const OutputBinding outputs[] = {
      {"embedded", {1, ids.size(), hidden}, 0.0f, 0.0f},
      {"normed", {1, ids.size(), hidden}, 1e-6f, 1e-5f}};
  const auto libraries = sourceDirectory() / "libraries";
  CheckPorts("quantized", inputs, outputs,
             {libraries / "udononnxoperators/device/reindex.cl",
              libraries / "udonaten/device/arena_rms_norm.cl"},
             180, "gather_normalized");
}

TEST_F(OnnxTest, ContribTiedEmbeddingDeduplicatesStaticBytes) {
  constexpr int64_t vocabulary = 2048, hidden = 128;
  WriteQ4Weights("embedding", vocabulary, hidden, true);
  std::vector<float> scale(hidden), bias(vocabulary);
  FillNormal(scale);
  FillNormal(bias);
  const auto directory = outputDirectory();
  Tensor<float>({hidden}, std::move(scale)).Write(directory / "gamma.f32");
  Tensor<float>({vocabulary}, std::move(bias)).Write(directory / "bias.f32");
  constexpr int64_t idsShape[] = {1, 1};
  std::array<int64_t, 1> ids = {1234};
  const OnnxInput inputs[] = {{"input_ids", idsShape, std::span<int64_t>(ids)}};
  const OutputBinding outputs[] = {
      {"embedded", {1, 1, hidden}, 0.0f, 0.0f},
      {"copied", {1, 1, hidden}, 0.0f, 0.0f},
      {"logits", {1, 1, vocabulary}, 1e-5f, 1e-5f}};
  const auto libraries = sourceDirectory() / "libraries";
  ASSERT_NO_FATAL_FAILURE(
      CheckPorts("quantized", inputs, outputs,
                 {libraries / "udononnxoperators/device/reindex.cl",
                  libraries / "udononnxoperators/device/matmul_nbits.cl",
                  OpTensorDeviceSource()},
                 240, "tied_embedding"));

  const auto staticData = directory / "static-tensors";
  const auto read = [](const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
      throw std::runtime_error("Could not read " + path.string());
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  std::set<std::string> payloads;
  size_t tensors = 0;
  for (const auto &entry : std::filesystem::directory_iterator(staticData)) {
    const auto path = entry.path();
    if (path.extension() != ".bytes")
      continue;
    ++tensors;
    EXPECT_TRUE(payloads.insert(read(path)).second) << path;
  }
  for (size_t index = 0; index < tensors; ++index)
    EXPECT_TRUE(std::filesystem::exists(
        staticData / ("tensor_" + std::to_string(index) + ".bytes")));
  for (const char *name : {"embedding.u8", "embedding-scales.f32",
                           "embedding-zeros.u8", "gamma.f32", "bias.f32"})
    EXPECT_TRUE(payloads.count(read(directory / name))) << name;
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

TEST_F(OnnxTest, GraphOutputsForwardThreeDistinctInputs) {
  std::vector<float> first(12, 1.0f), second(12, -3.0f), third(12, 7.0f);
  constexpr int64_t shape[] = {3, 4};
  const OnnxInput inputs[] = {{"a", shape, std::span<float>(first)},
                              {"b", shape, std::span<float>(second)},
                              {"c", shape, std::span<float>(third)}};
  const OutputBinding outputs[] = {{"third", {3, 4}, 0.0f, 0.0f},
                                   {"first", {3, 4}, 0.0f, 0.0f},
                                   {"second", {3, 4}, 0.0f, 0.0f}};
  CheckPorts("graph_outputs", inputs, outputs, {}, 180,
             "three_forwarded_inputs");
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

TEST_F(OnnxTest, TiledAttentionEightTiles) { CheckTiledAttention(64); }

TEST_F(OnnxTest, TiledAttentionThirtyTwoTiles) { CheckTiledAttention(256); }

TEST_F(OnnxTest, AttentionSplitsUnevenHeadChunks) {
  constexpr std::array<int64_t, 4> shape{1, 5, 4096, 4};
  constexpr size_t words = 1 * 5 * 4096 * 4;
  std::vector<float> q(words), k(words), v(words);
  std::normal_distribution<float> distribution;
  for (auto *input : {&q, &k, &v})
    for (float &value : *input)
      value = distribution(random());
  const OnnxInput inputs[] = {{"q", shape, std::span<float>(q)},
                              {"k", shape, std::span<float>(k)},
                              {"v", shape, std::span<float>(v)}};
  const OutputBinding outputs[] = {{"y", {1, 5, 4096, 4}, 1e-5f, 1e-4f}};
  const auto libraries = sourceDirectory() / "libraries";
  CheckPorts("attention_split", inputs, outputs,
             {libraries / "udonblas/device/arena_sgemm.cl",
              libraries / "udononnxoperators/device/reindex.cl"},
             900, {}, "rgba32_float", true);
}

} // namespace
} // namespace udoncl::testing
