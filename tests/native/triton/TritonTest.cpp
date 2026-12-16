#include "ModelDeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace udoncl::testing {
namespace {

constexpr int words = 512;
constexpr int block = 256;

struct TritonKernel {
  const char *source;
  const char *name;
  std::string signature;
  std::string grid;
  std::string bufferSizes;
  std::vector<std::string> hostDefines;
  double absoluteTolerance = 0;
  std::string loweringOptions;
  bool matchNaNs = false;
  int numWarps = 4;
  std::string texelFormat;
  double relativeTolerance = 0;
};

enum class DotVariant {
  Default,
  Strided,
  Grid2D,
  GridFlat,
  KLoop,
  WARPDenormal
};

std::string CommaSeparated(const std::vector<int> &items) {
  std::ostringstream joined;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i)
      joined << ',';
    joined << items[i];
  }
  return joined.str();
}

class TritonTest : public ModelDeviceTest {
protected:
  void DualOutput() {
    constexpr int lanes = 16;
    const auto output = outputDirectory();
    const auto source = output / "source.f32";
    const auto reference = output / "reference.f32";
    std::vector<float> values(lanes);
    for (float &value : values)
      value = static_cast<float>(int(random()() % 513) - 256) / 16.0f;
    Tensor<float>({lanes}, std::move(values)).Write(source);
    const auto script =
        sourceDirectory() / "tests/native/triton/dual_output_reference.py";
    const auto result = RunTriton(
        {PythonPath(script), PythonPath(source), PythonPath(reference)}, true);
    ASSERT_EQ(result.exitCode, 0) << result;
    TritonKernel kernel{"../../triton/dual_output_kernel.py",
                        "dual_output",
                        "*fp32,*fp32,*fp32,16",
                        "1,1,1",
                        "16,16,16",
                        {"-DUDONCL_TEST_DUAL_OUTPUT"}};
    kernel.numWarps = 1;
    RunAgainstReference(kernel, 1, {2, lanes}, {source});
  }

  void InPlace() {
    constexpr size_t updatedWords = 16, totalWords = 20;
    const auto directory = outputDirectory();
    const auto source = directory / "source.f32";
    const auto reference = directory / "reference.f32";
    std::vector<float> values(totalWords);
    for (float &value : values)
      value = static_cast<float>(int(random()() % 513) - 256) / 16.0f;
    Tensor<float>({totalWords}, values).Write(source);
    const auto script =
        sourceDirectory() / "tests/native/triton/in_place_reference.py";
    auto result = RunTriton(
        {PythonPath(script), PythonPath(source), PythonPath(reference)}, true);
    ASSERT_EQ(result.exitCode, 0) << result;

    TritonKernel kernel{"../../triton/in_place_kernel.py",
                        "increment",
                        "*fp32,16",
                        "1,1,1",
                        "16",
                        {}};
    kernel.numWarps = 1;
    const auto device = directory / "device.mlir";
    std::filesystem::path metadata;
    ASSERT_NO_FATAL_FAILURE(CompileDevice(kernel, device, {}, metadata));
    const auto config = directory / "device.json";
    std::ofstream(config) << R"({
  "schema_version": 1, "profile": "gather-f32", "kernel": "increment",
  "kernel_id": 1, "words": 16, "global_size": [16, 1, 1],
  "local_size": [1, 1, 1], "global_offset": [0, 0, 0], "input_words": [16]
})";
    const auto artifact = directory / "device-artifact";
    result = Run(compiler(),
                 {"--emit-native-device-bundle", config.string(),
                  "--device-mlir", device.string(), "-o", artifact.string()});
    ASSERT_EQ(result.exitCode, 0) << result;
    result = PrepareNativeShaders(artifact);
    ASSERT_EQ(result.exitCode, 0) << result;
    auto fragment = artifact / "kernels/kernel_1.hlsl";
    std::string vertex;
#ifndef _WIN32
    fragment.replace_extension(".spv");
    vertex = (artifact / "fullscreen.spv").string();
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
#endif

    // Native Host lowering does not accept an in-place dispatch yet. Run the
    // verified physical kernel and its copy-back on the Device, leaving the
    // public launcher and Unity artifact contracts to their SDK tests.
    constexpr uint32_t sourceHandle = 1, scratchHandle = 2;
    std::array<uint32_t, totalWords> raw;
    std::array<uint32_t, updatedWords> scratch{};
    std::memcpy(raw.data(), values.data(), raw.size() * sizeof(uint32_t));
    native_opencl::ResidentMemory memory;
    memory.track(sourceHandle, raw.data(), raw.size());
    memory.track(scratchHandle, scratch.data(), scratch.size());
    native_opencl::GatherBinding binding{
        1, updatedWords, 0, "increment", fragment.string(), updatedWords, 1, 1};
    binding.inputWidths = {totalWords};
    binding.inputWords = {updatedWords};
    native_opencl::Session session("", {binding}, vertex, &memory);
    for (int launch = 0; launch < 2; ++launch) {
      session.drawResident(1, &sourceHandle, 1, scratchHandle, nullptr, 0);
      memory.copy(scratchHandle, sourceHandle, 0, 0, updatedWords);
    }
    memory.hostRead(sourceHandle);
    std::memcpy(values.data(), raw.data(), raw.size() * sizeof(uint32_t));
    const auto expected = Tensor<float>::Read(reference, {totalWords});
    EXPECT_TRUE(ExpectBitwiseEqual(
        Tensor<float>({totalWords}, std::move(values)), expected));
  }

  void Lfm2ArgMax(std::initializer_list<size_t> winners, int32_t winner,
                  bool paddedOutput = false) {
    constexpr size_t vocabulary = 64400;
    constexpr size_t padded = 65536;
    const auto input = outputDirectory() / "logits.f32";
    std::vector<float> logits(padded, 111.0f);
    std::fill_n(logits.begin(), vocabulary, -8.0f);
    for (const size_t index : winners)
      logits[index] = -1.0f;
    Tensor<float>({padded}, std::move(logits)).Write(input);

    TritonKernel kernel = {"../../../examples/lfm2-chat/argmax.py",
                           "lfm2_argmax_triton",
                           "*fp32,*i32",
                           "1,1,1",
                           "65536,1",
                           {"-DUDONCL_TEST_LFM2_ARGMAX"}};
    kernel.numWarps = 1;
    kernel.texelFormat = "rgba32_float";
    std::vector<std::filesystem::path> inputs{input};
    std::vector<int32_t> expectedValues{winner};
    if (paddedOutput) {
      kernel.hostDefines.emplace_back("-DUDONCL_TEST_LFM2_PADDED_OUTPUT");
      const auto initial = outputDirectory() / "initial.i32";
      Tensor<int32_t>({4}, {-1, -17, 12345, INT32_MIN}).Write(initial);
      inputs.push_back(initial);
      expectedValues.insert(expectedValues.end(), {-17, 12345, INT32_MIN});
    }
    const size_t outputWords = expectedValues.size();
#ifdef UDONCL_TEST_TRITON_PYTHON_ENABLED
    ASSERT_NO_FATAL_FAILURE(RunKernel(kernel, 1, outputWords, inputs));
#else
    const auto fixture = sourceDirectory() / "tests/triton";
    ASSERT_NO_FATAL_FAILURE(RunKernel(kernel, 1, outputWords, inputs,
                                      fixture / "lfm2_argmax.ttir",
                                      fixture / "lfm2_argmax.json"));
#endif
    const Tensor<int32_t> expected({outputWords}, std::move(expectedValues));
    for (const std::string mode : {"sync", "async"}) {
      SCOPED_TRACE(mode);
      const auto actual = Tensor<int32_t>::Read(
          outputDirectory() / (mode + "-output.f32"), {outputWords});
      EXPECT_TRUE(ExpectExact(actual, expected));
    }
  }

  void MaskedAdd(int count) {
    const auto fixture = sourceDirectory() / "tests/native/triton";
    const auto output = outputDirectory();
    const auto x = output / "x.f32";
    const auto y = output / "y.f32";
    const auto initial = output / "initial.f32";
    const auto reference = output / "reference.f32";
    std::vector<float> xValues(words), yValues(words), initialValues(words);
    auto &generator = random();
    for (int i = 0; i < words; ++i) {
      xValues[i] = static_cast<float>(int(generator() % 513) - 256) / 16;
      yValues[i] = static_cast<float>(int(generator() % 513) - 256) / 16;
      initialValues[i] = 1024.0f + i;
    }
    Tensor<float>({words}, std::move(xValues)).Write(x);
    Tensor<float>({words}, std::move(yValues)).Write(y);
    Tensor<float>({words}, std::move(initialValues)).Write(initial);

    auto result = RunTriton(
        {PythonPath(fixture / "masked_add_reference.py"), "--x", PythonPath(x),
         "--y", PythonPath(y), "--initial-output", PythonPath(initial),
         "--output", PythonPath(reference), "--count", std::to_string(count),
         "--block-size", std::to_string(block)},
        true);
    ASSERT_EQ(result.exitCode, 0) << result;
    const TritonKernel kernel = {
        "masked_add.py", "masked_add",  "*fp32,*fp32,*fp32,i32,256",
        "2,1,1",         "512,512,512", {}};
    RunAgainstReference(kernel, count, {words}, {x, y, initial});
  }

  void GuardedGather() {
    const auto output = outputDirectory();
    const auto input = output / "input.f32";
    const auto indices = output / "indices.i32";
    const std::vector<float> data = {100, 101, 102, 103, 104, 105, 106, 107,
                                     108, 109, 110, 111, 112, 113, 114, 115};
    const std::vector<int32_t> ids = {
        0,  15, -1, 30, 1,  1,         2,         14, 16, 0,  4,
        -2, 13, 7,  5,  11, INT32_MIN, INT32_MAX, 15, 0,  13, 6,
        -2, 10, 9,  4,  16, 11,        5,         8,  7,  9};
    Tensor<float>({16}, data).Write(input);
    Tensor<int32_t>({32}, ids).Write(indices);
    const auto reference = output / "reference.f32";
    const auto script =
        sourceDirectory() / "tests/native/triton/indirect_gather_reference.py";
    const auto result = RunTriton({PythonPath(script), PythonPath(input),
                                   PythonPath(indices), PythonPath(reference)},
                                  true);
    ASSERT_EQ(result.exitCode, 0) << result;
    const TritonKernel kernel = {"indirect_gather.py",
                                 "guarded_indirect_gather",
                                 "*fp32,*i32,*fp32,16",
                                 "2,1,1",
                                 "16,32,32",
                                 {"-DUDONCL_TEST_GUARDED_INDIRECT"}};
    RunAgainstReference(kernel, 1, {32}, {input, indices});
  }

  void RowSum(int count) {
    const auto output = outputDirectory();
    const auto input = output / "input.f32";
    std::vector<float> data(3 * 259);
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 259; ++column)
        data[row * 259 + column] = 1000 * row + column;
    Tensor<float>({3, 259}, std::move(data)).Write(input);
    const auto script =
        sourceDirectory() / "tests/native/triton/row_reduction_reference.py";
    const auto result = RunTriton({PythonPath(script), PythonPath(input),
                                   PythonPath(output / "reference.f32"),
                                   "--count", std::to_string(count)},
                                  true);
    ASSERT_EQ(result.exitCode, 0) << result;
    const TritonKernel kernel = {"row_reduction.py",
                                 "row_sum_kernel",
                                 "*fp32,*fp32,i32,259,512",
                                 "3,1,1",
                                 "777,3",
                                 {"-DUDONCL_TEST_ROW_SUM"}};
    RunAgainstReference(kernel, count, {3}, {input});
  }

  void RowSquares() {
    const auto output = outputDirectory();
    const auto input = output / "input.f32";
    std::vector<float> data(32 * 64);
    for (int index = 0; index < 32 * 64; ++index)
      data[index] = (index % 37) - 18;
    Tensor<float>({32, 64}, std::move(data)).Write(input);
    const auto script =
        sourceDirectory() / "tests/native/triton/row_reduction_reference.py";
    const auto result = RunTriton({PythonPath(script), PythonPath(input),
                                   PythonPath(output / "reference.f32")},
                                  true);
    ASSERT_EQ(result.exitCode, 0) << result;
    const TritonKernel kernel = {
        "row_reduction.py", "row_square_sum_kernel",
        "*fp32,*fp32,64",   "32,1,1",
        "2048,32",          {"-DUDONCL_TEST_ROW_SQUARE_SUM"}};
    RunAgainstReference(kernel, 1, {32}, {input});
  }

  void TransposedView() {
    const auto input = outputDirectory() / "input.f32";
    const auto reference = outputDirectory() / "reference.f32";
    const auto script =
        sourceDirectory() / "tests/native/triton/tensor_view_reference.py";
    auto &generator = random();
    std::vector<float> values(4 * 8);
    for (auto &value : values)
      value = static_cast<float>(int(generator() % 513) - 256) / 16;
    Tensor<float>({4, 8}, std::move(values)).Write(input);

    const auto result = RunTriton(
        {PythonPath(script), PythonPath(input), PythonPath(reference)}, true);
    ASSERT_EQ(result.exitCode, 0) << result;
    const TritonKernel kernel = {
        "tensor_view.py", "transposed_affine",          "*fp32,*fp32", "1,1,1",
        "32,32",          {"-DUDONCL_TEST_TENSOR_VIEW"}};
    RunAgainstReference(kernel, 1, {8, 4}, {input});
  }

  void Dot(DotVariant variant) {
    const bool dense = variant == DotVariant::Default;
    const bool flush = variant == DotVariant::WARPDenormal;
    const bool strided = variant == DotVariant::Strided || flush;
    const bool flat = variant == DotVariant::GridFlat;
    const bool loop = variant == DotVariant::KLoop;
    const int rows = dense ? 16 : (strided ? 8 : 13);
    const int columns = dense ? 8 : (strided ? 16 : 21);
    const int depth = dense ? 16 : (strided ? 8 : (loop ? 19 : 11));
    const int aRow = dense ? depth : (strided ? 19 : (loop ? 23 : 17));
    const int aInner = strided ? 2 : 1;
    const int bInner = dense ? columns : 1;
    const int bColumn = dense ? 1 : (strided ? 11 : (loop ? 23 : 15));
    const int cRow = strided ? 21 : 23;
    const int outputWords = rows * columns;

    std::vector<std::filesystem::path> inputs;
    std::vector<int> capacities;
    auto addMatrix = [&](int height, int width, int rowStride, int colStride,
                         const auto &value) {
      const int capacity =
          (height - 1) * rowStride + (width - 1) * colStride + 1;
      std::vector<float> values(capacity, -8192.0f);
      for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col)
          values[row * rowStride + col * colStride] = value(row, col);
      inputs.push_back(outputDirectory() /
                       ("matrix-" + std::to_string(inputs.size()) + ".f32"));
      capacities.push_back(capacity);
      Tensor<float>({static_cast<size_t>(capacity)}, std::move(values))
          .Write(inputs.back());
    };

    addMatrix(rows, depth, aRow, aInner, [=](int row, int k) {
      if (flush)
        return 0x1p-127f;
      return strided ? 1.0f + (3 * row + k + 1) / 4096.0f
                     : (2 * row - k) / 32.0f;
    });
    addMatrix(depth, columns, bInner, bColumn, [=](int k, int col) {
      if (flush)
        return 0x1p120f;
      return strided ? 0.5f + (2 * k - col - 1) / 4096.0f
                     : (k + 5 * col - 3) / 64.0f;
    });
    if (!dense)
      addMatrix(rows, columns, cRow, 1, [=](int row, int col) {
        if (flush)
          return 0.0f;
        return strided ? (3 * row - 5 * col + 2) / 128.0f
                       : (row - 3 * col) / 16.0f;
      });
    capacities.push_back(outputWords);

    const char *kernelName;
    const char *grid = "1,1,1";
    std::vector<int> constants = {rows, columns, depth};
    std::string signature = "*fp32,*fp32,*fp32,";
    if (dense) {
      kernelName = "dot_default_kernel";
    } else if (strided) {
      kernelName = "dot_kernel";
      constants.insert(constants.end(),
                       {aRow, aInner, bInner, bColumn, cRow, 1, 0});
    } else {
      kernelName = loop ? "tiled_dot_loop_kernel" : "tiled_dot_kernel";
      grid = flat ? "4,1,1" : "2,2,1";
      constants.insert(constants.end(), {8, 16, 16, aRow, bColumn, cRow});
      if (!loop)
        constants.push_back(flat);
    }
    if (!dense)
      signature += "*fp32,";
    signature += CommaSeparated(constants);

    std::vector<std::string> defines{
        "-DUDONCL_TEST_DOT",
        std::string("-DTRITON_DOT_LAUNCH=") + kernelName + "_launch",
        "-DX_WORDS=" + std::to_string(capacities[0]),
        "-DY_WORDS=" + std::to_string(capacities[1]),
        "-DOUTPUT_WORDS=" + std::to_string(outputWords)};
    if (!dense)
      defines.push_back("-DZ_WORDS=" + std::to_string(capacities[2]));
    const auto script =
        sourceDirectory() / "tests/native/triton/dot_reference.py";
    std::vector<std::string> args{
        PythonPath(script),
        "--kernel",
        kernelName,
        "--grid",
        grid,
        "--constants",
        CommaSeparated(constants),
        "--output",
        PythonPath(outputDirectory() / "reference.f32"),
        "--words",
        std::to_string(outputWords),
        "--inputs"};
    for (const auto &input : inputs)
      args.push_back(PythonPath(input));
    if (flush)
      args.push_back("--flush-denormals");
    const auto result = RunTriton(args, true);
    ASSERT_EQ(result.exitCode, 0) << result;

    const TritonKernel kernel{"dot.py",
                              kernelName,
                              std::move(signature),
                              grid,
                              CommaSeparated(capacities),
                              std::move(defines),
                              strided && !flush ? 2e-6 : 0};
    RunAgainstReference(
        kernel, 1, {static_cast<size_t>(rows), static_cast<size_t>(columns)},
        inputs);
  }

  void LongRow(int count, bool splitDrawBudget,
               bool testFloatRounding = false) {
    constexpr int rows = 3;
    constexpr int width = 8193;
    const auto input = outputDirectory() / "input.f32";
    const auto reference = outputDirectory() / "reference.f32";
    const auto script =
        sourceDirectory() / "tests/native/triton/long_row_sum_reference.py";
    const char *stageWidth = splitDrawBudget ? "5410" : "8192";
    std::vector<float> values(rows * width);
    for (int row = 0; row < rows; ++row)
      for (int column = 0; column < width; ++column)
        values[row * width + column] = static_cast<float>(
            (column % 11) / 8.0 - row +
            (testFloatRounding ? 0.000031 * (column % 7) : 0));
    values[2 * width - 1] = std::numeric_limits<float>::quiet_NaN();
    Tensor<float>({rows, width}, std::move(values)).Write(input);
    TritonKernel kernel{
        "long_row_sum.py", "long_row_sum", "*fp32,*fp32,i32,8193,16384",
        "3,1,1",           "24579,3",      {"-DUDONCL_TEST_LONG_ROW_SUM"}};
    kernel.matchNaNs = count == width;
    if (testFloatRounding) {
      kernel.absoluteTolerance = 1e-4;
      kernel.relativeTolerance = 1e-7;
    }
    if (splitDrawBudget)
      kernel.loweringOptions =
          " reduction-draw-budget=17000 fragment-weight=256";
#ifdef UDONCL_TEST_TRITON_PYTHON_ENABLED
    std::vector<std::string> arguments = {PythonPath(script), PythonPath(input),
                                          PythonPath(reference),
                                          std::to_string(count)};
    if (testFloatRounding) {
      arguments.emplace_back("--stage-width");
      arguments.emplace_back(stageWidth);
    }
    const auto result = RunTriton(arguments, true);
    ASSERT_EQ(result.exitCode, 0) << result;
    RunAgainstReference(kernel, count, {rows}, {input});
#else
    const auto result =
        Run(python(), {script.string(), input.string(), reference.string(),
                       std::to_string(count), "--checked-ir", "--stage-width",
                       stageWidth});
    ASSERT_EQ(result.exitCode, 0) << result;
    const auto fixture = sourceDirectory() / "tests/triton";
    RunAgainstReference(kernel, count, {rows}, {input},
                        fixture / "long_row_sum.ttir",
                        fixture / "long_row_sum.json");
#endif
  }

private:
  void CompileDevice(const TritonKernel &kernel,
                     const std::filesystem::path &device,
                     std::filesystem::path ttir,
                     std::filesystem::path &metadata) {
    const auto fixture = sourceDirectory() / "tests/native/triton";
    const auto output = outputDirectory();
    if (ttir.empty()) {
      ttir = output / "kernel.ttir";
      metadata = output / "launch.json";
      auto result = RunTriton(
          {PythonPath(sourceDirectory() / "scripts/triton/export_ttir.py"),
           PythonPath((fixture / kernel.source).lexically_normal()),
           "--kernel-name", kernel.name, "--signature", kernel.signature,
           "--num-warps", std::to_string(kernel.numWarps), "--grid",
           kernel.grid, "--output", PythonPath(ttir), "--launch-metadata",
           PythonPath(metadata)},
          false);
      ASSERT_EQ(result.exitCode, 0) << result;
    }

    auto result =
        Run(optimizer(),
            {ttir.string(),
             std::string("--vrc-lower-triton-to-gather=buffer-sizes=") +
                 kernel.bufferSizes + " program-grid=" + kernel.grid +
                 kernel.loweringOptions,
             "-o", device.string()});
    ASSERT_EQ(result.exitCode, 0) << result;
  }

  void RunKernel(const TritonKernel &kernel, int count, size_t outputWords,
                 const std::vector<std::filesystem::path> &inputs,
                 std::filesystem::path ttir = {},
                 std::filesystem::path metadata = {}) {
    const auto fixture = sourceDirectory() / "tests/native/triton";
    const auto output = outputDirectory();
    const auto device = output / "device.mlir";
    ASSERT_NO_FATAL_FAILURE(
        CompileDevice(kernel, device, std::move(ttir), metadata));
    const auto launcher = output / "launcher.mlir";
    auto result = Run(compiler(), {"--emit-user-kernel-launcher",
                                   metadata.string(), "--user-device-mlir",
                                   device.string(), "-o", launcher.string()});
    ASSERT_EQ(result.exitCode, 0) << result;

    const auto host = output / "host.bc";
    ASSERT_NO_FATAL_FAILURE(
        CompileHost(fixture / "host.c", host, kernel.hostDefines));
    const auto headers = output / "headers";
    const std::vector<std::string> deviceOptions = {
        "--user-device-mlir", device.string(), "--host-link-library",
        launcher.string()};
    auto headerOptions = deviceOptions;
    headerOptions.insert(
        headerOptions.end(),
        {"--emit-opencl-user-kernels", host.string(), "-o", headers.string()});
    result = Run(compiler(), headerOptions);
    ASSERT_EQ(result.exitCode, 0) << result;
    auto artifactOptions = deviceOptions;
    if (!kernel.texelFormat.empty())
      artifactOptions.push_back("--device-texel-format=" + kernel.texelFormat);
    ASSERT_NO_FATAL_FAILURE(RunNativeModes(
        host, deviceOptions, artifactOptions,
        {"-include", (headers / "udoncl_aot_user_kernels.h").string()}, count,
        outputWords, inputs));
  }

  void RunAgainstReference(const TritonKernel &kernel, int count,
                           const std::vector<size_t> &outputShape,
                           const std::vector<std::filesystem::path> &inputs,
                           std::filesystem::path ttir = {},
                           std::filesystem::path metadata = {}) {
    const auto output = outputDirectory();
    const auto expected =
        Tensor<float>::Read(output / "reference.f32", outputShape);
    ASSERT_NO_FATAL_FAILURE(RunKernel(kernel, count, expected.values().size(),
                                      inputs, std::move(ttir),
                                      std::move(metadata)));
    const auto sync =
        Tensor<float>::Read(output / "sync-output.f32", outputShape);
    const auto async =
        Tensor<float>::Read(output / "async-output.f32", outputShape);
    if (kernel.matchNaNs) {
      for (size_t index = 0; index < expected.values().size(); ++index) {
        const auto value = expected.values()[index];
        if (std::isnan(value)) {
          EXPECT_TRUE(std::isnan(sync.values()[index]))
              << "Before async, index " << index;
          EXPECT_TRUE(std::isnan(async.values()[index]))
              << "After async, index " << index;
        } else {
          EXPECT_EQ(sync.values()[index], value)
              << "Before async, index " << index;
          EXPECT_EQ(async.values()[index], value)
              << "After async, index " << index;
        }
      }
    } else if (kernel.absoluteTolerance) {
      EXPECT_TRUE(ExpectNear(sync, expected, kernel.absoluteTolerance,
                             kernel.relativeTolerance))
          << "Before async";
      EXPECT_TRUE(ExpectNear(async, expected, kernel.absoluteTolerance,
                             kernel.relativeTolerance))
          << "After async";
    } else {
      EXPECT_TRUE(ExpectBitwiseEqual(sync, expected)) << "Before async";
      EXPECT_TRUE(ExpectBitwiseEqual(async, expected)) << "After async";
    }
    EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
  }

  std::string PythonPath(const std::filesystem::path &path) {
#ifdef UDONCL_TEST_WSL_DISTRIBUTION
    const auto result = Run(UDONCL_TEST_WSL_EXECUTABLE,
                            {"--distribution", UDONCL_TEST_WSL_DISTRIBUTION,
                             "--exec", "wslpath", "-a", "-u", path.string()});
    const auto end = result.output.find_first_of("\r\n");
    if (result.exitCode != 0 || result.output.empty() || end == 0) {
      std::ostringstream message;
      message << result;
      throw std::runtime_error(message.str());
    }
    return result.output.substr(0, end);
#else
    return path.string();
#endif
  }

  ProcessResult RunTriton(const std::vector<std::string> &arguments,
                          bool interpret) {
    const std::string environment =
        interpret ? "TRITON_INTERPRET=1" : "TRITON_INTERPRET=0";
#ifdef UDONCL_TEST_WSL_DISTRIBUTION
    std::vector<std::string> command = {
        "--distribution", UDONCL_TEST_WSL_DISTRIBUTION, "--exec", "env",
        environment,      UDONCL_TEST_TRITON_PYTHON};
    command.insert(command.end(), arguments.begin(), arguments.end());
    return Run(UDONCL_TEST_WSL_EXECUTABLE, command);
#else
    return Run(UDONCL_TEST_TRITON_PYTHON, arguments, 180, {environment});
#endif
  }
};

TEST_F(TritonTest, Lfm2ArgMaxIgnoresPadding) { Lfm2ArgMax({0}, 0); }

TEST_F(TritonTest, Lfm2ArgMaxPicksFirstTie) { Lfm2ArgMax({332, 61111}, 332); }

TEST_F(TritonTest, Lfm2ArgMaxIncludesLastToken) { Lfm2ArgMax({64399}, 64399); }

TEST_F(TritonTest, Lfm2ArgMaxPreservesAdjacentOutputLanes) {
  Lfm2ArgMax({64399}, 64399, true);
}

#ifdef UDONCL_TEST_TRITON_PYTHON_ENABLED
TEST_F(TritonTest, MaskedAddSingleLane) { MaskedAdd(1); }

TEST_F(TritonTest, MaskedAddPartialSecondProgram) { MaskedAdd(259); }

TEST_F(TritonTest, MaskedAddFullGrid) { MaskedAdd(512); }

TEST_F(TritonTest, GuardedIndirectGather) { GuardedGather(); }

TEST_F(TritonTest, DualOutputMatchesInterpreter) { DualOutput(); }

TEST_F(TritonTest, InPlaceUpdatesAndPreservesTail) { InPlace(); }

TEST_F(TritonTest, RowSumEmpty) { RowSum(0); }

TEST_F(TritonTest, RowSumOneColumn) { RowSum(1); }

TEST_F(TritonTest, RowSumNearFull) { RowSum(258); }

TEST_F(TritonTest, RowSumFull) { RowSum(259); }

TEST_F(TritonTest, RowSquareSum) { RowSquares(); }

TEST_F(TritonTest, TransposedAffineView) { TransposedView(); }

TEST_F(TritonTest, DotWithoutAccumulator) { Dot(DotVariant::Default); }

TEST_F(TritonTest, DotWithStridesAndAccumulator) { Dot(DotVariant::Strided); }

TEST_F(TritonTest, DotWithTwoDimensionalTiles) { Dot(DotVariant::Grid2D); }

TEST_F(TritonTest, DotWithFlattenedTiles) { Dot(DotVariant::GridFlat); }

TEST_F(TritonTest, DotWithLoopedInnerTiles) { Dot(DotVariant::KLoop); }

TEST_F(TritonTest, DotFlushesDenormalInputOnWARP) {
#ifdef _WIN32
  Dot(DotVariant::WARPDenormal);
#else
  GTEST_SKIP() << "Windows D3D11 denormal behavior";
#endif
}

#endif

TEST_F(TritonTest, LongRowEmpty) { LongRow(0, false); }

TEST_F(TritonTest, LongRowSingleColumn) { LongRow(1, false); }

TEST_F(TritonTest, LongRowPartiallyMaskedFirstStage) { LongRow(8191, false); }

TEST_F(TritonTest, LongRowFinalColumnMasked) { LongRow(8192, false); }

TEST_F(TritonTest, LongRowFinalColumnNaN) { LongRow(8193, false); }

TEST_F(TritonTest, BudgetedLongRowEmpty) { LongRow(0, true); }

TEST_F(TritonTest, BudgetedLongRowSingleColumn) { LongRow(1, true); }

TEST_F(TritonTest, BudgetedLongRowPartiallyMaskedFirstStage) {
  LongRow(8191, true);
}

TEST_F(TritonTest, BudgetedLongRowFinalColumnMasked) { LongRow(8192, true); }

TEST_F(TritonTest, BudgetedLongRowFinalColumnNaN) { LongRow(8193, true); }

TEST_F(TritonTest, LongRowRoundsWithinStageError) {
  LongRow(8192, /*splitDrawBudget=*/false, /*testFloatRounding=*/true);
}

TEST_F(TritonTest, BudgetedLongRowRoundsWithinStageError) {
  LongRow(8192, /*splitDrawBudget=*/true, /*testFloatRounding=*/true);
}

} // namespace
} // namespace udoncl::testing
