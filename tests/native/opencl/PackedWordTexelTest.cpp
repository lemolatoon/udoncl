#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace udoncl::testing {
namespace {
namespace fs = std::filesystem;
using Words = std::vector<uint32_t>;
constexpr uint32_t physicalWidth = 8192;

uint32_t word(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
float number(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

llvm::json::Value ReadJson(const fs::path &path) {
  const auto file = llvm::MemoryBuffer::getFile(path.string());
  if (!file)
    throw std::runtime_error("Cannot read " + path.string());
  auto result = llvm::json::parse((*file)->getBuffer());
  if (!result)
    throw std::runtime_error(llvm::toString(result.takeError()));
  return std::move(*result);
}

class PackedWordTexelTest : public DeviceTest {
protected:
  struct Case {
    const char *name;
    Words scalars;
    std::vector<std::string> inputs;
  };
  struct FormatPair {
    std::vector<native_opencl::GatherBinding> bindings;
    uint32_t count = 0;
  };

  void SetUp() override {
    DeviceTest::SetUp();
#ifndef _WIN32
    GTEST_SKIP() << "This cross-format fixture uses the D3D11 renderer";
#endif
  }

  static llvm::json::Object Config(const char *name) {
    const auto fixture =
        sourceDirectory() / "tests/native/opencl/word_texel_kernels.json";
    const auto config = ReadJson(fixture);
    for (const auto &entry :
         *config.getAsObject()->getArray("device_kernels")) {
      const auto *kernel = entry.getAsObject();
      if (kernel->getString("kernel") == name)
        return *kernel;
    }
    throw std::runtime_error(std::string("Missing Device kernel fixture ") +
                             name);
  }

  static void SetBounds(llvm::json::Object &config, const char *literal) {
    auto bounds = llvm::json::parse(literal);
    if (!bounds)
      throw std::runtime_error(llvm::toString(bounds.takeError()));
    config["argument_bounds"] = std::move(*bounds);
  }

  void Build(llvm::json::Object config, const fs::path &source,
             const char *sourceFlag, uint32_t inputCount, uint32_t scalarCount,
             FormatPair &formats);
  void BuildLibrary(const char *name, const char *source,
                    llvm::json::Object config, FormatPair &formats);
  Words Generate(const std::string &kind, uint32_t count);
  Words Compare(native_opencl::Session &session,
                const std::vector<Words> &input, const Words &scalars,
                uint32_t count, const Words &previous = {});
  void Check(const char *name, const char *source, llvm::json::Object config,
             std::initializer_list<Case> cases);
};

void PackedWordTexelTest::Build(llvm::json::Object config,
                                const fs::path &source, const char *sourceFlag,
                                uint32_t inputCount, uint32_t scalarCount,
                                FormatPair &formats) {
  const auto id = config.getInteger("kernel_id");
  ASSERT_TRUE(id);
  const auto *global = config.getArray("global_size");
  ASSERT_NE(global, nullptr);
  const auto width = (*global)[0].getAsInteger().value_or(0);
  const auto height = (*global)[1].getAsInteger().value_or(0);
  ASSERT_GT(width, 0);
  ASSERT_GT(height, 0);
  const uint32_t words = uint32_t(width * height);
  ASSERT_EQ(words % physicalWidth, 0u);
  formats.count = words;
  for (const uint32_t texelWords : {1u, 4u}) {
    const std::string format = texelWords == 1 ? "rgba8_unorm" : "rgba32_float";
    SCOPED_TRACE(format);
    auto options = config;
    options["texel_format"] = format;
    const auto request = outputDirectory() / (format + ".json");
    std::ofstream(request)
        << llvm::formatv("{0}", llvm::json::Value(std::move(options))).str();
    const auto artifact = outputDirectory() / format;
    const auto emit =
        Run(compiler(), {"--emit-native-device-bundle", request.string(),
                         sourceFlag, source.string(), "-o", artifact.string()});
    ASSERT_EQ(emit.exitCode, 0) << emit;
    const auto manifest = ReadJson(artifact / "manifest.json");
    const auto *entries =
        manifest.getAsObject()->getObject("device")->getArray("kernels");
    ASSERT_EQ(entries->size(), 1u);
    const auto *texture =
        (*entries)[0].getAsObject()->getObject("target_texture");
    ASSERT_NE(texture, nullptr);
    EXPECT_EQ(texture->getString("format"), format);
    EXPECT_EQ(texture->getInteger("width"), physicalWidth / texelWords);
    const auto shader =
        artifact / ("kernels/kernel_" + std::to_string(*id) + ".hlsl");
    native_opencl::GatherBinding binding{
        texelWords,      words,         scalarCount,           format,
        shader.string(), physicalWidth, words / physicalWidth, inputCount};
    binding.texelWords = texelWords;
    formats.bindings.push_back(binding);
  }
}

void PackedWordTexelTest::BuildLibrary(const char *name, const char *source,
                                       llvm::json::Object config,
                                       FormatPair &formats) {
  SCOPED_TRACE(name);
  const auto *kinds = config.getArray("argument_kinds");
  ASSERT_NE(kinds, nullptr);
  const auto buffers =
      std::count_if(kinds->begin(), kinds->end(), [](const auto &item) {
        return item.getAsString() == "buffer";
      });
  ASSERT_GT(buffers, 1);
  const auto scalarCount = uint32_t(kinds->size() - buffers);
  const auto *size = config.getArray("global_size");
  ASSERT_NE(size, nullptr);
  const bool linear = (*size)[1].getAsInteger() == 1;
  const uint32_t words = linear ? 16384u : 131072u;
  config["words"] = words;
  config["global_size"] = linear ? llvm::json::Array{words, 1, 1}
                                 : llvm::json::Array{physicalWidth, 16, 1};
  llvm::json::Array inputSizes;
  for (int index = 1; index < buffers; ++index)
    inputSizes.push_back(words);
  config["input_words"] = std::move(inputSizes);
  const auto device = outputDirectory() / "library.bc";
  const auto compiled =
      CompileDeviceOpenCL(sourceDirectory() / "libraries" / source, device);
  ASSERT_EQ(compiled.exitCode, 0) << compiled;
  ASSERT_NO_FATAL_FAILURE(Build(std::move(config), device, "--device-llvm",
                                uint32_t(buffers - 1), scalarCount, formats));
}

Words PackedWordTexelTest::Generate(const std::string &kind, uint32_t count) {
  Words result;
  result.reserve(count);
  if (kind == "u") {
    while (result.size() < count)
      result.push_back(uint32_t(random()()));
  } else if (kind.rfind("i64:", 0) == 0) {
    const int limit = std::stoi(kind.substr(4));
    std::uniform_int_distribution<int32_t> signedValue(-limit, limit - 1);
    while (result.size() < count) {
      const auto x = signedValue(random());
      result.push_back(uint32_t(x));
      result.push_back(x < 0 ? 0xffffffffu : 0);
    }
  } else {
    const float low = kind == "p" ? 0.25f : kind == "b" ? 0.0f : -4.0f;
    const float high = kind == "b" ? 1.0f : 4.0f;
    std::uniform_real_distribution<float> uniform(low, high);
    while (result.size() < count) {
      float x = uniform(random());
      result.push_back(word(kind == "b" ? float(x < 0.5f) : x));
    }
    if (kind == "f") {
      constexpr uint32_t special[] = {0,           0x80000000u, 0x7f800000u,
                                      0xff800000u, 0x00000001u, 0x807fffffu,
                                      0x3f800000u};
      for (uint32_t index = 501; index < count; index += 997)
        result[index] = special[index % std::size(special)];
    }
  }
  return result;
}

Words PackedWordTexelTest::Compare(native_opencl::Session &session,
                                   const std::vector<Words> &input,
                                   const Words &scalars, uint32_t count,
                                   const Words &previous) {
  std::vector<const unsigned char *> pointers;
  for (const auto &words : input)
    pointers.push_back(reinterpret_cast<const unsigned char *>(words.data()));
  auto draw = [&](uint32_t texelWords) {
    Words output(count, 0xdeadbeefu);
    if (!session.drawGather(
            texelWords, pointers.data(), pointers.size(), count * 4,
            reinterpret_cast<const unsigned char *>(scalars.data()),
            scalars.size() * 4,
            reinterpret_cast<unsigned char *>(output.data()),
            previous.empty()
                ? nullptr
                : reinterpret_cast<const unsigned char *>(previous.data())))
      throw std::runtime_error("Device word-texel draw failed");
    return output;
  };
  const auto narrow = draw(1);
  const auto wide = draw(4);
  const auto shape = std::vector<size_t>{count / physicalWidth, physicalWidth};
  EXPECT_TRUE(ExpectExact(Tensor<uint32_t>(shape, wide),
                          Tensor<uint32_t>(shape, narrow)));
  return narrow;
}

void PackedWordTexelTest::Check(const char *name, const char *source,
                                llvm::json::Object config,
                                std::initializer_list<Case> cases) {
  FormatPair formats;
  ASSERT_NO_FATAL_FAILURE(
      BuildLibrary(name, source, std::move(config), formats));
  native_opencl::Session session("", formats.bindings, "");
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    std::vector<Words> inputs;
    for (const auto &type : test.inputs)
      inputs.push_back(Generate(type, formats.count));
    Compare(session, inputs, test.scalars, formats.count);
  }
}

TEST_F(PackedWordTexelTest, PartialWritesPreserveOtherWordsAcrossRows) {
  llvm::json::Object config{
      {"schema_version", 1},
      {"profile", "gather-f32"},
      {"words", 16384},
      {"kernel", "partial_rows"},
      {"kernel_id", 9},
      {"global_size", llvm::json::Array{physicalWidth, 2, 1}},
      {"local_size", llvm::json::Array{1, 1, 1}},
      {"global_offset", llvm::json::Array{0, 0, 0}},
      {"input_words", llvm::json::Array{16384}}};
  const auto source =
      sourceDirectory() / "tests/native/opencl/partial_output_kernel.mlir";
  FormatPair formats;
  ASSERT_NO_FATAL_FAILURE(
      Build(std::move(config), source, "--device-mlir", 1, 2, formats));
  native_opencl::Session session("", formats.bindings, "");
  for (const auto &[first, count] :
       {std::pair{37u, 5u}, std::pair{120u, 20u}}) {
    SCOPED_TRACE(first);
    const auto input = Generate("p", formats.count);
    auto expected = Generate("u", formats.count);
    const auto actual =
        Compare(session, {input}, {first, count}, formats.count, expected);
    for (uint32_t index = first * 64; index < (first + count) * 64; ++index) {
      const float value = number(input[index]);
      expected[index] = word(value + value);
    }
    EXPECT_TRUE(ExpectExact(Tensor<uint32_t>({formats.count}, actual),
                            Tensor<uint32_t>({formats.count}, expected)));
  }
}

std::array<uint32_t, 4> philox(std::array<uint32_t, 4> c,
                               std::array<uint32_t, 2> k) {
  for (unsigned i = 0; i < 10; ++i) {
    const uint64_t p0 = 0xD2511F53ull * c[0], p1 = 0xCD9E8D57ull * c[2];
    c = {uint32_t(p1 >> 32) ^ c[1] ^ k[0], uint32_t(p1),
         uint32_t(p0 >> 32) ^ c[3] ^ k[1], uint32_t(p0)};
    k[0] += 0x9E3779B9u;
    k[1] += 0xBB67AE85u;
  }
  return c;
}

double Normal(uint32_t index, uint32_t threads, uint64_t seed, uint64_t offset,
              float mean, float sigma) {
  const uint32_t lane = index % (4 * threads);
  const uint32_t component = lane / threads;
  const uint64_t counter = offset / 4 + index / (4 * threads);
  const auto block =
      philox({uint32_t(counter), uint32_t(counter >> 32), lane % threads, 0},
             {uint32_t(seed), uint32_t(seed >> 32)});
  constexpr float inverse = 2.3283064e-10f, angleScale = inverse * 6.2831855f;
  const unsigned pair = component / 2 * 2;
  const volatile float low = float(block[pair]) * inverse;
  const volatile float high = float(block[pair + 1]) * angleScale;
  const float u = low + inverse / 2, v = high + angleScale / 2;
  const double r = std::sqrt(-2.0 * std::log(double(u)));
  return mean + sigma * r * (component % 2 == 0 ? std::sin(v) : std::cos(v));
}

TEST_F(PackedWordTexelTest, NormalPreservesTheTailAndMatchesPhilox) {
  // Anchor the independent reference to the Random123 known answers.
  using Block = std::array<uint32_t, 4>;
  EXPECT_EQ(philox({0, 0, 0, 0}, {0, 0}),
            (Block{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}));
  EXPECT_EQ(philox({0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
                   {0xffffffffu, 0xffffffffu}),
            (Block{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}));
  EXPECT_EQ(philox({0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
                   {0xa4093822u, 0x299f31d0u}),
            (Block{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}));
  const auto pytorchA = philox({4, 0, 0, 0}, {0, 0});
  EXPECT_EQ(pytorchA[0], 4013802324u);
  EXPECT_EQ(pytorchA[1], 2979262830u);
  const auto pytorchB = philox({1, 0, 0, 0}, {10, 0});
  EXPECT_EQ(pytorchB[0], 2007330488u);
  EXPECT_EQ(pytorchB[1], 2354548925u);

  constexpr char kernel[] = "udonaten_normal";
  FormatPair formats;
  ASSERT_NO_FATAL_FAILURE(BuildLibrary(kernel, "udonaten/device/normal.cl",
                                       Config(kernel), formats));
  native_opencl::Session session("", formats.bindings, "");
  struct Shape {
    uint32_t count, threads;
    uint64_t seed, offset;
    float mean, sigma;
  };
  constexpr Shape cases[] = {
      {10, 256, 0, 0, 0, 1},
      {1000, 1024, 0, 0, 0, 1},
      {1000, 64, 42, 8, 0, 1},
      {1001, 256, 7, 4096, 0, 1},
      {37, 1, 3, 12, 0, 1},
      {777, 128, 0x0123456789ABCDEF, 0x400000010, 2, 0.5},
      {600, 64, 5, 4 * 0xFFFFFFFFull, 0, 1},
      {600, 64, 5, 0xFFFFFFFFFFFFFFFCull, 0, 1},
      {16000, 16128, 0x0123456789ABCDEF, 0x400000010, 2, 0.5},
      {9000, 1024, 42, 4 * 0xFFFFFFFFull, 0, 1}};
  // PyTorch CUDA output for torch.manual_seed(0), torch.randn(10).
  constexpr float cuda[] = {-0.9247f, -0.4253f, -2.6438f, 0.1452f,  -0.1209f,
                            -0.5797f, -0.6229f, -0.3284f, -1.0745f, -0.3631f};
  const Words zero(formats.count);
  const Words firstScalars{10, 256, 0, 0, 0, 0, word(0), word(1)};
  auto laterScalars = firstScalars;
  laterScalars[4] = 4;
  const auto first = Compare(session, {zero}, firstScalars, formats.count);
  const auto repeated = Compare(session, {zero}, firstScalars, formats.count);
  const auto later = Compare(session, {zero}, laterScalars, formats.count);
  EXPECT_EQ(first, repeated);
  EXPECT_FALSE(std::equal(first.begin(), first.begin() + 10, later.begin()));
  for (const Shape &shape : cases) {
    SCOPED_TRACE(::testing::Message() << shape.count << ", " << shape.offset);
    const auto previous = Generate("u", formats.count);
    const auto result = Compare(
        session, {previous},
        {shape.count, shape.threads, uint32_t(shape.seed),
         uint32_t(shape.seed >> 32), uint32_t(shape.offset),
         uint32_t(shape.offset >> 32), word(shape.mean), word(shape.sigma)},
        formats.count, zero);
    for (uint32_t index = 0; index < formats.count; ++index) {
      if (index >= shape.count) {
        EXPECT_EQ(result[index], previous[index]) << index;
      } else {
        const double expected = Normal(index, shape.threads, shape.seed,
                                       shape.offset, shape.mean, shape.sigma);
        EXPECT_NEAR(number(result[index]), expected,
                    2e-5 * shape.sigma + 1e-5 * std::abs(expected))
            << index;
        if (shape.count == 10)
          EXPECT_NEAR(number(result[index]), cuda[index], 5e-5) << index;
      }
    }
  }
}

TEST_F(PackedWordTexelTest, NormalMatchesTheStandardDistribution) {
  constexpr char kernel[] = "udonaten_normal";
  constexpr uint32_t samples = 1 << 18;
  FormatPair formats;
  ASSERT_NO_FATAL_FAILURE(BuildLibrary(kernel, "udonaten/device/normal.cl",
                                       Config(kernel), formats));
  native_opencl::Session session("", formats.bindings, "");
  const Words zero(formats.count);
  ASSERT_EQ(samples % formats.count, 0u);
  std::vector<float> values;
  values.reserve(samples);
  double sum = 0, square = 0;
  const uint32_t threads = formats.count / 4;
  for (uint32_t pass = 0; pass < samples / formats.count; ++pass) {
    // Each draw consumes one Philox counter per thread, with four samples.
    const auto result = Compare(
        session, {zero},
        {formats.count, threads, 2024, 0, pass * 4, 0, word(0), word(1)},
        formats.count);
    for (const auto bits : result) {
      const float value = number(bits);
      ASSERT_TRUE(std::isfinite(value));
      values.push_back(value);
      sum += value;
      square += double(value) * value;
    }
  }
  const double mean = sum / samples;
  EXPECT_LT(std::abs(mean), 0.01);
  EXPECT_LT(std::abs(square / samples - mean * mean - 1), 0.01);
  std::sort(values.begin(), values.end());
  double distance = 0.0;
  for (uint32_t index = 0; index < samples; ++index) {
    const double cdf = 0.5 * std::erfc(-values[index] / std::sqrt(2.0));
    distance = std::max({distance, std::abs(cdf - double(index) / samples),
                         std::abs(cdf - double(index + 1) / samples)});
  }
  EXPECT_LT(distance, 0.0032);
}

TEST_F(PackedWordTexelTest, RmsReduce) {
  const auto *name = "udonaten_arena_rms_norm_reduce";
  auto options = Config(name);
  Check(name, "udonaten/device/arena_rms_norm.cl", std::move(options),
        {{"rms_reduce", {2048u, 2048u}, {"f"}},
         {"rms_reduce_odd", {300u, 75u}, {"f"}}});
}

TEST_F(PackedWordTexelTest, RmsFinalize) {
  const auto *name = "udonaten_arena_rms_norm_finalize";
  auto options = Config(name);
  Check(name, "udonaten/device/arena_rms_norm.cl", std::move(options),
        {{"rms_finalize",
          {2048u, 2048u, word(float(1e-05)), 1u},
          {"f", "p", "f"}},
         {"rms_finalize_odd",
          {300u, 75u, word(float(1e-05)), 1u},
          {"f", "p", "f"}}});
}

TEST_F(PackedWordTexelTest, SgemmVector) {
  const auto *name = "udonblas_arena_sgemm";
  auto options = Config(name);
  Check(name, "udonblas/device/arena_sgemm.cl", std::move(options),
        {{"sgemm_vector", {32u, 1u, 1u, 0u, 0u, word(float(1.0))}, {"f", "f"}},
         {"sgemm", {8u, 64u, 48u, 0u, 0u, word(float(1.0))}, {"f", "f"}},
         {"sgemm_odd", {7u, 13u, 9u, 1u, 1u, word(float(0.5))}, {"f", "f"}}});
}

TEST_F(PackedWordTexelTest, SgemmQk) {
  const auto *name = "udonblas_arena_sgemm_strided_batched";
  auto options = Config(name);
  Check(name, "udonblas/device/arena_sgemm.cl", std::move(options),
        {{"sgemm_qk",
          {8u, 512u, 64u, 512u, 32768u, 4096u, 4u, 0u, 0u, word(float(1.0))},
          {"f", "f"}},
         {"sgemm_pv",
          {8u, 64u, 512u, 4096u, 32768u, 512u, 4u, 0u, 0u, word(float(1.0))},
          {"f", "f"}},
         {"sgemm_batched_odd",
          {5u, 7u, 33u, 165u, 231u, 35u, 3u, 0u, 1u, word(float(1.0))},
          {"f", "f"}}});
}

TEST_F(PackedWordTexelTest, SoftmaxRows) {
  const auto *name = "udondnn_arena_softmax_forward";
  auto options = Config(name);
  Check(name, "udondnn/device/arena_softmax.cl", std::move(options),
        {{"softmax_rows", {32u, 64u, 1u, 1u, 0u, 1u}, {"f"}},
         {"softmax_odd", {4u, 37u, 1u, 3u, 1u, 1u}, {"f"}},
         {"softmax_instance", {6u, 50u, 1u, 1u, 2u, 0u}, {"f"}}});
}

TEST_F(PackedWordTexelTest, OpTensor) {
  const auto *name = "udondnn_large_op_tensor";
  auto options = Config(name);
  Check(name, "udondnn/device/large_pointwise.cl", std::move(options),
        {{"op_tensor",
          {2048u, 65537u, 134217729u, 65537u, 134217729u, 65537u, 134217729u,
           256u, word(float(1.0)), word(float(1.0)), word(float(0.0))},
          {"f", "f", "f"}},
         {"op_tensor_mul",
          {512u, 65537u, 33554433u, 65537u, 33554433u, 65537u, 33554433u, 257u,
           word(float(1.0)), word(float(1.0)), word(float(0.0))},
          {"f", "f", "f"}}});
}

TEST_F(PackedWordTexelTest, Q4Partial) {
  const auto *name = "udononnx_matmul_nbits_q4";
  auto options = Config(name);
  SetBounds(
      options,
      R"([{"index":5,"min":1,"max":4},{"index":6,"min":1,"max":512},{"index":7,"min":1,"max":2048},{"index":8,"min":0,"max":64},{"index":9,"min":1,"max":64},{"index":10,"min":0,"max":64}])");
  Check(name, "udononnxoperators/device/matmul_nbits.cl", std::move(options),
        {{"q4_partial", {1u, 64u, 2048u, 16u, 4u, 0u}, {"f", "u", "f", "f"}},
         {"q4_sum", {1u, 64u, 2048u, 0u, 1u, 4u}, {"f", "u", "f", "f"}},
         {"q4_serial_odd", {3u, 33u, 2048u, 64u, 1u, 0u}, {"f", "u", "f", "f"}},
         {"q4_tail_odd", {2u, 37u, 145u, 3u, 2u, 0u}, {"f", "u", "f", "f"}},
         {"q4_tail_sum_odd", {2u, 37u, 145u, 0u, 1u, 2u}, {"f", "u", "f", "f"}},
         {"q4_wide", {1u, 512u, 512u, 4u, 4u, 0u}, {"f", "u", "f", "f"}}});
}

TEST_F(PackedWordTexelTest, Concat) {
  const auto *name = "udononnx_concat2_f32";
  auto options = Config(name);
  Check(name, "udononnxoperators/device/reindex.cl", std::move(options),
        {{"concat", {64u, 1u, 32u, 32u}, {"f", "f"}},
         {"concat_odd", {90u, 3u, 13u, 17u}, {"f", "f"}}});
}

TEST_F(PackedWordTexelTest, Gather) {
  const auto *name = "udononnx_gather_axis0_f32";
  auto options = Config(name);
  SetBounds(
      options,
      R"([{"index":3,"min":1,"max":8192},{"index":4,"min":1,"max":2048},{"index":5,"min":1,"max":8},{"index":6,"min":1,"max":2}])");
  Check(name, "udononnxoperators/device/reindex.cl", std::move(options),
        {{"gather", {2048u, 512u, 8u, 2u}, {"f", "i64:8"}},
         {"gather_odd", {1501u, 79u, 7u, 2u}, {"f", "i64:7"}}});
}

TEST_F(PackedWordTexelTest, Cast) {
  const auto *name = "udononnx_cast_i64_f32";
  auto options = Config(name);
  SetBounds(options, R"([{"index":2,"min":1,"max":8192}])");
  Check(name, "udononnxoperators/device/reindex.cl", std::move(options),
        {{"cast", {512u}, {"u"}}, {"cast_odd", {37u}, {"i64:100000"}}});
}

TEST_F(PackedWordTexelTest, Equal) {
  const auto *name = "udononnx_equal_f32";
  auto options = Config(name);
  Check(name, "udononnxoperators/device/reindex.cl", std::move(options),
        {{"equal",
          {512u, 260u, 65537u, 33554433u, 65537u, 65537u, 65537u, 33554433u},
          {"b", "b"}}});
}

TEST_F(PackedWordTexelTest, Where) {
  const auto *name = "udononnx_where_f32";
  auto options = Config(name);
  Check(name, "udononnxoperators/device/reindex.cl", std::move(options),
        {{"where",
          {512u, 2308u, 65537u, 33554433u, 65537u, 65537u, 65537u, 33554433u,
           65537u, 33554433u},
          {"b", "f", "f"}}});
}

TEST_F(PackedWordTexelTest, UnaryCos) {
  const auto *name = "udononnx_unary_f32";
  auto options = Config(name);
  Check(name, "udononnxoperators/device/unary.cl", std::move(options),
        {{"unary_cos", {1u, 64u}, {"f"}},
         {"unary_sin", {2u, 6000u}, {"f"}},
         {"unary_neg", {3u, 16383u}, {"f"}}});
}

TEST_F(PackedWordTexelTest, ArgmaxReduce) {
  const auto *name = "udonaten_argmax_reduce";
  auto options = Config(name);
  SetBounds(options,
            R"([{"index":2,"min":0,"max":0},{"index":3,"min":1,"max":16384}])");
  Check(name, "udonaten/device/argmax.cl", std::move(options),
        {{"argmax_reduce", {0u, 16000u}, {"f"}}});
}

TEST_F(PackedWordTexelTest, ArgmaxFinalize) {
  const auto *name = "udonaten_argmax_finalize";
  auto options = Config(name);
  SetBounds(
      options,
      R"([{"index":3,"min":0,"max":0},{"index":4,"min":1,"max":16384},{"index":5,"min":0,"max":1}])");
  Check(name, "udonaten/device/argmax.cl", std::move(options),
        {{"argmax_finalize", {0u, 16000u, 1u}, {"f", "f"}}});
}

} // namespace
} // namespace udoncl::testing
