#include "DeviceTest.h"
#include "Tensor.h"
#include "WaterDeviceReference.h"
#include "water_fixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <vector>

namespace udoncl::testing {
namespace {
namespace fs = std::filesystem;

uint32_t floatBits(float value) {
  uint32_t bits;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

class OpenCLTest : public DeviceTest {
protected:
  void CompileHost(const fs::path &source, const fs::path &object,
                   const std::vector<std::string> &options = {}) {
    const auto repository = sourceDirectory();
    std::vector<std::string> args = {
        "-target",
        "spir-unknown-unknown",
        "-x",
        "c",
        "-std=c11",
        "-nostdlibinc",
        "-Xclang",
        "-fdefault-calling-conv=cdecl",
        "-O1",
        "-fno-inline",
        "-fno-discard-value-names",
        "-fomit-frame-pointer",
        "-ffp-contract=off",
        "-I",
        (repository / "include").u8string(),
        "-I",
        (repository / "third_party/OpenCL-Headers").u8string()};
    args.insert(args.end(), options.begin(), options.end());
    args.insert(args.end(), {"-emit-llvm", "-c", source.u8string(), "-o",
                             object.u8string()});
    const auto result = Run(clang(), args);
    ASSERT_EQ(result.exitCode, 0) << result;
  }

  void Build(const fs::path &artifact, const char *budget = nullptr,
             const fs::path &hostSource = {}, const fs::path &deviceSource = {},
             const char *texelFormat = nullptr) {
    const auto output = outputDirectory();
    const auto existing =
        sourceDirectory() / "tests/infrastructure/opencl_user_kernel";
    const auto host = output / "host.bc";
    const auto device = output / "device.bc";
    const auto plan = output / "plan.json";
    const auto capacity = output / "capacity.h";
    const auto headers = output / "user-kernels";
    ASSERT_NO_FATAL_FAILURE(CompileHost(
        hostSource.empty() ? existing / "host.c" : hostSource, host));
    auto result = CompileDeviceOpenCL(
        deviceSource.empty() ? existing / "kernels.cl" : deviceSource, device);
    ASSERT_EQ(result.exitCode, 0) << result;
    result = Run(compiler(),
                 {"--plan-host-buffer-capacity", host.u8string(),
                  "--device-llvm", device.u8string(), "--capacity-header",
                  capacity.u8string(), "-o", plan.u8string()});
    ASSERT_EQ(result.exitCode, 0) << result;
    result = Run(compiler(), {"--emit-opencl-user-kernels", host.u8string(),
                              "--device-llvm", device.u8string(), "-o",
                              headers.u8string()});
    ASSERT_EQ(result.exitCode, 0) << result;
    const auto runtime = sourceDirectory() / "lib/Runtime/OpenCL";
    const auto opencl = output / "opencl.bc";
    const auto memory = output / "memory.bc";
    const auto library = output / "runtime.bc";
    ASSERT_NO_FATAL_FAILURE(
        CompileHost(runtime / "OpenCLAOT.c", opencl,
                    {"-include", capacity.u8string(), "-include",
                     (headers / "udoncl_aot_user_kernels.h").u8string()}));
    ASSERT_NO_FATAL_FAILURE(CompileHost(runtime / "DeviceMemory.c", memory,
                                        {"-include", capacity.u8string()}));
    result = Run(llvmLink(), {opencl.u8string(), memory.u8string(), "-o",
                              library.u8string()});
    ASSERT_EQ(result.exitCode, 0) << result;
    std::vector<std::string> artifactArgs = {"--emit-linked-artifact",
                                             "--target=native",
                                             "--native-mode=all",
                                             "--host-llvm",
                                             host.u8string(),
                                             "--host-library-llvm",
                                             library.u8string(),
                                             "--device-llvm",
                                             device.u8string(),
                                             "--host-buffer-plan",
                                             plan.u8string(),
                                             "--omit-intermediate-ir",
                                             "-o",
                                             artifact.u8string()};
    if (budget) {
      artifactArgs.emplace_back("--device-work-budget");
      artifactArgs.emplace_back(budget);
    }
    if (texelFormat) {
      artifactArgs.emplace_back("--device-texel-format");
      artifactArgs.emplace_back(texelFormat);
    }
    result = Run(compiler(), artifactArgs);
    ASSERT_EQ(result.exitCode, 0) << result;
    for (const auto *variant : {"sync", "async", "scheduled"})
      EXPECT_FALSE(
          std::filesystem::exists(artifact / variant / "artifact.mlir"))
          << variant << " published an intermediate checkpoint";
  }

  void CheckLoweredHost(const std::string &source, size_t words,
                        const std::vector<std::string> &commands,
                        const std::vector<uint32_t> &expected,
                        const std::string &kernels = {}) {
    const auto output = outputDirectory();
    const auto artifact = output / "artifact";
    const auto fixtures =
        sourceDirectory() / "tests/native/opencl/host_lowering";
    const auto sourcePath = fixtures / (source + ".c");
    if (kernels.empty()) {
      const auto host = output / "host.bc";
      ASSERT_NO_FATAL_FAILURE(CompileHost(sourcePath, host));
      const auto compile = Run(
          compiler(), {"--emit-linked-artifact", "--target=native",
                       "--native-mode=all", "--host-llvm", host.u8string(),
                       "--omit-intermediate-ir", "-o", artifact.u8string()});
      ASSERT_EQ(compile.exitCode, 0) << compile;
    } else {
      ASSERT_NO_FATAL_FAILURE(
          Build(artifact, nullptr, sourcePath, fixtures / kernels));
    }
    const auto main =
        sourceDirectory() / "tests/native/opencl/host_lowering_main.c";
    const Tensor<uint32_t> reference({expected.size()}, expected);
    for (const std::string mode : {"sync", "async"}) {
      SCOPED_TRACE(mode);
      const auto executable = output / (mode + ".exe");
      const auto link =
          LinkNativeHost(artifact / mode, main, executable, mode == "async");
      ASSERT_EQ(link.exitCode, 0) << link;
      const auto resultFile = output / (mode + ".bin");
      std::vector<std::string> arguments = {(artifact / mode).string(),
                                            resultFile.string(),
                                            std::to_string(words)};
      arguments.insert(arguments.end(), commands.begin(), commands.end());
      const auto result = RunNativeHost(executable, arguments, 180,
                                        {"UDONCL_NATIVE_COMPLETION=deferred"});
      ASSERT_EQ(result.exitCode, 0) << result;
      EXPECT_TRUE(ExpectExact(
          Tensor<uint32_t>::Read(resultFile, {expected.size()}), reference));
    }
  }

  void CheckConstantTable(const std::string &source) {
    const float table[] = {0.0f, 1.5f, 2.5f, 3.5f, 10.0f, 11.5f, 12.5f, 13.5f};
    std::vector<std::string> commands{"initialize"};
    std::vector<uint32_t> expected{0};
    for (const int column : {0, 1, 2, 3, 6, -1}) {
      commands.push_back(std::to_string(column));
      expected.insert(expected.end(), {0, floatBits(table[column & 3]),
                                       floatBits(table[4 + (column & 3)])});
    }
    commands.emplace_back("dispose");
    expected.push_back(0);
    CheckLoweredHost(source, 2, commands, expected);
  }

  void CheckTwoBuffers(const std::string &source) {
    constexpr int factor = 7;
    std::vector<uint32_t> expected{0, 0};
    for (const int offset : {0, 100})
      for (int index = 0; index < 32; ++index)
        expected.push_back(floatBits(float(factor * (offset + index) + 1)));
    expected.push_back(0);
    CheckLoweredHost(source, 64,
                     {"initialize", std::to_string(factor), "dispose"},
                     expected, "kernels.cl");
  }
};

TEST_F(OpenCLTest, DispatchesOneKernelFromTwoBufferSites) {
  CheckTwoBuffers("two_buffers");
}

TEST_F(OpenCLTest, PreservesSignedZeroAndAppliesHostArithmeticAfterReadback) {
  constexpr float samples[] = {2.5f, -3.0f, 0.0f,  -0.0f,
                               0.5f, -0.5f, 1.25f, 17.0f};
  std::vector<std::string> commands{"initialize"};
  std::vector<uint32_t> expected{0};
  for (size_t index = 0; index < std::size(samples); ++index) {
    commands.push_back(std::to_string(index));
    const float x = samples[index], square = x * x, twice = x + x;
    expected.insert(expected.end(),
                    {0, floatBits(square), floatBits(twice),
                     floatBits(square + 1), floatBits(twice + 1)});
  }
  commands.emplace_back("dispose");
  expected.push_back(0);
  CheckLoweredHost("fragment_arithmetic", 4, commands, expected,
                   "fragment_arithmetic.cl");
}

TEST_F(OpenCLTest, PassesSeparateBuffersThroughAHostHelper) {
  CheckTwoBuffers("buffer_helper");
}

TEST_F(OpenCLTest, ReadsConstantTableAtAnIndexedByteOffset) {
  CheckConstantTable("constant_table");
}

TEST_F(OpenCLTest, ReadsBothRowsOfAConstantTable) {
  CheckConstantTable("constant_rows");
}

TEST_F(OpenCLTest, EvaluatesEqualityLatchAcrossSeeds) {
  std::vector<std::string> commands{"initialize"};
  std::vector<uint32_t> expected{0};
  for (const int seed : {0, 1, -3, 1000}) {
    commands.push_back(std::to_string(seed));
    expected.insert(expected.end(), {0, floatBits(float(16 * seed + 120)),
                                     floatBits(float(seed + 15))});
  }
  commands.emplace_back("dispose");
  expected.push_back(0);
  CheckLoweredHost("equality_latch", 2, commands, expected);
}

TEST_F(OpenCLTest, IteratesTwoRowsBeforeReturning) {
  const float table[2][4] = {{0.5f, 1.5f, 2.5f, 3.5f},
                             {10.5f, 11.5f, 12.5f, 13.5f}};
  std::vector<std::string> commands{"initialize"};
  std::vector<uint32_t> expected{0};
  for (const int column : {0, 1, 2, 3, 6, -1}) {
    commands.push_back(std::to_string(column));
    expected.insert(expected.end(),
                    {0, floatBits(table[0][column & 3] * column),
                     floatBits(table[1][column & 3] * column)});
  }
  commands.emplace_back("dispose");
  expected.push_back(0);
  CheckLoweredHost("two_rows", 2, commands, expected);
}

TEST_F(OpenCLTest, DisposesAndRecreatesTheKernel) {
  constexpr uint32_t invalidOperation = static_cast<uint32_t>(-59);
  std::vector<uint32_t> expected{0, 0};
  for (int index = 0; index < 32; ++index)
    expected.push_back(floatBits(float(3 * index + 1)));
  expected.insert(expected.end(),
                  {0, invalidOperation, invalidOperation, 0, 0});
  for (int index = 0; index < 32; ++index)
    expected.push_back(floatBits(float(5 * index + 1)));
  expected.push_back(0);
  CheckLoweredHost("clear_kernel", 32,
                   {"initialize", "3", "dispose", "3", "dispose", "initialize",
                    "5", "dispose"},
                   expected, "kernels.cl");
}

TEST_F(OpenCLTest, LooksUpThreeNamedKernelsAfterHostLinking) {
  std::vector<uint32_t> expected{0, 0};
  for (int index = 0; index < 32; ++index)
    expected.push_back(floatBits(float(2 * index + 5)));
  expected.push_back(0);
  CheckLoweredHost("kernel_names", 32, {"initialize", "0", "dispose"}, expected,
                   "kernel_names.cl");
}

TEST_F(OpenCLTest, RunsTwoUserKernelsWithIdenticalSyncAndAsyncResults) {
  const auto fixture = sourceDirectory() / "tests/native/opencl/main.c";
  const auto output = outputDirectory();
  const auto artifact = output / "artifact";
  ASSERT_NO_FATAL_FAILURE(Build(artifact));

  constexpr int words = 32;
  const int count = int(random()() % (words - 1)) + 1;
  const float alpha = float(random()() % 7 + 1);
  const float factor = -float(random()() % 7 + 1);
  const auto input = output / "input.bin";
  Tensor<float>({3}, {float(count), alpha, factor}).Write(input);
  std::vector<float> expectedValues;
  for (int index = 0; index < words; ++index)
    expectedValues.push_back(factor * (index < count ? alpha * index + 1 : 0));
  const Tensor<float> expected({words}, expectedValues);

  const auto sync = output / "sync.exe";
  auto result = LinkNativeHost(artifact / "sync", fixture, sync);
  ASSERT_EQ(result.exitCode, 0) << result;
  const auto syncOutput = output / "sync.bin";
  result = RunNativeHost(sync, {(artifact / "sync").u8string(),
                                input.u8string(), syncOutput.u8string()});
  ASSERT_EQ(result.exitCode, 0) << result;
  const auto syncTensor = Tensor<float>::Read(syncOutput, {words});
  EXPECT_TRUE(ExpectExact(syncTensor, expected));

  const auto async = output / "async.exe";
  result = LinkNativeHost(artifact / "async", fixture, async, true);
  ASSERT_EQ(result.exitCode, 0) << result;
  for (const std::string mode : {"ready", "deferred", "randomized"}) {
    SCOPED_TRACE(mode);
    const auto asyncOutput = output / (mode + ".bin");
    result = RunNativeHost(async,
                           {(artifact / "async").u8string(), input.u8string(),
                            asyncOutput.u8string()},
                           180, {"UDONCL_NATIVE_COMPLETION=" + mode});
    ASSERT_EQ(result.exitCode, 0) << result;
    const auto asyncTensor = Tensor<float>::Read(asyncOutput, {words});
    EXPECT_TRUE(ExpectExact(asyncTensor, expected));
    EXPECT_TRUE(ExpectBitwiseEqual(asyncTensor, syncTensor));
  }
}

TEST_F(OpenCLTest, SchedulesUserKernelsAcrossVirtualFrames) {
  const auto fixture = sourceDirectory() / "tests/native/opencl/main.c";
  const auto output = outputDirectory();
  const auto artifact = output / "artifact";
  ASSERT_NO_FATAL_FAILURE(Build(artifact, "device_cost=1"));

  const auto input = output / "input.bin";
  const auto nativeOutput = output / "output.bin";
  Tensor<float>({3}, {32, 1, 2}).Write(input);
  const auto variant = artifact / "scheduled";
  const auto executable = output / "scheduled.exe";
  auto result = LinkNativeHost(variant, fixture, executable, true);
  ASSERT_EQ(result.exitCode, 0) << result;
  result = RunNativeHost(executable, {variant.u8string(), input.u8string(),
                                      nativeOutput.u8string()});
  ASSERT_EQ(result.exitCode, 0) << result;

  std::vector<float> expected;
  for (int index = 0; index < 32; ++index)
    expected.push_back(2 * float(index + 1));
  EXPECT_TRUE(ExpectExact(Tensor<float>::Read(nativeOutput, {32}),
                          Tensor<float>({32}, expected)));
  // Both draws exceed the single-unit Device budget and each closes one
  // slice. Transfer completions alone do not advance the virtual clock.
  EXPECT_TRUE(result.output == "virtual_frames=3\n" ||
              result.output == "virtual_frames=3\r\n")
      << result;
}

TEST_F(OpenCLTest, KeepsManagedStringAndBorrowedArrayThroughDeviceAwait) {
  const auto fixtures = sourceDirectory() / "tests/native/opencl";
  const auto output = outputDirectory();
  const auto artifact = output / "artifact";
  ASSERT_NO_FATAL_FAILURE(
      Build(artifact, "device_cost=1", fixtures / "managed_objects_host.c"));
  for (const std::string mode : {"sync", "async", "scheduled"}) {
    SCOPED_TRACE(mode);
    const auto variant = artifact / mode;
    const auto executable = output / (mode + ".exe");
    auto result = LinkNativeHost(variant, fixtures / "managed_objects_main.c",
                                 executable, mode != "sync");
    ASSERT_EQ(result.exitCode, 0) << result;
    result = RunNativeHost(executable, {variant.u8string()}, 180,
                           {"UDONCL_NATIVE_COMPLETION=deferred"});
    EXPECT_EQ(result.exitCode, 0) << result;
  }
}

class WaterMdTest : public OpenCLTest {
protected:
  struct Call {
    WaterMdOperation operation;
    int32_t count = 0;
    int32_t status = 0;
    size_t words = 0;
    std::vector<int32_t> payload;
  };

  constexpr static size_t stateWords = WATER_PARTICLES * WATER_PARTICLE_WORDS;
  constexpr static size_t orderWords =
      WATER_PARTICLES * WATER_MEASURED_ORDER_WORDS;
  constexpr static size_t forceWords =
      WATER_PARTICLES * WATER_MEASURED_FORCE_WORDS;
  constexpr static int32_t invalidValue = -30;
  constexpr static int32_t invalidOperation = -59;

  void RunWater(const std::vector<Call> &calls,
                std::vector<std::vector<float>> &snapshots,
                unsigned timeoutSeconds = 300) {
    const auto source = sourceDirectory();
    const auto output = outputDirectory();
    const auto artifact = output / "artifact";
    ASSERT_NO_FATAL_FAILURE(
        Build(artifact, nullptr, source / "tests/native/opencl/water_host.c",
              source / "examples/water-md/device.cl", "rgba32_float"));

    const auto inputPath = output / "commands.bin";
    std::ofstream input(inputPath, std::ios::binary);
    size_t outputWords = 0;
    for (const auto &call : calls) {
      const WaterMdCommand command{call.operation, call.count};
      input.write(reinterpret_cast<const char *>(&command), sizeof(command));
      if (!call.payload.empty()) {
        ASSERT_EQ(call.payload.size(),
                  call.operation == WATER_CMD_PARAMETERS ? 1u : WATER_CELLS);
        input.write(reinterpret_cast<const char *>(call.payload.data()),
                    call.payload.size() * sizeof(call.payload[0]));
      }
      outputWords += call.words + 1;
    }
    input.close();
    ASSERT_TRUE(input);

    const auto main = source / "tests/native/opencl/water_main.c";
    std::vector<uint32_t> sync;
    for (const std::string mode : {"sync", "async"}) {
      SCOPED_TRACE(mode);
      const auto executable = output / (mode + ".exe");
      const auto resultPath = output / (mode + ".bin");
      auto result =
          LinkNativeHost(artifact / mode, main, executable, mode == "async");
      ASSERT_EQ(result.exitCode, 0) << result;
      result = RunNativeHost(
          executable,
          {(artifact / mode).string(), inputPath.string(), resultPath.string()},
          timeoutSeconds, {"UDONCL_NATIVE_COMPLETION=deferred"});
      ASSERT_EQ(result.exitCode, 0) << result;
      ASSERT_EQ(fs::file_size(resultPath), outputWords * sizeof(uint32_t));
      const auto values = Tensor<uint32_t>::Read(resultPath, {outputWords});
      if (mode == "sync")
        sync = values.values();
      else
        EXPECT_TRUE(ExpectExact(values, Tensor<uint32_t>({outputWords}, sync)));
    }
    size_t word = 0;
    for (const auto &call : calls) {
      SCOPED_TRACE(word);
      EXPECT_EQ(static_cast<int32_t>(sync[word++]), call.status);
      if (call.words == 0)
        continue;
      auto &values = snapshots.emplace_back();
      values.reserve(call.words);
      for (size_t index = 0; index < call.words; ++index) {
        const uint32_t bits = sync[word++];
        if (call.operation == WATER_CMD_FRACTION ||
            call.operation == WATER_CMD_SAVE_GRID) {
          values.push_back(static_cast<float>(bits));
        } else {
          float value;
          std::memcpy(&value, &bits, sizeof(value));
          values.push_back(value);
        }
      }
    }
  }

  static size_t Cell(const float *position) {
    const auto axis = [](float unit, float scale) {
      return static_cast<size_t>(
          std::clamp(unit * scale, 0.0f, float(WATER_GRID - 1)));
    };
    return axis(position[0], WATER_CELL_SCALE_X) +
           WATER_GRID * (axis(position[1], WATER_CELL_SCALE_Y) +
                         WATER_GRID * axis(position[2], WATER_CELL_SCALE_Z));
  }

  struct LiquidCells {
    std::array<int32_t, WATER_CELLS> population{}, liquid{};

    float Fraction(size_t cell) const {
      const auto count = population[cell];
      return count == 0 ? 0.0f
                        : float((1000 * liquid[cell] + count / 2) / count);
    }

    template <typename Contains> double Share(const Contains &contains) const {
      int molecules = 0;
      int melted = 0;
      for (size_t cell = 0; cell < WATER_CELLS; ++cell) {
        if (population[cell] >= 10 && contains(cell)) {
          molecules += population[cell];
          melted += liquid[cell];
        }
      }
      return static_cast<double>(melted) / molecules;
    }
  };

  static LiquidCells CountLiquid(const std::vector<float> &state,
                                 const std::vector<float> &order) {
    LiquidCells counts;
    for (size_t particle = 0; particle < WATER_PARTICLES; ++particle) {
      const auto cell = Cell(&state[particle * WATER_PARTICLE_WORDS]);
      ++counts.population[cell];
      counts.liquid[cell] +=
          order[particle * WATER_MEASURED_ORDER_WORDS] < WATER_LIQUID_ORDER;
    }
    return counts;
  }

  static double Percentile(std::vector<double> values, double quantile) {
    std::sort(values.begin(), values.end());
    const auto rank = quantile * (values.size() - 1);
    const auto low = static_cast<size_t>(rank);
    const auto fraction = rank - low;
    return values[low] * (1.0 - fraction) +
           values[std::min(low + 1, values.size() - 1)] * fraction;
  }

  static Call Parameters(float gravity, float friction, int32_t status = 0) {
    return {WATER_CMD_PARAMETERS,
            static_cast<int32_t>(floatBits(gravity)),
            status,
            0,
            {static_cast<int32_t>(floatBits(friction))}};
  }

  static void MeasureWater(std::vector<Call> &calls) {
    calls.insert(calls.end(), {{WATER_CMD_MEASURE},
                               {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                               {WATER_CMD_SAVE_ORDER, 0, 0, orderWords}});
  }

  static void CheckParticles(const std::vector<float> &state) {
    ASSERT_EQ(state.size(), stateWords);
    for (size_t index = 0; index < state.size();
         index += WATER_PARTICLE_WORDS) {
      SCOPED_TRACE(index / WATER_PARTICLE_WORDS);
      const float *row = &state[index];
      EXPECT_GE(row[0], 0.0f);
      EXPECT_LE(row[0], WATER_BOX_X);
      EXPECT_GE(row[1], 0.0f);
      EXPECT_LE(row[1], WATER_BOX_Y);
      EXPECT_GE(row[2], 0.0f);
      EXPECT_LE(row[2], WATER_BOX_Z);
      EXPECT_EQ(row[3], 0.0f);
      EXPECT_EQ(row[7], 0.0f);
      EXPECT_TRUE(std::isfinite(row[4]) && std::isfinite(row[5]) &&
                  std::isfinite(row[6]));
    }
  }
};

TEST_F(WaterMdTest, AdvancesTwelveStepsAndRecreatesTheSimulation) {
  const auto lattice = water::lattice();
  water::State reference;
  for (const auto &position : lattice)
    reference.push_back(water::pack(position, {}));
  const auto forces =
      water::forces(reference, water::findNeighbors(reference).mutual);
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(
      RunWater({{WATER_CMD_STEP, 1, invalidOperation},
                {WATER_CMD_INIT, 1},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_SAVE_FORCES, 0, 0, forceWords},
                {WATER_CMD_INIT, 1, invalidOperation},
                {WATER_CMD_STEP, 3},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_STEP, 0},
                {WATER_CMD_STEP, -1, invalidValue},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_STEP, 9},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_DISPOSE},
                {WATER_CMD_STEP, 1, invalidOperation},
                {WATER_CMD_DISPOSE, 0, invalidOperation},
                {WATER_CMD_INIT, 2},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_DISPOSE}},
               snapshots));
  ASSERT_EQ(snapshots.size(), 6u);
  for (const size_t index : {0u, 2u, 3u, 4u, 5u})
    ASSERT_NO_FATAL_FAILURE(CheckParticles(snapshots[index]));
  const auto &initial = snapshots[0];
  ASSERT_TRUE(ExpectExact(Tensor<float>({stateWords}, snapshots[2]),
                          Tensor<float>({stateWords}, snapshots[3])));
  ASSERT_TRUE(ExpectExact(Tensor<float>({stateWords}, initial),
                          Tensor<float>({stateWords}, snapshots[5])));
  for (size_t particle = 0; particle < WATER_PARTICLES; ++particle) {
    SCOPED_TRACE(particle);
    const size_t word = particle * WATER_PARTICLE_WORDS;
    const size_t force = particle * WATER_MEASURED_FORCE_WORDS;
    for (size_t axis = 0; axis < 3; ++axis) {
      EXPECT_NEAR(initial[word + axis], lattice[particle][axis], 2e-5f);
      EXPECT_EQ(initial[word + 4 + axis], 0.0f);
      EXPECT_NEAR(snapshots[1][force + axis], forces[particle][axis], 2e-3f);
    }
    EXPECT_NEAR(snapshots[1][force + 3], forces[particle][3], 2e-4f);
  }
  EXPECT_NE(initial, snapshots[4]);
}

TEST_F(WaterMdTest, AcceptsTemperatureAndParametersAndRejectsInvalidValues) {
  std::vector<int32_t> grid(WATER_CELLS);
  for (size_t cell = 0; cell < grid.size(); ++cell)
    grid[cell] = (cell % WATER_GRID < 4 ? 4500 : 2500) + int(cell % 7) * 10;
  auto negative = grid;
  auto aboveLimit = grid;
  negative[9] = -1;
  aboveLimit[500] = 10001;
  const auto infinity = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(
      RunWater({{WATER_CMD_GRID, 0, invalidOperation, 0, grid},
                Parameters(2e-7f, 0.02f, invalidOperation),
                {WATER_CMD_INIT, 5},
                {WATER_CMD_SHORT_GRID, 0, invalidValue, 0, grid},
                {WATER_CMD_GRID, 0, invalidValue, 0, negative},
                {WATER_CMD_GRID, 0, invalidValue, 0, aboveLimit},
                Parameters(2e-7f, -0.01f, invalidValue),
                Parameters(nan, 0.02f, invalidValue),
                Parameters(2e-7f, infinity, invalidValue),
                Parameters(-infinity, 0.02f, invalidValue),
                {WATER_CMD_STEP, 1},
                {WATER_CMD_SAVE_GRID, 0, 0, WATER_CELLS},
                {WATER_CMD_GRID, 0, 0, 0, grid},
                {WATER_CMD_STEP, 14},
                {WATER_CMD_SAVE_GRID, 0, 0, WATER_CELLS},
                Parameters(2e-7f, 0.02f),
                {WATER_CMD_STEP, 5},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_DISPOSE}},
               snapshots));
  ASSERT_EQ(snapshots.size(), 3u);
  EXPECT_EQ(snapshots[0], std::vector<float>(WATER_CELLS, 2000.0f));
  EXPECT_EQ(snapshots[1], std::vector<float>(grid.begin(), grid.end()));
  ASSERT_NO_FATAL_FAILURE(CheckParticles(snapshots[2]));
}

TEST_F(WaterMdTest, MeasuresLiquidFractionFromThePublishedState) {
  std::vector<int32_t> grid(WATER_CELLS, 2000);
  auto invalidGrid = grid;
  invalidGrid.back() = 10001;
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(
      RunWater({{WATER_CMD_INIT, 1},
                {WATER_CMD_FRACTION, 0, invalidOperation},
                {WATER_CMD_SHORT_GRID, 0, invalidValue, 0, grid},
                {WATER_CMD_GRID, 0, invalidValue, 0, invalidGrid},
                {WATER_CMD_GRID, 0, 0, 0, grid},
                {WATER_CMD_STEP, 12},
                {WATER_CMD_MEASURE},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_SAVE_ORDER, 0, 0, orderWords},
                {WATER_CMD_FRACTION, 0, 0, WATER_CELLS},
                {WATER_CMD_DISPOSE}},
               snapshots));
  ASSERT_EQ(snapshots.size(), 3u);
  ASSERT_NO_FATAL_FAILURE(CheckParticles(snapshots[0]));
  const auto counts = CountLiquid(snapshots[0], snapshots[1]);
  for (size_t cell = 0; cell < WATER_CELLS; ++cell) {
    SCOPED_TRACE(cell);
    EXPECT_EQ(snapshots[2][cell], counts.Fraction(cell));
  }
}

TEST_F(WaterMdTest, RestoresTheTemperatureGridAfterPremelting) {
  std::vector<int32_t> grid(WATER_CELLS);
  std::vector<int32_t> marked(WATER_CELLS);
  const auto hot = [](size_t cell) { return cell % WATER_GRID < 4; };
  const auto cold = [](size_t cell) { return cell % WATER_GRID >= 5; };
  for (size_t cell = 0; cell < WATER_CELLS; ++cell) {
    grid[cell] = 2500 + int(cell % 3);
    marked[cell] = hot(cell) ? 1000 : 0;
  }
  auto invalidFraction = marked;
  invalidFraction[3] = -1;
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(
      RunWater({{WATER_CMD_PREMELT, 0, invalidOperation, 0, marked},
                {WATER_CMD_INIT, 9},
                {WATER_CMD_SHORT_PREMELT, 0, invalidValue, 0, marked},
                {WATER_CMD_PREMELT, 0, invalidValue, 0, invalidFraction},
                {WATER_CMD_GRID, 0, 0, 0, grid},
                {WATER_CMD_STEP, 2},
                {WATER_CMD_MEASURE},
                {WATER_CMD_PREMELT, 0, 0, 0, marked},
                {WATER_CMD_FRACTION, 0, invalidOperation},
                {WATER_CMD_STEP, 1},
                {WATER_CMD_SAVE_GRID, 0, 0, WATER_CELLS},
                {WATER_CMD_MEASURE},
                {WATER_CMD_SAVE_PARTICLES, 0, 0, stateWords},
                {WATER_CMD_SAVE_ORDER, 0, 0, orderWords},
                {WATER_CMD_FRACTION, 0, 0, WATER_CELLS},
                {WATER_CMD_DISPOSE}},
               snapshots, 600));
  ASSERT_EQ(snapshots.size(), 4u);
  EXPECT_EQ(snapshots[0], std::vector<float>(grid.begin(), grid.end()));
  const auto counts = CountLiquid(snapshots[1], snapshots[2]);
  std::vector<double> hotFractions;
  for (size_t cell = 0; cell < WATER_CELLS; ++cell) {
    EXPECT_EQ(snapshots[3][cell], counts.Fraction(cell));
    if (hot(cell) && counts.population[cell] >= 10)
      hotFractions.push_back(snapshots[3][cell]);
  }
  ASSERT_FALSE(hotFractions.empty());
  EXPECT_GT(counts.Share(hot), 0.5);
  EXPECT_GT(Percentile(hotFractions, 0.5), 500.0);
  const auto hotCellsOver300 =
      std::count_if(hotFractions.begin(), hotFractions.end(),
                    [](double value) { return value > 300; });
  EXPECT_GT(double(hotCellsOver300) / hotFractions.size(), 0.95);
  EXPECT_LT(counts.Share(cold), 0.2);
  double totalOrder = 0.0;
  size_t coldParticles = 0;
  for (size_t index = 0; index < WATER_PARTICLES; ++index) {
    if (cold(Cell(&snapshots[1][index * WATER_PARTICLE_WORDS]))) {
      totalOrder += snapshots[2][index * WATER_MEASURED_ORDER_WORDS];
      ++coldParticles;
    }
  }
  ASSERT_NE(coldParticles, 0u);
  EXPECT_GT(totalOrder / coldParticles, 0.85);
}

class LongWaterMdTest : public WaterMdTest {
  void SetUp() override {
    const char *enable = std::getenv("UDONCL_RUN_WATER_MD_LONG");
    if (!enable || std::string(enable) != "1")
      GTEST_SKIP() << "Set UDONCL_RUN_WATER_MD_LONG=1 to run long simulations.";
    WaterMdTest::SetUp();
  }
};

TEST_F(LongWaterMdTest, IceHoldsAndOnlyTheHeatedCornerMelts) {
  constexpr int blocks = 6;
  constexpr int stepsPerBlock = 2500;
  const auto hot = [](size_t cell) {
    const auto x = cell % WATER_GRID;
    const auto y = cell / WATER_GRID % WATER_GRID;
    const auto z = cell / (WATER_GRID * WATER_GRID);
    return x >= 2 && x <= 3 && z >= 1 && z <= 2 && y <= 1;
  };
  const auto far = [](size_t cell) {
    return cell % WATER_GRID >= 6 || cell / (WATER_GRID * WATER_GRID) >= 5;
  };
  std::vector<int32_t> grid(WATER_CELLS, 2000);
  for (size_t cell = 0; cell < grid.size(); ++cell)
    if (hot(cell))
      grid[cell] = 4500;
  std::vector<Call> calls;
  for (bool heated : {false, true}) {
    calls.push_back({WATER_CMD_INIT, 1});
    if (heated)
      calls.push_back({WATER_CMD_GRID, 0, 0, 0, grid});
    for (int block = 0; block < blocks; ++block) {
      calls.push_back({WATER_CMD_STEP, stepsPerBlock});
      MeasureWater(calls);
    }
    calls.push_back({WATER_CMD_DISPOSE});
  }
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(RunWater(calls, snapshots, 7200));
  ASSERT_EQ(snapshots.size(), 4u * blocks);
  std::vector<double> resting;
  for (int block = 0; block < blocks; ++block) {
    SCOPED_TRACE(block);
    resting.push_back(
        CountLiquid(snapshots[2 * block], snapshots[2 * block + 1])
            .Share([](size_t) { return true; }));
    EXPECT_LT(resting.back(), 0.10);
    const auto heated = CountLiquid(snapshots[2 * (blocks + block)],
                                    snapshots[2 * (blocks + block) + 1]);
    if (block > 0)
      EXPECT_GT(heated.Share(hot), 0.45);
    EXPECT_LT(heated.Share(far), 0.12);
  }
  EXPECT_LT(resting.back() - resting.front(), 0.03);
}

TEST_F(LongWaterMdTest, LiquidSpreadsAndSlumpsOnTheFloor) {
  constexpr int blocks = 4;
  constexpr int stepsPerBlock = 500;
  std::vector<Call> calls{{WATER_CMD_INIT, 1}};
  MeasureWater(calls);
  calls.push_back(
      {WATER_CMD_GRID, 0, 0, 0, std::vector<int32_t>(WATER_CELLS, 4500)});
  calls.push_back({WATER_CMD_STEP, 500});
  MeasureWater(calls);
  calls.push_back(
      {WATER_CMD_GRID, 0, 0, 0, std::vector<int32_t>(WATER_CELLS, 3000)});
  for (int block = 0; block < blocks; ++block) {
    calls.push_back({WATER_CMD_STEP, stepsPerBlock});
    MeasureWater(calls);
  }
  calls.push_back({WATER_CMD_DISPOSE});
  std::vector<std::vector<float>> snapshots;
  ASSERT_NO_FATAL_FAILURE(RunWater(calls, snapshots, 1800));
  ASSERT_EQ(snapshots.size(), 2u * (blocks + 2));
  struct Shape {
    double top, meanHeight, area, widthX, widthZ, kelvin;
    size_t vapor;
  };
  std::vector<Shape> shapes;
  for (size_t index = 0; index < snapshots.size(); index += 2) {
    const auto &state = snapshots[index];
    const auto &order = snapshots[index + 1];
    ASSERT_NO_FATAL_FAILURE(CheckParticles(state));
    std::vector<double> heights, floorX, floorZ;
    std::set<std::pair<int, int>> floorBins;
    double squaredVelocity = 0.0;
    for (size_t particle = 0; particle < WATER_PARTICLES; ++particle) {
      const auto *row = &state[particle * WATER_PARTICLE_WORDS];
      for (size_t axis = 4; axis < 7; ++axis)
        squaredVelocity += double(row[axis]) * row[axis];
      if (order[particle * WATER_MEASURED_ORDER_WORDS + 1] < 1)
        continue;
      heights.push_back(row[1]);
      if (row[1] < 5.0) {
        floorX.push_back(row[0]);
        floorZ.push_back(row[2]);
        floorBins.emplace(int(std::floor((row[0] - 0.5 * WATER_BOX_X) / 4.0)),
                          int(std::floor((row[2] - 0.5 * WATER_BOX_Z) / 4.0)));
      }
    }
    ASSERT_FALSE(heights.empty());
    ASSERT_FALSE(floorX.empty());
    shapes.push_back({
        Percentile(heights, 0.98),
        std::accumulate(heights.begin(), heights.end(), 0.0) / heights.size(),
        16.0 * floorBins.size(),
        Percentile(floorX, 0.98) - Percentile(floorX, 0.02),
        Percentile(floorZ, 0.98) - Percentile(floorZ, 0.02),
        WATER_MASS * squaredVelocity /
            (3.0 * WATER_PARTICLES * WATER_KCAL * WATER_KB),
        WATER_PARTICLES - heights.size(),
    });
  }
  const auto &ice = shapes[0];
  const auto &melted = shapes[1];
  const auto &early = shapes[2];
  const auto &settled = shapes.back();
  EXPECT_GE(melted.top - settled.top, 5.5);
  EXPECT_GE(melted.meanHeight - settled.meanHeight, 5.0);
  EXPECT_GE(early.area, 1.35 * ice.area);
  EXPECT_GE(settled.area, 1.75 * ice.area);
  EXPECT_GE(settled.widthX - ice.widthX, 10.0);
  EXPECT_GE(settled.widthZ - ice.widthZ, 10.0);
  EXPECT_NEAR((shapes[shapes.size() - 2].kelvin + settled.kelvin) / 2.0, 300.0,
              15.0);
  for (size_t index = 1; index < shapes.size(); ++index)
    EXPECT_LT(shapes[index].vapor, 20u);
}

} // namespace
} // namespace udoncl::testing
