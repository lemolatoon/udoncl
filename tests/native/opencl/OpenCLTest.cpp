#include "DeviceTest.h"
#include "Tensor.h"

#include <cstring>
#include <filesystem>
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
             const fs::path &hostSource = {},
             const fs::path &deviceSource = {}) {
    const auto output = outputDirectory();
    const auto existing = sourceDirectory() / "tests/build/opencl_user_kernel";
    const auto host = output / "host.bc";
    const auto device = output / "device.bc";
    const auto plan = output / "plan.json";
    const auto capacity = output / "capacity.h";
    const auto headers = output / "user-kernels";
    ASSERT_NO_FATAL_FAILURE(CompileHost(
        hostSource.empty() ? existing / "host.c" : hostSource, host));
    auto result =
        Run(clang(),
            {"-target", "spir-unknown-unknown", "-x", "cl", "-cl-std=CL1.2",
             "-cl-kernel-arg-info", "-O0", "-Xclang", "-disable-O0-optnone",
             "-fomit-frame-pointer", "-ffp-contract=off", "-emit-llvm", "-c",
             (deviceSource.empty() ? existing / "kernels.cl" : deviceSource)
                 .u8string(),
             "-o", device.u8string()});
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

} // namespace
} // namespace udoncl::testing
