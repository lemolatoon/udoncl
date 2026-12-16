#include "DeviceTest.h"
#include "VRC/Runtime/OpenCL/Backend.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

extern "C" int run_opencl_runtime_tests(const char *, const char *,
                                        void (*)(float *, float));

namespace udoncl::testing {
namespace {

class OpenCLRuntimeTest : public DeviceTest {};

TEST_F(OpenCLRuntimeTest, ChecksPublicStatusesTransfersAndObjectLifetimes) {
  const auto fixture =
      sourceDirectory() / "tests/infrastructure/fixtures/opencl-host";
  const auto source = fixture / "device.cl";
  const auto object = outputDirectory() / "square.bc";
  const auto compile = CompileDeviceOpenCL(source, object);
  ASSERT_EQ(compile.exitCode, 0) << compile;
  const auto artifact = outputDirectory() / "artifact";
  const auto emit =
      Run(compiler(),
          {"--emit-native-device-bundle", (fixture / "device.json").string(),
           "--device-llvm", object.string(), "-o", artifact.string()});
  ASSERT_EQ(emit.exitCode, 0) << emit;
  const auto shaders = PrepareNativeShaders(artifact);
  ASSERT_EQ(shaders.exitCode, 0) << shaders;
  auto fragment = artifact / "kernels/kernel_7.hlsl";
  std::string vertex;
#ifndef _WIN32
  fragment.replace_extension(".spv");
  vertex = (artifact / "fullscreen.spv").string();
  if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
    ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
    ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
  }
#endif
  std::ifstream input(source, std::ios::binary);
  ASSERT_TRUE(input);
  const std::string program((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
  native_opencl::Session session(
      {7, "_VRC_Arg1", 4, 1, 1, "rgba8_unorm", false, false}, program, "square",
      fragment.string(), vertex);
  const int line =
      run_opencl_runtime_tests(program.c_str(), "square",
                               [](float *result, float x) { *result = x * x; });
  EXPECT_EQ(line, 0) << "OpenCL API contract failed at opencl.c:" << line;
  EXPECT_EQ(udoncl_cl_live_objects(), 0u);
}

} // namespace
} // namespace udoncl::testing
