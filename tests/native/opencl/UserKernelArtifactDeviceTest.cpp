#include "DeviceTest.h"
#include "Tensor.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace udoncl::testing {
namespace {

class UserKernelArtifactDeviceTest : public DeviceTest {
protected:
  static constexpr size_t words = 32;
  static constexpr int32_t activeWords = 19;
  static constexpr float alpha = -1.75f;
  static constexpr float factor = 0.625f;

  using Buffer = std::array<float, words>;

  void SetUp() override {
    DeviceTest::SetUp();
    if (HasFatalFailure())
      return;
    for (size_t index = 0; index < words; ++index) {
      x[index] = 0.37f * static_cast<float>(index) - 3.1f;
      y[index] = 1.5f - 0.11f * static_cast<float>(index);
    }
  }

  Buffer SaxpyReference(bool preserveTail) {
    Buffer result{};
    for (size_t index = 0; index < words; ++index) {
      volatile float product = alpha * x[index];
      volatile float sum = product + y[index];
      result[index] = index < activeWords ? sum : (preserveTail ? y[index] : 0);
    }
    return result;
  }

  void Draw(native_opencl::Session &session, uint32_t id,
            const std::vector<const Buffer *> &inputs, const void *scalars,
            size_t scalarBytes, Buffer &output) {
    std::vector<const unsigned char *> bytes;
    for (const Buffer *input : inputs)
      bytes.push_back(reinterpret_cast<const unsigned char *>(input->data()));
    output.fill(-1.0f);
    ASSERT_TRUE(session.drawGather(
        id, bytes.data(), bytes.size(), words * sizeof(float),
        static_cast<const unsigned char *>(scalars), scalarBytes,
        reinterpret_cast<unsigned char *>(output.data())));
  }

  struct Kernel {
    const char *name;
    uint32_t id, scalars, inputs;
  };

  void Load(const std::string &exampleDirectory, const std::string &target,
            const std::vector<Kernel> &kernels,
            std::unique_ptr<native_opencl::Session> &session) {
    const auto source =
        buildDirectory() / "tests/opencl-user-kernel-artifacts" /
        exampleDirectory / "udoncl" / target / "artifact/kernels";
    const auto artifact = outputDirectory() / "shaders";
    std::filesystem::create_directories(artifact / "kernels");
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto &kernel : kernels) {
      const auto name = "kernel_" + std::to_string(kernel.id) + ".hlsl";
      auto fragment = artifact / "kernels" / name;
      ASSERT_TRUE(std::filesystem::exists(source / name)) << source / name;
      std::filesystem::copy_file(source / name, fragment);
#ifndef _WIN32
      fragment.replace_extension(".spv");
#endif
      bindings.push_back({kernel.id, words, kernel.scalars, kernel.name,
                          fragment.string(), words, 1, kernel.inputs});
    }
    const auto result = PrepareNativeShaders(artifact);
    ASSERT_EQ(result.exitCode, 0) << result;
    std::string vertex;
#ifndef _WIN32
    vertex = (artifact / "fullscreen.spv").string();
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
#endif
    session = std::make_unique<native_opencl::Session>("", bindings, vertex);
  }

  void CheckBits(const Buffer &actual, const Buffer &expected) {
    EXPECT_TRUE(ExpectBitwiseEqual(
        Tensor<float>({words},
                      std::vector<float>(actual.begin(), actual.end())),
        Tensor<float>({words},
                      std::vector<float>(expected.begin(), expected.end()))));
  }

  void CheckTwoStages(const std::string &target, uint32_t saxpyId,
                      uint32_t scaleId, const char *scaleName) {
    std::unique_ptr<native_opencl::Session> session;
    ASSERT_NO_FATAL_FAILURE(Load(
        target, target,
        {{"user_saxpy", saxpyId, 2, 2}, {scaleName, scaleId, 1, 1}}, session));
    Buffer intermediate, output;
    ASSERT_NO_FATAL_FAILURE(
        Draw(*session, saxpyId, {&x, &y}, &saxpy, sizeof(saxpy), intermediate));
    ASSERT_NO_FATAL_FAILURE(Draw(*session, scaleId, {&intermediate}, &factor,
                                 sizeof(factor), output));
    auto expected = SaxpyReference(false);
    CheckBits(intermediate, expected);
    for (auto &value : expected)
      value *= factor;
    CheckBits(output, expected);
  }

  Buffer x, y;
  struct {
    int32_t count;
    float scale;
  } saxpy{activeWords, alpha};
};

TEST_F(UserKernelArtifactDeviceTest, SamplesSaxpyPreservesTheTail) {
  std::unique_ptr<native_opencl::Session> session;
  ASSERT_NO_FATAL_FAILURE(
      Load("saxpy", "saxpy-unity-library", {{"saxpy", 1024, 2, 2}}, session));
  Buffer output;
  ASSERT_NO_FATAL_FAILURE(
      Draw(*session, 1024, {&x, &y}, &saxpy, sizeof(saxpy), output));
  CheckBits(output, SaxpyReference(true));
}

TEST_F(UserKernelArtifactDeviceTest, OpenCLKernelsComposeWithinThePackage) {
  CheckTwoStages("opencl-user-kernel", 1024, 1025, "user_scale");
}

TEST_F(UserKernelArtifactDeviceTest,
       OpenCLAndGpuMlirKernelsComposeWithinThePackage) {
  CheckTwoStages("opencl-user-kernel-mixed", 1025, 1024, "mlir_scale");
}

} // namespace
} // namespace udoncl::testing
