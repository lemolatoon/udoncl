#include "DeviceCases.h"
#include "DeviceTest.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "udondnn_device_source.h"

#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

namespace udoncl::testing {
namespace {

namespace cases = udondnn::device_cases;

class DnnDeviceTest : public DeviceTest {
protected:
  void SetUp() override {
    DeviceTest::SetUp();
    if (::testing::Test::HasFatalFailure())
      return;
    struct Kernel {
      const char *source;
      const char *name;
      unsigned id, width, height, scalars;
      unsigned inputs = 1;
      const char *geometry = "";
    };
    constexpr char reduceBounds[] =
        R"(,"argument_bounds":[{"index":2,"min":1,"max":16384},{"index":3,"min":1,"max":4096}])";
    constexpr char finalizeBounds[] =
        R"(,"input_words":[16384,16384,4096],"argument_bounds":[{"index":4,"min":1,"max":16384},{"index":5,"min":1,"max":4096},{"index":7,"min":1,"max":1}])";
    const Kernel kernels[] = {
        {"udondnn/device/convolution.cl", "udondnn_convolution_forward", 200,
         2048, 1, 7},
        {"udondnn/device/activation.cl", "udondnn_activation_forward", 201,
         2048, 1, 6},
        {"udondnn/device/pooling.cl", "udondnn_pooling_forward", 202, 2048, 1,
         7},
        {"udondnn/device/softmax.cl", "udondnn_softmax_forward", 203, 2048, 1,
         5},
        {"udondnn/device/batchnorm.cl", "udondnn_batchnorm_inference", 204,
         4096, 1, 5},
        {"udondnn/device/op_tensor.cl", "udondnn_op_tensor", 205, 2048, 1, 8},
        {"udonaten/device/rms_norm_small.cl", "udonaten_rms_norm_small", 206,
         2048, 1, 5},
        {"udonaten/device/embedding.cl", "udonaten_embedding", 207, 2048, 1, 6},
        {"udonaten/device/tile.cl", "udonaten_tile", 209, 8192, 1, 9},
        {"udonaten/device/rms_norm.cl", "udonaten_rms_norm_reduce", 210, 8192,
         1, 2},
        {"udonaten/device/rms_norm.cl", "udonaten_rms_norm_finalize", 211, 8192,
         1, 4, 2},
        {"udonaten/device/arena_pointwise.cl", "udonaten_arena_pointwise", 215,
         8192, 2, 4, 2},
        {"udonaten/device/arena_tile.cl", "udonaten_arena_tile", 216, 8192, 2,
         9},
        {"udonaten/device/arena_rms_norm.cl", "udonaten_arena_rms_norm_reduce",
         217, 8192, 2, 2, 1, reduceBounds},
        {"udonaten/device/arena_rms_norm.cl",
         "udonaten_arena_rms_norm_finalize", 218, 8192, 2, 4, 3,
         finalizeBounds},
    };
    const auto artifact = outputDirectory() / "shaders";
    std::filesystem::create_directories(artifact / "kernels");
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto &kernel : kernels) {
      const auto source = sourceDirectory() / "libraries" / kernel.source;
      const auto device = outputDirectory() / (source.stem().string() + ".bc");
      if (!std::filesystem::exists(device)) {
        const auto compile = CompileDeviceOpenCL(source, device);
        ASSERT_EQ(compile.exitCode, 0) << compile;
      }
      const auto config =
          outputDirectory() / (std::string(kernel.name) + ".json");
      const unsigned words = kernel.width * kernel.height;
      std::ofstream(config)
          << R"({"schema_version":1,"profile":"gather-f32","words":)" << words
          << R"(,"kernel":")" << kernel.name << R"(","kernel_id":)" << kernel.id
          << R"(,"global_size":[)" << kernel.width << ',' << kernel.height
          << R"(,1],"local_size":[1,1,1],"global_offset":[0,0,0])"
          << kernel.geometry << '}';
      const auto bundle = outputDirectory() / kernel.name;
      const auto emit =
          Run(compiler(),
              {"--emit-native-device-bundle", config.string(), "--device-llvm",
               device.string(), "-o", bundle.string()});
      ASSERT_EQ(emit.exitCode, 0) << emit;
      const auto shader =
          "kernels/kernel_" + std::to_string(kernel.id) + ".hlsl";
      auto fragment = artifact / shader;
      std::filesystem::copy_file(bundle / shader, fragment);
#ifndef _WIN32
      fragment.replace_extension(".spv");
#endif
      bindings.push_back({kernel.id, words, kernel.scalars, kernel.name,
                          fragment.string(), kernel.width, kernel.height,
                          kernel.inputs});
    }
    const auto shaders = PrepareNativeShaders(artifact);
    ASSERT_EQ(shaders.exitCode, 0) << shaders;
    std::string vertex;
#ifndef _WIN32
    vertex = (artifact / "fullscreen.spv").string();
    if (const auto icd = SoftwareVulkanIcd(); !icd.empty()) {
      ASSERT_EQ(setenv("VK_DRIVER_FILES", icd.c_str(), 0), 0);
      ASSERT_EQ(setenv("VK_ICD_FILENAMES", icd.c_str(), 0), 0);
    }
#endif
    session = std::make_unique<native_opencl::Session>(UDONDNN_DEVICE_SOURCE,
                                                       bindings, vertex);
    ASSERT_EQ(udondnnCreate(&handle), UDONDNN_STATUS_SUCCESS);
  }

  void TearDown() override {
    if (handle)
      EXPECT_EQ(udondnnDestroy(handle), UDONDNN_STATUS_SUCCESS);
    if (session)
      EXPECT_EQ(udoncl_cl_live_objects(), 0u);
  }

  void ExpectResult(cases::Result actual, int outputs, size_t count,
                    float error) {
    EXPECT_EQ(actual.outputs, outputs);
    EXPECT_EQ(actual.cases, count);
    EXPECT_LE(actual.maximumError, error);
  }

  std::unique_ptr<native_opencl::Session> session;
  udondnnHandle_t handle = 0;
};

TEST_F(DnnDeviceTest, ConvolutionPreservesPaddingDilationAndBeta) {
  ExpectResult(cases::convolution(handle), 171, 5, 0.0f);
}

TEST_F(DnnDeviceTest, ActivationsPreserveNanPolicy) {
  ExpectResult(cases::activation(handle), 512, 8, 0.0005f);
}

TEST_F(DnnDeviceTest, PoolingPreservesPaddingAndNanPolicy) {
  ExpectResult(cases::pooling(handle), 41, 6, 0.0005f);
}

TEST_F(DnnDeviceTest, SoftmaxSupportsChannelInstanceAccurateAndLogModes) {
  ExpectResult(cases::softmax(handle), 80, 6, 0.0005f);
}

TEST_F(DnnDeviceTest, BatchNormalizationPreservesTensorAxesAndBeta) {
  ExpectResult(cases::batchNorm(handle), 68, 4, 0.0005f);
}

TEST_F(DnnDeviceTest, OpTensorBroadcastsAndPreservesNanPolicy) {
  ExpectResult(cases::opTensor(handle), 60, 4, 0.0005f);
}

TEST_F(DnnDeviceTest, ATenPointwiseSupportsScalarAndArenaOperations) {
  ExpectResult(cases::pointwise(handle), 86016, 6, 0.0005f);
}

TEST_F(DnnDeviceTest, ATenRmsNormWithAndWithoutWeights) {
  ExpectResult(cases::rmsNorm(handle), 12304, 3, 0.001f);
}

TEST_F(DnnDeviceTest, ATenEmbeddingChecksIndicesAndPadding) {
  ExpectResult(cases::embedding(handle), 24, 1, 0.0f);
}

TEST_F(DnnDeviceTest, ATenTileBroadcastsAndChecksTheRepeatVector) {
  const auto result = cases::tile(handle);
  ExpectResult(result.regular, 72, 1, 0.0f);
  ExpectResult(result.arena, 4096, 1, 0.0f);
}

TEST_F(DnnDeviceTest, RejectsInvalidDescriptorsAndReturnsReleasedSlots) {
  cases::descriptorCapacity();
  cases::invalidArguments(handle);
}

} // namespace
} // namespace udoncl::testing
