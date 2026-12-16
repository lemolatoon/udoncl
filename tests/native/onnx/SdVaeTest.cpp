#include "OnnxDeviceTest.h"
#include "OnnxReference.h"
#include "Tensor.h"

#include <array>
#include <cstdlib>
#include <string_view>

namespace udoncl::testing {
namespace {

class SdVaeTest : public OnnxDeviceTest {};

TEST_F(SdVaeTest, DecodesTheFullPinnedImage) {
  const char *run = std::getenv("UDONCL_RUN_SD_VAE_NATIVE");
  if (!run || std::string_view(run) != "1")
    GTEST_SKIP() << "Set UDONCL_RUN_SD_VAE_NATIVE=1 to run the pinned VAE.";

  const auto source = sourceDirectory();
  const auto example = source / "examples/sd";
  const auto fixtures = source / "tests/native/onnx";
  const auto output = outputDirectory();
  auto result = Run(
      python(), {(source / "scripts/fetch_sd15_vae.py").string(), "--offline"});
  ASSERT_EQ(result.exitCode, 0) << result;
  const auto tail = result.output.find_last_not_of("\r\n");
  ASSERT_NE(tail, std::string::npos) << result;
  const auto weights = result.output.substr(0, tail + 1);
  const auto model = output / "sd_vae_decoder.onnx";
  const auto latent = output / "sd_latent.bin";
  result = Run(python(),
               {(example / "generate_vae_onnx.py").string(), weights, "-o",
                model.string(), "--latent-side", "64", "--weight-type", "int8",
                "--latent-header", (output / "sd_latent.h").string(),
                "--latent-raw", latent.string()},
               300);
  ASSERT_EQ(result.exitCode, 0) << result;

  constexpr std::array<int64_t, 4> inputShape{1, 4, 64, 64};
  const std::vector<size_t> imageShape{1, 3, 512, 512};
  auto values = Tensor<float>::Read(latent, {1, 4, 64, 64}).values();
  const std::array inputs{
      OnnxInput{"latent", inputShape, std::span<float>(values)}};
  const auto reference = runOnnxReference(model, inputs);
  ASSERT_EQ(reference.size(), 1u);
  EXPECT_EQ(reference[0].name, "sample");
  EXPECT_EQ(reference[0].shape, (std::vector<int64_t>{1, 3, 512, 512}));
  const auto *image = std::get_if<std::vector<float>>(&reference[0].data);
  ASSERT_NE(image, nullptr);
  const Tensor<float> expected(imageShape, *image);
  ASSERT_NO_FATAL_FAILURE(RunOnnxModels(
      {{"vae", model}}, fixtures / "sd_vae_host.c",
      {source / "libraries/udondnn/device/large_convolution.cl",
       source / "libraries/udondnn/device/large_pointwise.cl",
       source / "libraries/udonblas/device/arena_sgemm.cl"},
      {"-I", output.string(), "-DSD_LATENT_SIDE=64", "-DSD_IMAGE_SIDE=512"}, 1,
      expected.values().size(), {}, 1800, fixtures / "sd_vae_main.c"));

  const auto sync = Tensor<float>::Read(output / "sync-output.f32", imageShape);
  const auto async =
      Tensor<float>::Read(output / "async-output.f32", imageShape);
  EXPECT_TRUE(ExpectNear(sync, expected, 0.005, 0.005));
  EXPECT_TRUE(ExpectNear(async, expected, 0.005, 0.005));
  EXPECT_TRUE(ExpectBitwiseEqual(sync, async));
}

} // namespace
} // namespace udoncl::testing
