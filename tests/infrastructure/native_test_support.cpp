#include "DeviceTest.h"
#include "Tensor.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>

namespace udoncl::testing {
namespace {

namespace fs = std::filesystem;

class DeviceTestFixtureTest : public DeviceTest {};

TEST_F(DeviceTestFixtureTest, RetainsProcessOutputsInCaseDirectory) {
  EXPECT_EQ(outputDirectory(), fs::canonical(buildDirectory()) / "test-output" /
                                   "DeviceTestFixtureTest" /
                                   "RetainsProcessOutputsInCaseDirectory");
  const fs::path marker = outputDirectory() / "marker.out";
  EXPECT_FALSE(fs::exists(marker));
  std::ofstream(marker).put('x');

  const ProcessResult result = Run(
      python(), {"-c",
                 "import sys; "
                 "sys.stdout.buffer.write(sys.argv[1].encode() + b'\\n'); "
                 "sys.stderr.buffer.write(b'error received\\n'); sys.exit(7)",
                 "argument with spaces"});
  EXPECT_EQ(result.exitCode, 7) << result;
  EXPECT_EQ(result.output, "argument with spaces\n");
  EXPECT_EQ(result.error, "error received\n");
  EXPECT_TRUE(result.launchError.empty());
  EXPECT_TRUE(fs::is_regular_file(outputDirectory() / "process-1.stdout.log"));
  EXPECT_TRUE(fs::is_regular_file(outputDirectory() / "process-1.stderr.log"));
}

TEST_F(DeviceTestFixtureTest, ExposesReproducibleCaseSeed) {
  std::mt19937_64 expectation(seed());
  EXPECT_EQ(random()(), expectation());
  EXPECT_EQ(random()(), expectation());
}

TEST_F(DeviceTestFixtureTest, OverridesEnvironmentOnlyInChild) {
  const std::vector<std::string> command = {
      "-c", "import os, sys; sys.stdout.write("
            "os.environ.get('UDONCL_NATIVE_CHILD_TEST', 'undefined'))"};
  const auto before = Run(python(), command);
  const auto overridden = Run(python(), command, 180,
                              {"UDONCL_NATIVE_CHILD_TEST=value with spaces"});
  const auto after = Run(python(), command);
  ASSERT_EQ(before.exitCode, 0) << before;
  ASSERT_EQ(overridden.exitCode, 0) << overridden;
  ASSERT_EQ(after.exitCode, 0) << after;
  EXPECT_EQ(overridden.output, "value with spaces");
  EXPECT_EQ(before.output, after.output);
}

class TensorTest : public DeviceTest {};

TEST_F(TensorTest, RoundTripsTypedFilesAndRejectsTrailingBytes) {
  const Tensor<int32_t> written({2, 2}, {3, -4, 5, 1});
  const fs::path path = outputDirectory() / "int32 tensor.bin";
  written.Write(path);
  EXPECT_TRUE(ExpectExact(Tensor<int32_t>::Read(path, {2, 2}), written));

  std::ofstream(path, std::ios::binary | std::ios::app).put('x');
  EXPECT_THROW(Tensor<int32_t>::Read(path, {2, 2}), std::runtime_error);
}

TEST_F(TensorTest, ChecksShapeAndFloatingPointContracts) {
  EXPECT_THROW((Tensor<float>({2, 3}, {1})), std::invalid_argument);
  EXPECT_THROW(
      (Tensor<float>({std::numeric_limits<std::size_t>::max(), 6}, {})),
      std::length_error);
  EXPECT_TRUE(ExpectExact(Tensor<int>({}, {2}), Tensor<int>({}, {2})));
  EXPECT_TRUE(ExpectExact(Tensor<int>({0, 3}, {}), Tensor<int>({0, 3}, {})));
  const Tensor<float> actual({2}, {3.01f, 0.001f});
  const Tensor<float> reference({2}, {3.0f, 0.0f});
  EXPECT_TRUE(ExpectNear(actual, reference, 0.002, 0.004));
  const ::testing::AssertionResult failure =
      ExpectNear(actual, reference, 0.002, 0.0);
  EXPECT_FALSE(failure);
  EXPECT_NE(std::string(failure.message()).find("Shape [2], index 0"),
            std::string::npos);
  EXPECT_NE(std::string(failure.message()).find("maximum error"),
            std::string::npos);

  const Tensor<float> positiveZero({1}, {0.0f});
  const Tensor<float> negativeZero({1}, {-0.0f});
  EXPECT_TRUE(ExpectExact(positiveZero, negativeZero));
  EXPECT_FALSE(ExpectBitwiseEqual(positiveZero, negativeZero));
  EXPECT_FALSE(
      ExpectNear(Tensor<float>({1}, {INFINITY}), positiveZero, 0.0, 0.0));
  EXPECT_FALSE(ExpectNear(Tensor<float>({1}, {NAN}), positiveZero, 0.0, 0.0));
}

} // namespace
} // namespace udoncl::testing
