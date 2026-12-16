#ifndef UDONCL_TESTS_NATIVE_DEVICETEST_H
#define UDONCL_TESTS_NATIVE_DEVICETEST_H

#include "gtest/gtest.h"

#include <cstdint>
#include <filesystem>
#include <ostream>
#include <random>
#include <string>
#include <vector>

namespace udoncl::testing {

struct ProcessResult {
  int exitCode;
  std::string command;
  std::string output;
  std::string error;
  std::string launchError;
};

std::ostream &operator<<(std::ostream &stream, const ProcessResult &result);

class DeviceTest : public ::testing::Test {
protected:
  void SetUp() override;

  static std::filesystem::path sourceDirectory();
  static std::filesystem::path buildDirectory();
  static std::filesystem::path compiler();
  static std::filesystem::path optimizer();
  static std::filesystem::path translator();
  static std::filesystem::path onnxFrontend();
  static std::filesystem::path clang();
  static std::filesystem::path llvmLink();
  static std::filesystem::path python();

  const std::filesystem::path &outputDirectory() const { return outputPath; }
  uint64_t seed() const { return inputSeed; }
  std::mt19937_64 &random() { return generator; }

  ProcessResult Run(const std::filesystem::path &executable,
                    const std::vector<std::string> &arguments,
                    unsigned timeoutSeconds = 180,
                    const std::vector<std::string> &environment = {});
  ProcessResult CompileDeviceOpenCL(const std::filesystem::path &source,
                                    const std::filesystem::path &object);
  ProcessResult
  PrepareNativeShaders(const std::filesystem::path &artifactDirectory);
  static std::filesystem::path SoftwareVulkanIcd();
  ProcessResult LinkNativeHost(const std::filesystem::path &artifactDirectory,
                               const std::filesystem::path &mainSource,
                               const std::filesystem::path &executable,
                               bool asyncRuntime = false);
  ProcessResult RunNativeHost(const std::filesystem::path &executable,
                              const std::vector<std::string> &args,
                              unsigned timeoutSeconds = 180,
                              std::vector<std::string> environment = {});

private:
  std::filesystem::path outputPath;
  uint64_t inputSeed = 0;
  std::mt19937_64 generator;
  unsigned processNumber = 0;
};

} // namespace udoncl::testing

#endif
