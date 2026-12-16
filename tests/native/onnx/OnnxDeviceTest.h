#ifndef UDONCL_TESTS_NATIVE_ONNXDEVICETEST_H
#define UDONCL_TESTS_NATIVE_ONNXDEVICETEST_H

#include "ModelDeviceTest.h"

namespace udoncl::testing {

struct OnnxModel {
  std::string name;
  std::filesystem::path path;
  std::vector<std::string> frontendOptions = {};
};

class OnnxDeviceTest : public ModelDeviceTest {
protected:
  void RunOnnxModels(const std::vector<OnnxModel> &models,
                     const std::filesystem::path &hostSource,
                     const std::vector<std::filesystem::path> &deviceSources,
                     const std::vector<std::string> &applicationOptions,
                     int count, size_t outputWords,
                     const std::vector<std::filesystem::path> &inputFiles,
                     unsigned runtimeTimeout = 240,
                     const std::filesystem::path &mainSource = {},
                     const std::filesystem::path &workingDirectory = {});
};

} // namespace udoncl::testing

#endif
