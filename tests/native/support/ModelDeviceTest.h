#ifndef UDONCL_TESTS_NATIVE_MODELDEVICETEST_H
#define UDONCL_TESTS_NATIVE_MODELDEVICETEST_H

#include "DeviceTest.h"

namespace udoncl::testing {

class ModelDeviceTest : public DeviceTest {
protected:
  void CompileHost(const std::filesystem::path &source,
                   const std::filesystem::path &object,
                   const std::vector<std::string> &options = {});

  // Every variant starts with a fresh Native process and the same input files.
  void RunNativeModes(const std::filesystem::path &host,
                      const std::vector<std::string> &planOptions,
                      const std::vector<std::string> &artifactOptions,
                      const std::vector<std::string> &runtimeOptions, int count,
                      size_t outputWords,
                      const std::vector<std::filesystem::path> &inputFiles,
                      unsigned runtimeTimeout = 240,
                      const std::filesystem::path &mainSource = {},
                      const std::filesystem::path &workingDirectory = {});
};

} // namespace udoncl::testing

#endif
