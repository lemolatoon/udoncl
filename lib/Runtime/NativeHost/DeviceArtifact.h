#ifndef VRC_RUNTIME_NATIVEHOST_DEVICEARTIFACT_H
#define VRC_RUNTIME_NATIVEHOST_DEVICEARTIFACT_H

#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <filesystem>
#include <optional>
#include <vector>

namespace vrc::native_host {

struct KernelArgument {
  enum Kind { Input, Output, Scalar } kind;
  uint32_t requiredBytes;
  bool usesGuardedPrefix = false;
};

struct DeviceKernel {
  native_opencl::GatherBinding gather;
  bool isGather;
  std::vector<KernelArgument> args;
  std::optional<uint32_t> guardedCountArgument;
};

struct StaticTensor {
  uint32_t token;
  uint32_t bytes;
  std::vector<uint32_t> words;
};

struct DeviceArtifact {
  std::string mode;
  std::string vertex;
  std::vector<DeviceKernel> kernels;
  std::vector<StaticTensor> tensors;
};

DeviceArtifact readDeviceArtifact(const std::filesystem::path &directory);

} // namespace vrc::native_host

#endif
