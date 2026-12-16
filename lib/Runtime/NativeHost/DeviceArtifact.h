#ifndef VRC_RUNTIME_NATIVEHOST_DEVICEARTIFACT_H
#define VRC_RUNTIME_NATIVEHOST_DEVICEARTIFACT_H

#include "VRC/ABI/DeviceWordLimits.h"
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <filesystem>
#include <optional>
#include <vector>

namespace vrc::native_host {

struct BufferWordLimit {
  std::vector<uint32_t> factors;
  std::optional<uint32_t> ceilDivisor;
  std::vector<uint32_t> scaleFactors;
  std::vector<PackedU16Factor> packedU16Factors = {};
  std::vector<PackedU16Factor> packedU16Divisors = {};
  std::vector<PackedU16Factor> packedU16ScaleFactors = {};
  std::optional<uint32_t> zeroF32DisablesRead = std::nullopt;
  std::optional<StridedBatch> stridedBatch = std::nullopt;
  std::optional<ConcatPartition> concatPartition = std::nullopt;
  std::optional<SliceInput> sliceInput = std::nullopt;
  std::optional<BroadcastInput> broadcastInput = std::nullopt;
  uint32_t constantDivisor = 1;
  uint32_t constantMultiplier = 1;
  uint32_t finalConstantDivisor = 1;
};

struct PitchedInputBounds {
  uint32_t extentArgument;
  uint32_t pitchArgument;
  uint32_t wordsPerPitch;
};

struct KernelArgument {
  enum Kind { Input, Output, Scalar } kind;
  uint32_t requiredBytes;
  std::optional<BufferWordLimit> wordLimit;
  std::optional<PitchedInputBounds> pitchedBounds = std::nullopt;
};

struct DeviceKernel {
  native_opencl::GatherBinding gather;
  bool isGather;
  std::vector<KernelArgument> args;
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
std::optional<uint32_t>
requiredBufferBytes(const KernelArgument &argument,
                    const std::vector<uint32_t> &packet);

} // namespace vrc::native_host

#endif
