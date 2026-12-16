#ifndef VRC_ABI_DEVICEWORDLIMITS_H
#define VRC_ABI_DEVICEWORDLIMITS_H

#include <cstdint>

namespace vrc {

struct PackedU16Factor {
  enum class Part { Both, Low, High };

  uint32_t argument;
  Part part = Part::Both;

  uint64_t value(uint32_t packed) const {
    const uint32_t low = packed & 0xffffu;
    const uint32_t high = packed >> 16;
    switch (part) {
    case Part::Both:
      return uint64_t(low) * high;
    case Part::Low:
      return low;
    case Part::High:
      return high;
    }
    return 0;
  }
};

struct StridedBatch {
  uint32_t countArgument;
  uint32_t strideArgument;
};

} // namespace vrc

#endif
