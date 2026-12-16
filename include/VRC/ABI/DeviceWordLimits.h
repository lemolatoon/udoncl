#ifndef VRC_ABI_DEVICEWORDLIMITS_H
#define VRC_ABI_DEVICEWORDLIMITS_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>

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

struct ConcatPartition {
  enum class Side { Left, Right };
  uint32_t innerArgument;
  uint32_t leftArgument;
  uint32_t rightArgument;
  Side side;

  std::optional<uint64_t> words(uint64_t active, uint32_t inner, uint32_t left,
                                uint32_t right) const {
    if (!inner || !left || !right)
      return std::nullopt;
    const uint64_t leftBlock = uint64_t(inner) * left;
    const uint64_t rightBlock = uint64_t(inner) * right;
    if (leftBlock > UINT64_MAX - rightBlock)
      return std::nullopt;
    const uint64_t group = leftBlock + rightBlock;
    const uint64_t tail = active % group;
    const uint64_t fullGroups = active / group;
    if (side == Side::Left)
      return fullGroups * leftBlock + std::min(tail, leftBlock);
    return fullGroups * rightBlock + (tail > leftBlock ? tail - leftBlock : 0);
  }
};

struct SliceInput {
  uint32_t rankArgument;
  uint32_t sourceShapeArgument;
  uint32_t destinationShapeArgument;
  uint32_t startsArgument;
  uint32_t stepsArgument;

  using PackedDimensions = std::array<uint32_t, 3>;

  static std::optional<uint64_t> words(uint64_t active, uint32_t rank,
                                       PackedDimensions source,
                                       PackedDimensions destination,
                                       PackedDimensions starts,
                                       PackedDimensions steps) {
    if (!rank || rank > 5)
      return std::nullopt;
    const auto dimension = [](const PackedDimensions &shape, uint32_t axis) {
      return (shape[axis / 2] >> (16 * (axis % 2))) & 0xffffu;
    };
    uint64_t sourceStride = 1, destinationWords = 1, lastIndex = 0;
    for (uint32_t axis = rank; axis-- > 0;) {
      const uint64_t sourceExtent = dimension(source, axis);
      const uint64_t destinationExtent = dimension(destination, axis);
      const uint64_t step = dimension(steps, axis);
      if (!destinationExtent || !step ||
          destinationWords > active / destinationExtent)
        return std::nullopt;
      const uint64_t lastCoordinate =
          dimension(starts, axis) + (destinationExtent - 1) * step;
      if (lastCoordinate >= sourceExtent ||
          sourceStride > UINT64_MAX / sourceExtent)
        return std::nullopt;
      lastIndex += lastCoordinate * sourceStride;
      sourceStride *= sourceExtent;
      destinationWords *= destinationExtent;
    }
    if (destinationWords != active)
      return std::nullopt;
    return lastIndex + 1;
  }
};

struct BroadcastInput {
  uint32_t ranksArgument;
  uint32_t sourceRankShift;
  uint32_t outputRankShift;
  uint32_t sourceShapeArgument;
  uint32_t outputShapeArgument;
  // Expand takes separate ranks and packs up to five dimensions. The
  // elementwise kernels encode both ranks together and have four dimensions.
  std::optional<uint32_t> outputRankArgument = std::nullopt;

  using PackedDimensions = std::array<uint32_t, 3>;

  unsigned shapeWords() const { return outputRankArgument ? 3 : 2; }

  bool validRankFields() const {
    if (outputRankArgument)
      return !sourceRankShift && !outputRankShift &&
             *outputRankArgument != ranksArgument;
    return sourceRankShift < outputRankShift && outputRankShift <= 9 &&
           sourceRankShift % 3 == 0 && outputRankShift % 3 == 0;
  }

  std::optional<uint64_t> words(uint64_t active, uint32_t sourceRanks,
                                uint32_t outputRanks, PackedDimensions source,
                                PackedDimensions output) const {
    if (!validRankFields())
      return std::nullopt;
    const uint32_t sourceRank = outputRankArgument
                                    ? sourceRanks
                                    : (sourceRanks >> sourceRankShift) & 7u;
    const uint32_t outputRank = outputRankArgument
                                    ? outputRanks
                                    : (outputRanks >> outputRankShift) & 7u;
    if (sourceRank > outputRank || outputRank > (outputRankArgument ? 5u : 4u))
      return std::nullopt;
    const auto dimension = [](const PackedDimensions &shape, uint32_t axis) {
      return (shape[axis / 2] >> (16 * (axis % 2))) & 0xffffu;
    };
    uint64_t inputWords = 1, outputWords = 1;
    const uint32_t rankOffset = outputRank - sourceRank;
    for (uint32_t axis = 0; axis < outputRank; ++axis) {
      const auto extent = dimension(output, axis);
      if (!extent || outputWords > active / extent)
        return std::nullopt;
      outputWords *= extent;
      if (axis >= rankOffset) {
        const auto inputExtent = dimension(source, axis - rankOffset);
        if (inputExtent != 1 && inputExtent != extent)
          return std::nullopt;
        inputWords *= inputExtent;
      }
    }
    if (outputWords != active)
      return std::nullopt;
    // Each source extent is one or the corresponding output's extent.
    return inputWords;
  }
};

} // namespace vrc

#endif
