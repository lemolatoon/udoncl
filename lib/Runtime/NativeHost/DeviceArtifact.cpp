#include "DeviceArtifact.h"

#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "llvm/Support/JSON.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace vrc::native_host {
namespace {
namespace fs = std::filesystem;
namespace json = llvm::json;

std::string utf8(const fs::path &path) {
  const auto text = path.u8string();
  return {reinterpret_cast<const char *>(text.data()), text.size()};
}

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

uint32_t u32(std::optional<int64_t> value) {
  require(value && *value >= 0 && *value <= UINT32_MAX,
          "Native artifact integer is outside the uint32 range");
  return uint32_t(*value);
}

const json::Object &object(const json::Object *value) {
  require(value != nullptr, "Native artifact needs an object");
  return *value;
}

const json::Array &array(const json::Array *value) {
  require(value != nullptr, "Native artifact needs an array");
  return *value;
}

std::string string(const json::Object &value, llvm::StringRef key) {
  auto result = value.getString(key);
  require(result && !result->empty(),
          "Native artifact is missing the " + key.str() + " string");
  return result->str();
}

fs::path asset(const fs::path &directory, const std::string &name) {
  fs::path relative = fs::u8path(name);
  require(!relative.empty() && !relative.has_root_path(),
          "Native artifact asset has an absolute path");
  const auto path = fs::canonical(directory / relative);
  const auto match = std::mismatch(directory.begin(), directory.end(),
                                   path.begin(), path.end());
  require(match.first == directory.end() && fs::is_regular_file(path),
          "Native artifact asset is outside its directory: " + name);
  return path;
}

DeviceKernel readKernel(const fs::path &directory, const json::Object &value) {
  const auto &args = array(value.getArray("args"));
  const auto &extent = object(value.getObject("target_texture"));
  const auto &descriptor = object(value.getObject("descriptor"));
  const auto &global = array(value.getArray("global_size"));
  const auto &passes = array(value.getArray("passes"));
  require(global.size() == 3 && passes.size() == 1 && args.size() <= 16,
          "Native Device needs one single-output fragment pass");
  const uint32_t output =
      u32(object(passes[0].getAsObject()).getInteger("output_arg"));
  require(output < args.size() &&
              descriptor.getString("byte_order") == "little",
          "Invalid native fragment descriptor");
  const std::string format = string(extent, "format");
  const uint32_t texelWords = format == "rgba8_unorm"    ? 1
                              : format == "rgba32_float" ? 4
                                                         : 0;
  const uint32_t width = u32(extent.getInteger("width"));
  const uint32_t height = u32(extent.getInteger("height"));
  const uint32_t globalWidth = u32(global[0].getAsInteger());
  const uint32_t globalHeight = u32(global[1].getAsInteger());
  const uint64_t words = uint64_t(globalWidth) * globalHeight;
  require(width && height && texelWords && words &&
              words <= vrcgpu::gatherMaxWords &&
              width <= vrcgpu::gatherSurfaceExtent &&
              height <= vrcgpu::gatherSurfaceExtent &&
              uint64_t(width) * texelWords * height >= words &&
              global[2].getAsInteger() == 1 &&
              extent.getBoolean("srgb") == false &&
              extent.getBoolean("mipmaps") == false,
          "Invalid native fragment geometry");

  DeviceKernel kernel;
  kernel.isGather = value.getString("profile") == "gather-f32";
  auto &gather = kernel.gather;
  gather.id = u32(value.getInteger("id"));
  require(gather.id != 0, "Native fragment kernel ID must be positive");
  gather.name = string(value, "name");
  auto shader = asset(directory, string(value, "hlsl"));
#ifndef _WIN32
  shader = asset(
      directory,
      utf8(shader.lexically_relative(directory).replace_extension(".spv")));
#endif
  gather.fragment = utf8(shader);
  gather.width = width * texelWords;
  gather.height = height;
  gather.words = uint32_t(words);
  gather.globalWidth = globalWidth;
  gather.globalHeight = globalHeight;
  gather.texelWords = texelWords;
  gather.inputCount = 0;
  gather.scalarCount = 0;
  uint32_t largestInput = 0;
  for (uint32_t index = 0; index < args.size(); ++index) {
    const auto &arg = object(args[index].getAsObject());
    require(u32(arg.getInteger("index")) == index,
            "Native Device arguments must follow original source order");
    if (arg.getString("kind") == "buffer") {
      const uint32_t bytes = u32(arg.getInteger("required_bytes"));
      require(bytes % 4 == 0 && arg.getString("access") ==
                                    (index == output ? "write" : "read"),
              "Invalid Native Device buffer descriptor");
      kernel.args.push_back(
          {index == output ? KernelArgument::Output : KernelArgument::Input,
           bytes});
      if (index != output) {
        ++gather.inputCount;
        largestInput = std::max(largestInput, bytes / 4);
        gather.inputWords.push_back(bytes / 4);
      }
    } else {
      require(index != output && u32(arg.getInteger("byte_size")) == 4 &&
                  u32(arg.getInteger("scalar_payload_offset")) ==
                      4 * gather.scalarCount,
              "Invalid Native Device scalar descriptor");
      kernel.args.push_back({KernelArgument::Scalar, 4});
      ++gather.scalarCount;
    }
  }
  require(u32(descriptor.getInteger("scalar_payload_bytes")) ==
              gather.scalarCount * 4,
          "Invalid Native Device scalar payload size");
  const auto scalarIndex = [&](std::optional<int64_t> value) {
    const uint32_t index = u32(value);
    require(index < args.size() &&
                args[index].getAsObject()->getString("kind") == "i32",
            "Native Device word limits require a signed integer argument");
    return index;
  };
  const auto setWordLimit = [&](uint32_t index, BufferWordLimit limit) {
    const unsigned shapeCount = limit.concatPartition.has_value() +
                                limit.sliceInput.has_value() +
                                limit.broadcastInput.has_value();
    require(
        kernel.isGather && index < kernel.args.size() &&
            kernel.args[index].kind != KernelArgument::Scalar &&
            (!(limit.zeroF32DisablesRead || limit.stridedBatch || shapeCount) ||
             kernel.args[index].kind == KernelArgument::Input) &&
            shapeCount <= 1 &&
            (!shapeCount ||
             (limit.factors.size() == 1 && !limit.ceilDivisor &&
              limit.scaleFactors.empty() && limit.packedU16Factors.empty() &&
              limit.packedU16Divisors.empty() &&
              limit.packedU16ScaleFactors.empty() &&
              !limit.zeroF32DisablesRead && !limit.stridedBatch &&
              limit.constantDivisor == 1 && limit.constantMultiplier == 1 &&
              limit.finalConstantDivisor == 1)) &&
            !kernel.args[index].wordLimit &&
            (!limit.factors.empty() || !limit.packedU16Factors.empty()),
        "Invalid Native Device buffer word limit");
    kernel.args[index].wordLimit.emplace(std::move(limit));
  };
  if (const auto *guard = value.get("guarded_word_prefix")) {
    const auto &metadata = object(guard->getAsObject());
    const uint32_t count = scalarIndex(metadata.getInteger("count_arg"));
    for (const auto &binding : array(metadata.getArray("buffer_args")))
      setWordLimit(u32(binding.getAsInteger()), {{count}, std::nullopt, {}});
  }
  if (const auto *limits = value.get("buffer_word_limits")) {
    for (const auto &entry : array(limits->getAsArray())) {
      const auto &metadata = object(entry.getAsObject());
      BufferWordLimit limit;
      for (const auto &factor : array(metadata.getArray("factors")))
        limit.factors.push_back(scalarIndex(factor.getAsInteger()));
      if (metadata.get("ceil_divisor"))
        limit.ceilDivisor = scalarIndex(metadata.getInteger("ceil_divisor"));
      auto positiveConstant = [&](llvm::StringRef field) {
        if (!metadata.get(field))
          return 1u;
        const uint32_t number = u32(metadata.getInteger(field));
        require(number > 0,
                "Native Device word limit constant must be positive");
        return number;
      };
      limit.constantDivisor = positiveConstant("constant_divisor");
      limit.constantMultiplier = positiveConstant("constant_multiplier");
      limit.finalConstantDivisor = positiveConstant("final_constant_divisor");
      if (const auto *scale = metadata.get("scale_factors"))
        for (const auto &factor : array(scale->getAsArray()))
          limit.scaleFactors.push_back(scalarIndex(factor.getAsInteger()));
      auto readPacked = [&](llvm::StringRef field,
                            std::vector<PackedU16Factor> &factors) {
        const auto *packed = metadata.get(field);
        if (!packed)
          return;
        for (const auto &factor : array(packed->getAsArray())) {
          if (const auto &index = factor.getAsInteger()) {
            factors.push_back({scalarIndex(index)});
            continue;
          }
          const auto &selection = object(factor.getAsObject());
          const auto half = selection.getString("half");
          require(half && (*half == "low" || *half == "high"),
                  "Invalid Native Device packed halfword selection");
          factors.push_back({scalarIndex(selection.getInteger("arg")),
                             *half == "low" ? PackedU16Factor::Part::Low
                                            : PackedU16Factor::Part::High});
        }
      };
      readPacked("packed_u16_factors", limit.packedU16Factors);
      readPacked("packed_u16_divisors", limit.packedU16Divisors);
      readPacked("packed_u16_scale_factors", limit.packedU16ScaleFactors);
      if (metadata.get("zero_f32_disables_read")) {
        const uint32_t index =
            u32(metadata.getInteger("zero_f32_disables_read"));
        require(index < args.size() &&
                    args[index].getAsObject()->getString("kind") == "f32",
                "Native Device read guard requires a float argument");
        limit.zeroF32DisablesRead = index;
      }
      if (const auto *batch = metadata.get("strided_batch")) {
        const auto &properties = object(batch->getAsObject());
        limit.stridedBatch =
            StridedBatch{scalarIndex(properties.getInteger("count")),
                         scalarIndex(properties.getInteger("stride"))};
      }
      if (const auto *concat = metadata.get("concat_partition")) {
        const auto &properties = object(concat->getAsObject());
        const auto side = properties.getString("side");
        require(side && (*side == "left" || *side == "right"),
                "Invalid Native Device Concat partition side");
        limit.concatPartition =
            ConcatPartition{scalarIndex(properties.getInteger("inner")),
                            scalarIndex(properties.getInteger("left")),
                            scalarIndex(properties.getInteger("right")),
                            *side == "left" ? ConcatPartition::Side::Left
                                            : ConcatPartition::Side::Right};
      }
      if (const auto *slice = metadata.get("slice_input")) {
        const auto &properties = object(slice->getAsObject());
        auto packedIndex = [&](llvm::StringRef name) {
          const auto first = scalarIndex(properties.getInteger(name));
          require(args.size() - first >= 3,
                  "Invalid Native Device packed shape arguments");
          scalarIndex(first + 1);
          scalarIndex(first + 2);
          return first;
        };
        limit.sliceInput = SliceInput{
            scalarIndex(properties.getInteger("rank")),
            packedIndex("source_shape"), packedIndex("destination_shape"),
            packedIndex("starts"), packedIndex("steps")};
      }
      if (const auto *broadcast = metadata.get("broadcast_input")) {
        const auto &properties = object(broadcast->getAsObject());
        std::optional<uint32_t> outputRank;
        if (properties.get("output_rank"))
          outputRank = scalarIndex(properties.getInteger("output_rank"));
        BroadcastInput rule{scalarIndex(properties.getInteger("ranks")),
                            u32(properties.getInteger("source_rank_shift")),
                            u32(properties.getInteger("output_rank_shift")),
                            scalarIndex(properties.getInteger("source_shape")),
                            scalarIndex(properties.getInteger("output_shape")),
                            outputRank};
        require(rule.validRankFields(),
                "Invalid Native Device packed broadcast rank arguments");
        for (uint32_t first :
             {rule.sourceShapeArgument, rule.outputShapeArgument}) {
          require(args.size() - first >= rule.shapeWords(),
                  "Invalid Native Device packed broadcast shape arguments");
          for (unsigned index = 1; index < rule.shapeWords(); ++index)
            scalarIndex(first + index);
        }
        limit.broadcastInput = rule;
      }
      setWordLimit(u32(metadata.getInteger("buffer_arg")), std::move(limit));
    }
  }
  if (kernel.isGather) {
    if (const auto *bounds = value.get("pitched_input_bounds")) {
      for (const auto &entry : array(bounds->getAsArray())) {
        const auto &record = object(entry.getAsObject());
        const uint32_t index = u32(record.getInteger("buffer_arg"));
        const uint32_t words = u32(record.getInteger("words_per_pitch"));
        require(index < kernel.args.size() &&
                    kernel.args[index].kind == KernelArgument::Input &&
                    !kernel.args[index].wordLimit &&
                    !kernel.args[index].pitchedBounds && words &&
                    words <= kernel.args[index].requiredBytes / 4,
                "Invalid Native Device pitched input bounds");
        kernel.args[index].pitchedBounds = PitchedInputBounds{
            scalarIndex(record.getInteger("extent_arg")),
            scalarIndex(record.getInteger("pitch_arg")), words};
      }
    }
    if (const auto *pitches = value.get("input_pitches")) {
      const auto &values = array(pitches->getAsArray());
      require(values.size() == gather.inputCount,
              "Native Device input pitch count does not match read arguments");
      for (const auto &entry : values) {
        const uint32_t pitch = u32(entry.getAsInteger());
        require(pitch && pitch % texelWords == 0 &&
                    pitch / texelWords <= vrcgpu::gatherSurfaceExtent,
                "Invalid Native Device input pitch");
        gather.inputWidths.push_back(pitch);
      }
    }
    const uint32_t rows =
        largestInput / gather.width + (largestInput % gather.width != 0);
    if (rows > height)
      gather.inputHeight = rows;
  } else {
    require(format == "rgba8_unorm" && words == 1 && width == 1 &&
                height == 1 && output == 0 && args.size() == 2 &&
                gather.inputCount == 0 &&
                args[1].getAsObject()->getString("kind") == "f32",
            "Unsupported single-invocation Native Device fragment");
  }
  return kernel;
}

StaticTensor readTensor(const fs::path &directory, const json::Object &value) {
  const uint32_t id = u32(value.getInteger("id"));
  const uint32_t bytes = u32(value.getInteger("byte_length"));
  require(id <= INT32_MAX && bytes, "Invalid Native Device static tensor");
  const auto path = asset(directory, string(value, "path"));
  require(fs::file_size(path) == bytes,
          "Native Device static tensor size mismatch");
  StaticTensor tensor{0u - (id + 1), bytes,
                      std::vector<uint32_t>((uint64_t(bytes) + 3) / 4)};
  std::ifstream input(path, std::ios::binary);
  require(
      bool(input.read(reinterpret_cast<char *>(tensor.words.data()), bytes)),
      "Cannot read Native Device static tensor");
  return tensor;
}
} // namespace

DeviceArtifact readDeviceArtifact(const std::filesystem::path &directory) {
  const fs::path root = fs::canonical(directory);
  std::ifstream stream(asset(root, "manifest.json"), std::ios::binary);
  std::string text{std::istreambuf_iterator<char>(stream), {}};
  auto parsed = json::parse(text);
  if (!parsed)
    throw std::runtime_error(llvm::toString(parsed.takeError()));
  const auto &value = object(parsed->getAsObject());
  DeviceArtifact result;
  result.mode = string(value, "native_mode");
  require(result.mode == "sync" || result.mode == "async" ||
              result.mode == "scheduled",
          "Invalid Native Device mode");
  const auto &device = object(value.getObject("device"));
  for (const auto &kernel : array(device.getArray("kernels")))
    result.kernels.push_back(readKernel(root, object(kernel.getAsObject())));
#ifndef _WIN32
  if (!result.kernels.empty())
    result.vertex = utf8(asset(root, "fullscreen.spv"));
#endif
  if (const auto *tensors = value.getArray("static_tensors"))
    for (const auto &tensor : *tensors)
      result.tensors.push_back(readTensor(root, object(tensor.getAsObject())));
  return result;
}

std::optional<uint32_t>
requiredBufferBytes(const KernelArgument &argument,
                    const std::vector<uint32_t> &packet) {
  const auto signedWord = [&](uint32_t index) -> std::optional<uint32_t> {
    if (index >= packet.size() || packet[index] > INT32_MAX)
      return std::nullopt;
    return packet[index];
  };
  if (argument.pitchedBounds) {
    const auto &limit = *argument.pitchedBounds;
    const auto extent = signedWord(limit.extentArgument);
    const auto pitch = signedWord(limit.pitchArgument);
    if (!extent || !pitch || *extent > *pitch)
      return std::nullopt;
    const uint64_t words = uint64_t(*pitch) * limit.wordsPerPitch;
    if (words > argument.requiredBytes / 4)
      return std::nullopt;
    return uint32_t(words * 4);
  }
  if (!argument.wordLimit)
    return argument.requiredBytes;
  const auto &limit = *argument.wordLimit;
  if (limit.zeroF32DisablesRead) {
    const uint32_t index = *limit.zeroF32DisablesRead;
    if (index >= packet.size())
      return std::nullopt;
    // Both IEEE-754 zero encodings compare equal to 0.0f in the shader.
    if ((packet[index] & 0x7fffffffu) == 0)
      return 0;
  }
  const auto product = [&](const std::vector<uint32_t> &factors, uint64_t words,
                           bool allowZero) -> std::optional<uint64_t> {
    bool zero = words == 0;
    bool overflow = false;
    for (uint32_t index : factors) {
      const auto value = signedWord(index);
      if (!value || (!allowZero && !*value))
        return std::nullopt;
      if (!*value)
        zero = true;
      else if (words > UINT64_MAX / *value)
        overflow = true;
      else
        words *= *value;
    }
    if (zero)
      return 0;
    if (overflow)
      return std::nullopt;
    return words;
  };
  const auto multiplyPacked = [&](const std::vector<PackedU16Factor> &factors,
                                  uint64_t words) -> std::optional<uint64_t> {
    for (const auto factor : factors) {
      if (factor.argument >= packet.size())
        return std::nullopt;
      const uint64_t dimensions = factor.value(packet[factor.argument]);
      if (!dimensions || words > UINT64_MAX / dimensions)
        return std::nullopt;
      words *= dimensions;
    }
    return words;
  };
  auto words = product(limit.factors, 1, true);
  if (!words)
    return std::nullopt;
  words = multiplyPacked(limit.packedU16Factors, *words);
  const auto signedDivisor = limit.ceilDivisor ? signedWord(*limit.ceilDivisor)
                                               : std::optional<uint32_t>{1};
  if (!words || !signedDivisor || !*signedDivisor)
    return std::nullopt;
  const auto divisor =
      multiplyPacked(limit.packedU16Divisors,
                     uint64_t(*signedDivisor) * limit.constantDivisor);
  if (!divisor)
    return std::nullopt;
  *words = *words / *divisor + (*words % *divisor != 0);
  words = product(limit.scaleFactors, *words, false);
  if (!words)
    return std::nullopt;
  words = multiplyPacked(limit.packedU16ScaleFactors, *words);
  if (!words)
    return std::nullopt;
  if (*words > UINT64_MAX / limit.constantMultiplier)
    return std::nullopt;
  *words *= limit.constantMultiplier;
  *words = *words / limit.finalConstantDivisor +
           (*words % limit.finalConstantDivisor != 0);
  if (limit.stridedBatch) {
    const auto count = signedWord(limit.stridedBatch->countArgument);
    const auto stride = signedWord(limit.stridedBatch->strideArgument);
    if (!count || !*count || !stride)
      return std::nullopt;
    const uint64_t offset = uint64_t(*count - 1) * *stride;
    if (*words > UINT64_MAX - offset)
      return std::nullopt;
    *words += offset;
  }
  if (limit.concatPartition) {
    const auto &partition = *limit.concatPartition;
    const auto inner = signedWord(partition.innerArgument);
    const auto left = signedWord(partition.leftArgument);
    const auto right = signedWord(partition.rightArgument);
    if (!inner || !left || !right)
      return std::nullopt;
    words = partition.words(*words, *inner, *left, *right);
  }
  if (limit.sliceInput) {
    const auto &slice = *limit.sliceInput;
    const auto rank = signedWord(slice.rankArgument);
    const auto packed =
        [&](uint32_t first) -> std::optional<SliceInput::PackedDimensions> {
      if (first > packet.size() || packet.size() - first < 3)
        return std::nullopt;
      return SliceInput::PackedDimensions{packet[first], packet[first + 1],
                                          packet[first + 2]};
    };
    const auto source = packed(slice.sourceShapeArgument);
    const auto destination = packed(slice.destinationShapeArgument);
    const auto starts = packed(slice.startsArgument);
    const auto steps = packed(slice.stepsArgument);
    if (!rank || !source || !destination || !starts || !steps)
      return std::nullopt;
    words = SliceInput::words(*words, *rank, *source, *destination, *starts,
                              *steps);
  }
  if (limit.broadcastInput) {
    const auto &broadcast = *limit.broadcastInput;
    const auto sourceRanks = signedWord(broadcast.ranksArgument);
    const auto outputRanks = signedWord(
        broadcast.outputRankArgument.value_or(broadcast.ranksArgument));
    const auto packed =
        [&](uint32_t first) -> std::optional<BroadcastInput::PackedDimensions> {
      if (first >= packet.size() ||
          packet.size() - first < broadcast.shapeWords())
        return std::nullopt;
      BroadcastInput::PackedDimensions shape{};
      for (unsigned index = 0; index < broadcast.shapeWords(); ++index)
        shape[index] = packet[first + index];
      return shape;
    };
    const auto source = packed(broadcast.sourceShapeArgument);
    const auto output = packed(broadcast.outputShapeArgument);
    if (!words || !sourceRanks || !outputRanks || !source || !output)
      return std::nullopt;
    words =
        broadcast.words(*words, *sourceRanks, *outputRanks, *source, *output);
  }
  if (!words || *words > argument.requiredBytes / 4)
    return std::nullopt;
  return uint32_t(*words * 4);
}

} // namespace vrc::native_host
