#include "VRC/Dialect/Artifact/ArtifactDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include <limits>

#include "VRC/Dialect/Artifact/ArtifactEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "VRC/Dialect/Artifact/ArtifactAttrs.cpp.inc"
#include "VRC/Dialect/Artifact/ArtifactDialect.cpp.inc"

void vrc::artifact::ArtifactDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "VRC/Dialect/Artifact/ArtifactAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "VRC/Dialect/Artifact/ArtifactOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "VRC/Dialect/Artifact/ArtifactOps.cpp.inc"

namespace vrc::artifact {
using namespace mlir;
using llvm::StringRef;

namespace {

LogicalResult verifyPhase(Operation *phase, Region &body, bool finalized) {
  if (body.empty())
    return phase->emitOpError("requires a named @host module and a package");

  ModuleOp host, device;
  PackageOp package;
  for (Operation &child : body.front()) {
    if (auto module = dyn_cast<ModuleOp>(child)) {
      auto name = module.getName();
      if (name == "host" && !host)
        host = module;
      else if (name == "device" && !device)
        device = module;
      else
        return phase->emitOpError("expected unique @host and @device modules");
    } else if (auto record = dyn_cast<PackageOp>(child); record && !package) {
      package = record;
    } else {
      return phase->emitOpError("expected modules and one artifact.package");
    }
  }
  if (!host)
    return phase->emitOpError("requires a named @host module");
  if (!package)
    return phase->emitOpError("requires an artifact.package");

  if (finalized) {
    auto stage = host->getAttrOfType<StringAttr>("udonasm.stage");
    if (!stage || stage.getValue().empty() ||
        !host->getAttrOfType<ArrayAttr>("udonasm.data") ||
        !host->getAttrOfType<ArrayAttr>("udonasm.exports") ||
        !llvm::all_of(*host.getBody(), [](Operation &instruction) {
          return instruction.getName().getDialectNamespace() == "udonasm";
        }))
      return phase->emitOpError("requires a finalized UdonAsm @host module");
  } else {
    if (host->hasAttr("udonasm.stage") ||
        host.walk([](Operation *operation) {
              StringRef dialect = operation->getName().getDialectNamespace();
              return dialect == "udonasm" || dialect == "vrcgpu" ||
                             dialect == "llvm" || dialect == "artifact"
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted())
      return phase->emitOpError("requires a linked UdonHL @host module");
  }
  if (device && !llvm::all_of(*device.getBody(), [](Operation &operation) {
        return operation.getName().getStringRef() == "vrcgpu.kernel";
      }))
    return phase->emitOpError("requires a lowered VRCGPU @device module");
  return success();
}

bool isPortablePath(StringRef path) {
  SmallVector<StringRef> components;
  path.split(components, '/');
  return llvm::all_of(components, [](StringRef part) {
    if (part.empty() || part.ends_with(".") ||
        !llvm::all_of(part, [](char character) {
          return llvm::isAlnum(character) || character == '-' ||
                 character == '_' || character == '.';
        }))
      return false;
    std::string stemText = part.split('.').first.lower();
    StringRef stem = stemText;
    // Windows reserves these device names even when they have an extension.
    return stem != "con" && stem != "prn" && stem != "aux" && stem != "nul" &&
           !(stem.size() == 4 && llvm::isDigit(stem.back()) &&
             (stem.starts_with("com") || stem.starts_with("lpt")));
  });
}

bool reservePath(llvm::StringSet<> &paths, StringRef path) {
  return paths.insert(path.lower()).second;
}

LogicalResult verifyRecordName(Operation *record, StringRef name) {
  if (name.empty())
    return record->emitOpError("requires a nonempty name");
  return success();
}

LogicalResult verifyRecordId(Operation *record, int64_t id) {
  if (id < 0)
    return record->emitOpError("requires a nonnegative ID");
  return success();
}

FailureOr<int64_t> storedByteLength(StaticTensorOp tensor) {
  int64_t byteLength = tensor.getByteLengthAttr().getInt();
  auto fields = tensor.getFieldsAttr();
  if (!fields || !fields.get("texture"))
    return byteLength;

  auto texture = fields.getAs<DictionaryAttr>("texture");
  auto width = texture ? texture.getAs<IntegerAttr>("width") : IntegerAttr();
  auto height = texture ? texture.getAs<IntegerAttr>("height") : IntegerAttr();
  auto format = texture ? texture.getAs<StringAttr>("format") : StringAttr();
  if (!width || !height || !format || !width.getValue().isSignedIntN(64) ||
      !height.getValue().isSignedIntN(64) || width.getInt() <= 0 ||
      height.getInt() <= 0) {
    tensor.emitOpError(
        "requires a positive texture width and height and a format");
    return failure();
  }
  int64_t texelBytes = llvm::StringSwitch<int64_t>(format.getValue())
                           .Cases({"rgba32", "rgba8_unorm"}, 4)
                           .Case("rgba32_float", 16)
                           .Default(0);
  if (texelBytes == 0 ||
      width.getInt() >
          std::numeric_limits<int64_t>::max() / height.getInt() / texelBytes ||
      width.getInt() * height.getInt() * texelBytes < byteLength) {
    tensor.emitOpError(
        "texture has an unsupported format or an invalid byte size");
    return failure();
  }
  return width.getInt() * height.getInt() * texelBytes;
}

using ByteRange = std::pair<int64_t, int64_t>;

bool covers(SmallVectorImpl<ByteRange> &ranges, int64_t byteLength) {
  llvm::sort(ranges);
  int64_t cursor = 0;
  for (auto [offset, length] : ranges) {
    if (offset != cursor || length > byteLength - cursor)
      return false;
    cursor += length;
  }
  return cursor == byteLength;
}

} // namespace

LogicalResult LinkedOp::verifyRegions() {
  return verifyPhase(*this, getBody(), false);
}

LogicalResult FinalizedOp::verifyRegions() {
  return verifyPhase(*this, getBody(), true);
}

LogicalResult ExportOp::verify() { return verifyRecordName(*this, getName()); }
LogicalResult ModelOp::verify() { return verifyRecordName(*this, getName()); }

LogicalResult BufferOp::verify() {
  return verifyRecordId(*this, getIdAttr().getInt());
}

LogicalResult DispatchOp::verify() {
  return verifyRecordId(*this, getIdAttr().getInt());
}

LogicalResult CaptureOp::verify() {
  return verifyRecordId(*this, getIdAttr().getInt());
}

LogicalResult ResourceOp::verify() {
  if (!isPortablePath(getPath()))
    return emitOpError("requires a portable artifact-relative path");
  if (getKind().empty())
    return emitOpError("requires a nonempty resource kind");
  if (auto length = getByteLengthAttr()) {
    if (length.getInt() < 0)
      return emitOpError("requires a nonnegative resource byte length");
    if (auto bytes = dyn_cast_if_present<DenseI8ArrayAttr>(getDataAttr());
        bytes && bytes.size() != static_cast<uint64_t>(length.getInt()))
      return emitOpError(
          "resource byte length does not match its embedded data");
  }
  return verifyRecordName(*this, getName());
}

LogicalResult StaticTensorOp::verify() {
  if (failed(verifyRecordId(*this, getIdAttr().getInt())) ||
      failed(verifyRecordName(*this, getName())))
    return failure();
  if (getByteLengthAttr().getInt() <= 0)
    return emitOpError("requires a positive tensor byte length");
  if (auto sourceId = getSourceIdAttr();
      sourceId && (sourceId.getInt() < 0 || !getModelAttr()))
    return emitOpError("requires a nonnegative source ID and its source model");
  if (auto bytes = dyn_cast_if_present<DenseI8ArrayAttr>(getDataAttr());
      bytes &&
      bytes.size() != static_cast<uint64_t>(getByteLengthAttr().getInt()))
    return emitOpError("tensor byte length does not match its embedded data");
  return success(succeeded(storedByteLength(*this)));
}

LogicalResult ShardOp::verify() {
  if (!isa_and_nonnull<FinalizedOp>((*this)->getParentOp()->getParentOp()))
    return emitOpError("requires a finalized artifact");
  if (getIndexAttr().getInt() < 0 || getByteLengthAttr().getInt() <= 0)
    return emitOpError("requires a nonnegative index and positive byte length");
  if (!isPortablePath(getPath()))
    return emitOpError("requires a portable artifact-relative path");
  return success();
}

LogicalResult PlacementOp::verify() {
  if (!isa_and_nonnull<FinalizedOp>((*this)->getParentOp()->getParentOp()))
    return emitOpError("requires a finalized artifact");
  if (getTensorIdAttr().getInt() < 0 || getShardIndexAttr().getInt() < 0 ||
      getTensorOffsetAttr().getInt() < 0 || getShardOffsetAttr().getInt() < 0 ||
      getByteLengthAttr().getInt() <= 0)
    return emitOpError(
        "requires nonnegative references and offsets and a positive length");
  return success();
}

LogicalResult PackageOp::verifyRegions() {
  if (getBody().empty())
    return emitOpError("requires a block for packaging records");
  if (auto fingerprint = getPublicAbiFingerprintAttr();
      fingerprint && (fingerprint.getValue().size() != 64 ||
                      !llvm::all_of(fingerprint.getValue(), llvm::isHexDigit)))
    return emitOpError(
        "requires a 64-digit hexadecimal public ABI fingerprint");
  auto options = getOptionsAttr();
  auto program = options ? options.getAs<DictionaryAttr>("program") : nullptr;
  auto commands =
      program ? program.getAs<DictionaryAttr>("async_commands") : nullptr;
  if (commands && commands.get("frame_budget_mode"))
    return emitOpError("requires the typed async budget mode attribute");
  if (getAsyncBudgetMode() == AsyncBudgetMode::Extern && !commands)
    return emitOpError("extern async frame budget requires async commands");

  llvm::StringSet<> exportNames, modelNames, paths;
  llvm::DenseSet<int64_t> bufferIds, dispatchIds, captureIds;
  llvm::StringMap<ResourceOp> resources;
  llvm::DenseMap<int64_t, StaticTensorOp> tensors;
  llvm::DenseMap<int64_t, ShardOp> shards;
  SmallVector<PlacementOp> placements;
  for (Operation &record : getBody().front()) {
    bool unique;
    if (auto exportOp = dyn_cast<ExportOp>(record))
      unique = exportNames.insert(exportOp.getName()).second;
    else if (auto model = dyn_cast<ModelOp>(record))
      unique = modelNames.insert(model.getName()).second;
    else if (auto buffer = dyn_cast<BufferOp>(record))
      unique = bufferIds.insert(buffer.getIdAttr().getInt()).second;
    else if (auto dispatch = dyn_cast<DispatchOp>(record))
      unique = dispatchIds.insert(dispatch.getIdAttr().getInt()).second;
    else if (auto capture = dyn_cast<CaptureOp>(record))
      unique = captureIds.insert(capture.getIdAttr().getInt()).second;
    else if (auto resource = dyn_cast<ResourceOp>(record))
      unique = resources.try_emplace(resource.getName(), resource).second &&
               reservePath(paths, resource.getPath());
    else if (auto tensor = dyn_cast<StaticTensorOp>(record))
      unique = tensors.try_emplace(tensor.getIdAttr().getInt(), tensor).second;
    else if (auto shard = dyn_cast<ShardOp>(record))
      unique =
          shards.try_emplace(shard.getIndexAttr().getInt(), shard).second &&
          reservePath(paths, shard.getPath());
    else if (auto placement = dyn_cast<PlacementOp>(record)) {
      placements.push_back(placement);
      continue;
    } else {
      return emitOpError("contains an unsupported packaging record");
    }
    if (!unique)
      return emitOpError(
          "contains a duplicate packaging record ID, name or path");
  }

  llvm::StringMap<llvm::DenseSet<int64_t>> sourceIds;
  for (StaticTensorOp tensor : getBody().getOps<StaticTensorOp>()) {
    int64_t id = tensor.getIdAttr().getInt();
    if (auto resourceName = tensor.getResourceAttr()) {
      auto resource = resources.find(resourceName.getValue());
      if (resource == resources.end())
        return emitOpError()
               << "static tensor " << id << " references an unknown resource";
      if (auto bytes = resource->second.getByteLengthAttr();
          bytes && bytes.getInt() != tensor.getByteLengthAttr().getInt())
        return emitOpError()
               << "static tensor " << id
               << " has a different byte length from its resource";
    }
    if (auto model = tensor.getModelAttr()) {
      if (!modelNames.contains(model.getValue()))
        return emitOpError()
               << "static tensor " << id << " references an unknown model";
      if (auto source = tensor.getSourceIdAttr();
          source && !sourceIds[model.getValue()].insert(source.getInt()).second)
        return emitOpError(
            "contains a duplicate source tensor ID for one model");
    }
  }

  llvm::DenseMap<int64_t, SmallVector<ByteRange>> shardRanges, tensorRanges;
  for (PlacementOp placement : placements) {
    int64_t shard = placement.getShardIndexAttr().getInt();
    int64_t tensor = placement.getTensorIdAttr().getInt();
    int64_t length = placement.getByteLengthAttr().getInt();
    if (!shards.contains(shard) || !tensors.contains(tensor))
      return emitOpError("placement references an unknown shard or tensor");
    shardRanges[shard].emplace_back(placement.getShardOffsetAttr().getInt(),
                                    length);
    tensorRanges[tensor].emplace_back(placement.getTensorOffsetAttr().getInt(),
                                      length);
  }
  for (int64_t index = 0, end = shards.size(); index < end; ++index) {
    auto shard = shards.find(index);
    if (shard == shards.end())
      return emitOpError("shard indices must be contiguous from zero");
    if (!covers(shardRanges[index], shard->second.getByteLengthAttr().getInt()))
      return emitOpError() << "placements must cover shard " << index
                           << " without gaps or overlap";
  }
  for (auto &entry : tensorRanges) {
    FailureOr<int64_t> length = storedByteLength(tensors.lookup(entry.first));
    if (failed(length))
      return failure();
    if (!covers(entry.second, *length))
      return emitOpError() << "placements must cover static tensor "
                           << entry.first << " without gaps or overlap";
  }
  return success();
}

LogicalResult planStaticDataPlacement(PackageOp package,
                                      ArrayRef<int64_t> tensorIds,
                                      uint64_t maxShardBytes) {
  if (!isa_and_nonnull<FinalizedOp>(package->getParentOp()))
    return package.emitOpError("requires a finalized artifact for placement");
  if (maxShardBytes == 0 ||
      maxShardBytes >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    return package.emitOpError(
        "requires a positive signed 64-bit shard capacity");
  if (failed(verify(package)))
    return failure();
  int64_t capacity = static_cast<int64_t>(maxShardBytes);

  SmallVector<int64_t> ordered(tensorIds);
  llvm::sort(ordered);
  if (llvm::adjacent_find(ordered) != ordered.end())
    return package.emitOpError("cannot place a static tensor more than once");

  llvm::DenseMap<int64_t, StaticTensorOp> tensors;
  for (StaticTensorOp tensor : package.getBody().getOps<StaticTensorOp>())
    tensors.try_emplace(tensor.getIdAttr().getInt(), tensor);
  llvm::StringSet<> paths;
  for (ResourceOp resource : package.getBody().getOps<ResourceOp>())
    reservePath(paths, resource.getPath());

  struct Segment {
    int64_t tensor, shard, tensorOffset, shardOffset, length;
  };
  struct Shard {
    std::string path;
    int64_t length;
  };
  SmallVector<Segment> segments;
  SmallVector<Shard> shards;
  for (int64_t id : ordered) {
    auto tensor = tensors.lookup(id);
    if (!tensor)
      return package.emitOpError()
             << "cannot place unknown static tensor " << id;
    FailureOr<int64_t> length = storedByteLength(tensor);
    if (failed(length))
      return failure();
    for (int64_t offset = 0; offset < *length;) {
      if (shards.empty() || shards.back().length == capacity) {
        std::string number = llvm::utostr(shards.size());
        std::string path = "static-shards/shard_";
        if (number.size() < 4)
          path.append(4 - number.size(), '0');
        path += number + ".bytes";
        if (!reservePath(paths, path))
          return package.emitOpError()
                 << "shard path conflicts with resource " << path;
        shards.push_back({std::move(path), 0});
      }
      int64_t count =
          std::min(*length - offset, capacity - shards.back().length);
      segments.push_back({id, static_cast<int64_t>(shards.size() - 1), offset,
                          shards.back().length, count});
      offset += count;
      shards.back().length += count;
    }
  }

  // Resolve every selected tensor and output path before changing the old plan.
  for (PlacementOp placement :
       llvm::make_early_inc_range(package.getBody().getOps<PlacementOp>()))
    placement.erase();
  for (ShardOp shard :
       llvm::make_early_inc_range(package.getBody().getOps<ShardOp>()))
    shard.erase();
  OpBuilder builder = OpBuilder::atBlockEnd(&package.getBody().front());
  Location location = package.getLoc();
  for (auto [index, shard] : llvm::enumerate(shards))
    builder.create<ShardOp>(location, builder.getI64IntegerAttr(index),
                            builder.getStringAttr(shard.path),
                            builder.getI64IntegerAttr(shard.length));
  for (const Segment &segment : segments)
    builder.create<PlacementOp>(location,
                                builder.getI64IntegerAttr(segment.tensor),
                                builder.getI64IntegerAttr(segment.shard),
                                builder.getI64IntegerAttr(segment.tensorOffset),
                                builder.getI64IntegerAttr(segment.shardOffset),
                                builder.getI64IntegerAttr(segment.length));
  return success();
}

} // namespace vrc::artifact
