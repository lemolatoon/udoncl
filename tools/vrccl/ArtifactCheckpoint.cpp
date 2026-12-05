#include "ArtifactCheckpoint.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

using namespace mlir;
using namespace llvm;
namespace udoncl {
namespace {
namespace artifact = vrc::artifact;

LogicalResult verifyIssuedDeviceWork(ModuleOp host,
                                     const json::Object &manifest,
                                     bool finalized) {
  const auto *program = manifest.getObject("program");
  const auto *commands =
      program ? program->getObject("async_commands") : nullptr;
  const auto *slot =
      commands ? commands->get("issued_device_work_slot") : nullptr;
  const auto *copyCost =
      commands ? commands->get("issued_device_work_copy_word_cost") : nullptr;
  bool tracked = static_cast<bool>(
      host->getAttrOfType<UnitAttr>(::vrc::kTrackIssuedDeviceWorkAttr));
  if (!slot && !copyCost && !tracked)
    return success();
  if (!tracked || !slot ||
      slot->getAsString() != ::vrc::kIssuedDeviceWorkSlot || !copyCost ||
      copyCost->getAsInteger().value_or(0) <= 0)
    return host.emitError(
        "Device work counter metadata must match the Host instrumentation");
  if (!finalized)
    return success();

  auto data = host->getAttrOfType<ArrayAttr>("udonasm.data");
  auto hasPublicSlot = [&](StringRef name, StringRef type) {
    return data && llvm::any_of(data, [&](Attribute entry) {
             auto dictionary = dyn_cast<DictionaryAttr>(entry);
             if (!dictionary || !dictionary.getAs<UnitAttr>("public"))
               return false;
             auto slotName = dictionary.getAs<StringAttr>("name");
             auto slotType = dictionary.getAs<StringAttr>("type");
             return slotName && slotName.getValue() == name && slotType &&
                    slotType.getValue() == type;
           });
  };
  if (!hasPublicSlot(::vrc::kIssuedDeviceWorkSlot, "SystemInt64") ||
      !hasPublicSlot(::vrc::kIssuedDeviceWorkActiveSlot, "SystemBoolean"))
    return host.emitError(
        "Device work counter requires both finalized Host slots");
  return success();
}

Attribute toAttribute(const json::Value &value, Builder &builder);

DictionaryAttr toDictionary(const json::Object &object, Builder &builder) {
  SmallVector<NamedAttribute> entries;
  for (const auto &[key, value] : object)
    entries.push_back(builder.getNamedAttr(key, toAttribute(value, builder)));
  return builder.getDictionaryAttr(entries);
}

Attribute toAttribute(const json::Value &value, Builder &builder) {
  if (auto boolean = value.getAsBoolean())
    return builder.getBoolAttr(*boolean);
  if (auto integer = value.getAsInteger())
    return builder.getI64IntegerAttr(*integer);
  if (auto number = value.getAsNumber())
    return builder.getF64FloatAttr(*number);
  if (auto string = value.getAsString())
    return builder.getStringAttr(*string);
  if (auto *object = value.getAsObject())
    return toDictionary(*object, builder);
  if (auto *array = value.getAsArray()) {
    SmallVector<Attribute> elements;
    for (const json::Value &element : *array)
      elements.push_back(toAttribute(element, builder));
    return builder.getArrayAttr(elements);
  }
  return builder.getUnitAttr();
}

std::optional<json::Value> toJson(Attribute attribute) {
  if (auto boolean = dyn_cast_if_present<BoolAttr>(attribute))
    return json::Value(boolean.getValue());
  if (auto integer = dyn_cast_if_present<IntegerAttr>(attribute);
      integer && integer.getValue().isSignedIntN(64))
    return json::Value(integer.getInt());
  if (auto number = dyn_cast_if_present<FloatAttr>(attribute))
    return json::Value(number.getValueAsDouble());
  if (auto string = dyn_cast_if_present<StringAttr>(attribute))
    return json::Value(string.getValue());
  if (auto object = dyn_cast_if_present<DictionaryAttr>(attribute)) {
    json::Object result;
    for (NamedAttribute field : object) {
      auto value = toJson(field.getValue());
      if (!value)
        return std::nullopt;
      result[field.getName().getValue()] = std::move(*value);
    }
    return json::Value(std::move(result));
  }
  if (auto array = dyn_cast_if_present<ArrayAttr>(attribute)) {
    json::Array result;
    for (Attribute element : array) {
      auto value = toJson(element);
      if (!value)
        return std::nullopt;
      result.push_back(std::move(*value));
    }
    return json::Value(std::move(result));
  }
  if (isa_and_nonnull<UnitAttr>(attribute))
    return json::Value(nullptr);
  return std::nullopt;
}

template <typename Op>
Op createRecord(Block &block, Location loc, ArrayRef<NamedAttribute> attributes,
                bool region = false) {
  OperationState state(loc, Op::getOperationName());
  state.addAttributes(attributes);
  if (region)
    state.addRegion()->emplaceBlock();
  auto *operation = Operation::create(state);
  block.push_back(operation);
  return cast<Op>(operation);
}

template <typename Op>
void createNumberedRecord(Block &block, Location loc, Builder &builder,
                          int64_t id, const json::Object &fields) {
  createRecord<Op>(
      block, loc,
      {builder.getNamedAttr("id", builder.getI64IntegerAttr(id)),
       builder.getNamedAttr("fields", toDictionary(fields, builder))});
}

void createResourceRecord(Block &block, Location loc, Builder &builder,
                          StringRef name, StringRef kind, StringRef path,
                          int64_t byteLength, DictionaryAttr fields = {}) {
  SmallVector<NamedAttribute> attrs{
      builder.getNamedAttr("name", builder.getStringAttr(name)),
      builder.getNamedAttr("kind", builder.getStringAttr(kind)),
      builder.getNamedAttr("path", builder.getStringAttr(path)),
      builder.getNamedAttr("byte_length",
                           builder.getI64IntegerAttr(byteLength)),
  };
  if (fields)
    attrs.push_back(builder.getNamedAttr("fields", fields));
  createRecord<artifact::ResourceOp>(block, loc, attrs);
}

LogicalResult addHostInitializers(ModuleOp host, Block &packageBody,
                                  Builder &builder) {
  Location loc = UnknownLoc::get(host.getContext());
  if (auto raw =
          host->getAttrOfType<DenseI8ArrayAttr>("udonasm.raw_heap_initializer"))
    createResourceRecord(packageBody, loc, builder, "raw_heap_initializer",
                         "host_initializer", "raw-heap.bytes", raw.size());
  if (auto typed =
          host->getAttrOfType<ArrayAttr>("udonasm.typed_heap_initializers"))
    for (Attribute attribute : typed) {
      auto entry = dyn_cast<DictionaryAttr>(attribute);
      auto heap = entry ? entry.getAs<StringAttr>("heap") : StringAttr();
      auto path = entry ? entry.getAs<StringAttr>("initializer") : StringAttr();
      auto image =
          entry ? entry.getAs<DenseI8ArrayAttr>("image") : DenseI8ArrayAttr();
      if (!heap || !path || !image)
        return host.emitError("invalid physical Host initializer");
      NamedAttrList fields(entry);
      fields.erase("image");
      createResourceRecord(packageBody, loc, builder,
                           "typed_heap_initializer_" + heap.getValue().lower(),
                           "host_initializer", path.getValue(), image.size(),
                           fields.getDictionary(host.getContext()));
    }
  return success();
}

void insertModule(Block &block, ModuleOp source, StringRef name) {
  if (!source)
    return;
  auto clone = cast<ModuleOp>(source->clone());
  SymbolTable::setSymbolName(clone, name);
  block.push_back(clone);
}

std::optional<std::string> containedResourcePath(StringRef input,
                                                 StringRef resource) {
  SmallString<256> directory(sys::path::parent_path(input));
  if (directory.empty())
    directory = ".";
  SmallString<256> path(directory);
  sys::path::append(path, resource);
  SmallString<256> realDirectory, realPath;
  if (sys::fs::real_path(directory, realDirectory) ||
      sys::fs::real_path(path, realPath))
    return std::nullopt;
  auto full = sys::path::begin(realPath);
  for (StringRef directoryPart : llvm::make_range(
           sys::path::begin(realDirectory), sys::path::end(realDirectory))) {
    if (full == sys::path::end(realPath))
      return std::nullopt;
#ifdef _WIN32
    if (!directoryPart.equals_insensitive(*full))
#else
    if (directoryPart != *full)
#endif
      return std::nullopt;
    ++full;
  }
  if (full == sys::path::end(realPath) || !sys::fs::is_regular_file(realPath))
    return std::nullopt;
  return realPath.str().str();
}

} // namespace

std::string staticTensorPath(int64_t id) {
  return "static-tensors/tensor_" + std::to_string(id) + ".bytes";
}

FailureOr<std::string>
createArtifactCheckpoint(bool finalized, ModuleOp host, ModuleOp device,
                         json::Object manifest, ArrayRef<int64_t> captureSites,
                         ArrayAttr staticTensors, bool includeIntermediateIR,
                         ArrayRef<ArtifactDiagnosticIR> diagnostics,
                         artifact::AsyncBudgetMode budgetMode) {
  if (failed(verifyIssuedDeviceWork(host, manifest, finalized)))
    return failure();
  Location loc = UnknownLoc::get(host.getContext());
  Builder builder(host.getContext());
  OwningOpRef<ModuleOp> root = ModuleOp::create(loc);
  Operation *stage =
      finalized
          ? createRecord<artifact::FinalizedOp>(*root->getBody(), loc, {}, true)
                .getOperation()
          : createRecord<artifact::LinkedOp>(*root->getBody(), loc, {}, true)
                .getOperation();
  Block &stageBody = stage->getRegion(0).front();
  insertModule(stageBody, host, "host");
  insertModule(stageBody, device, "device");

  json::Array exports = std::move(*manifest.getArray("exports"));
  json::Array dispatches = std::move(*manifest.getArray("dispatch_sites"));
  json::Array materials;
  if (auto *entries = manifest.getArray("dispatch_materials"))
    materials = std::move(*entries);
  json::Array buffers;
  auto *deviceOptions = manifest.getObject("device");
  if (auto *entries = deviceOptions->getArray("buffers"))
    buffers = std::move(*entries);
  deviceOptions->erase("kernels");
  deviceOptions->erase("buffers");

  json::Array models;
  bool linkedModels = manifest.getArray("onnx_bindings") != nullptr;
  if (linkedModels)
    models = std::move(*manifest.getArray("onnx_bindings"));
  else if (auto *model = manifest.getObject("onnx_binding"))
    models.push_back(std::move(*model));
  manifest["onnx_linked_models"] = linkedModels;
  manifest["include_intermediate_ir"] = includeIntermediateIR;
  manifest["has_static_tensor_metadata"] = static_cast<bool>(staticTensors);

  auto fingerprint =
      builder.getStringAttr(*manifest.getString("public_abi_fingerprint"));
  for (StringRef field :
       {"exports", "public_abi_fingerprint", "dispatch_sites",
        "dispatch_materials", "onnx_binding", "onnx_bindings"})
    manifest.erase(field);
  auto *program = manifest.getObject("program");
  for (StringRef path : {"async_ir", "udon_async_ir", "ir"})
    program->erase(path);
  auto package = createRecord<artifact::PackageOp>(
      stageBody, loc,
      {builder.getNamedAttr("public_abi_fingerprint", fingerprint),
       builder.getNamedAttr("options", toDictionary(manifest, builder))},
      true);
  if (budgetMode == artifact::AsyncBudgetMode::Extern)
    package.setAsyncBudgetModeAttr(
        artifact::AsyncBudgetModeAttr::get(host.getContext(), budgetMode));
  Block &body = package->getRegion(0).front();
  for (const ArtifactDiagnosticIR &entry : diagnostics)
    createResourceRecord(body, loc, builder, entry.path, "diagnostic_ir",
                         entry.path, entry.byteLength);
  for (const json::Value &value : exports) {
    const auto &entry = *value.getAsObject();
    createRecord<artifact::ExportOp>(
        body, loc,
        {builder.getNamedAttr(
             "name", builder.getStringAttr(*entry.getString("public_name"))),
         builder.getNamedAttr("fields", toDictionary(entry, builder))});
  }
  for (const json::Value &value : buffers) {
    const auto &entry = *value.getAsObject();
    createNumberedRecord<artifact::BufferOp>(body, loc, builder,
                                             *entry.getInteger("id"), entry);
  }
  int64_t dispatchId = 0;
  for (auto [entries, role] :
       {std::pair{&dispatches, "site"}, std::pair{&materials, "material"}})
    for (json::Value &value : *entries) {
      json::Object entry = std::move(*value.getAsObject());
      entry["role"] = role;
      createNumberedRecord<artifact::DispatchOp>(body, loc, builder,
                                                 dispatchId++, entry);
    }
  for (int64_t id : captureSites)
    createRecord<artifact::CaptureOp>(
        body, loc, {builder.getNamedAttr("id", builder.getI64IntegerAttr(id))});
  std::map<int64_t, StringAttr> modelKeys;
  for (const json::Value &value : models) {
    const auto &entry = *value.getAsObject();
    auto key = builder.getStringAttr(*entry.getString("model_name"));
    modelKeys.try_emplace(*entry.getInteger("model_index"), key);
    createRecord<artifact::ModelOp>(
        body, loc,
        {builder.getNamedAttr("name", key),
         builder.getNamedAttr("fields", toDictionary(entry, builder))});
  }
  if (finalized && failed(addHostInitializers(host, body, builder)))
    return failure();

  if (staticTensors)
    for (Attribute attribute : staticTensors) {
      auto tensor = cast<DictionaryAttr>(attribute);
      auto id = tensor.getAs<IntegerAttr>("id").getInt();
      int64_t byteLength = tensor.getAs<IntegerAttr>("byte_length").getInt();
      std::string resourceName = "static_tensor_" + std::to_string(id);
      auto resource = builder.getStringAttr(resourceName);
      createResourceRecord(body, loc, builder, resourceName, "bytes",
                           staticTensorPath(id), byteLength);
      NamedAttrList fields(tensor);
      for (StringRef key :
           {"id", "name", "byte_length", "data", "source_id", "source_model"})
        fields.erase(key);
      SmallVector<NamedAttribute> attributes = {
          builder.getNamedAttr("id", builder.getI64IntegerAttr(id)),
          builder.getNamedAttr("name", tensor.getAs<StringAttr>("name")),
          builder.getNamedAttr("byte_length",
                               builder.getI64IntegerAttr(byteLength)),
          builder.getNamedAttr("resource", resource),
          builder.getNamedAttr("fields",
                               fields.getDictionary(host.getContext()))};
      auto modelIndex = tensor.getAs<IntegerAttr>("source_model");
      if (auto model = modelKeys.find(modelIndex ? modelIndex.getInt() : 0);
          model != modelKeys.end()) {
        attributes.push_back(builder.getNamedAttr("model", model->second));
        auto sourceId = tensor.getAs<IntegerAttr>("source_id");
        attributes.push_back(builder.getNamedAttr(
            "source_id",
            builder.getI64IntegerAttr(sourceId ? sourceId.getInt() : id)));
      }
      createRecord<artifact::StaticTensorOp>(body, loc, attributes);
    }
  if (failed(verify(*root)))
    return failure();
  std::string text;
  raw_string_ostream stream(text);
  root->print(stream);
  stream << '\n';
  return text;
}

FailureOr<ArtifactCheckpoint>
readArtifactCheckpoint(StringRef path, std::optional<bool> requireFinalized,
                       MLIRContext &context) {
  ArtifactCheckpoint result;
  result.root = parseSourceFile<ModuleOp>(path, &context);
  if (!result.root || failed(verify(*result.root)))
    return failure();
  auto &rootBody = *result.root->getBody();
  bool isSingle = llvm::hasSingleElement(rootBody);
  bool finalized = isSingle && isa<artifact::FinalizedOp>(rootBody.front());
  bool linked = isSingle && isa<artifact::LinkedOp>(rootBody.front());
  if ((!finalized && !linked) ||
      (requireFinalized && *requireFinalized != finalized)) {
    if (!requireFinalized)
      result.root->emitError("expected one linked or finalized artifact");
    else
      result.root->emitError(*requireFinalized
                                 ? "expected one finalized artifact"
                                 : "expected one linked artifact");
    return failure();
  }
  Block &body = rootBody.front().getRegion(0).front();
  for (ModuleOp module : body.getOps<ModuleOp>()) {
    if (module.getName() == "host")
      result.host = module;
    else
      result.device = module;
  }
  result.package = *body.getOps<artifact::PackageOp>().begin();
  Block &packageBody = result.package->getRegion(0).front();
  auto options = toJson(result.package->getAttr("options"));
  auto fingerprint =
      result.package->getAttrOfType<StringAttr>("public_abi_fingerprint");
  if (!options || !options->getAsObject() || !fingerprint) {
    result.package.emitError(
        "missing compiler options or public ABI fingerprint");
    return failure();
  }
  result.manifest = std::move(*options->getAsObject());
  if (result.manifest.getInteger("schema_version") != 1 ||
      !result.manifest.getObject("program") ||
      !result.manifest.getObject("device")) {
    result.package.emitError("invalid compiler options in artifact package");
    return failure();
  }
  if (failed(verifyIssuedDeviceWork(result.host, result.manifest, finalized)))
    return failure();
  bool linkedModels =
      result.manifest.getBoolean("onnx_linked_models").value_or(false);
  result.manifest.erase("onnx_linked_models");
  result.includeIntermediateIR =
      result.manifest.getBoolean("include_intermediate_ir").value_or(true);
  result.manifest.erase("include_intermediate_ir");
  auto hasStaticTensorMetadata =
      result.manifest.getBoolean("has_static_tensor_metadata");
  result.manifest.erase("has_static_tensor_metadata");
  result.manifest["public_abi_fingerprint"] = fingerprint.getValue();
  json::Array exports, buffers, dispatches, materials, models;
  StringMap<IntegerAttr> modelIndices;
  SmallDenseSet<int64_t> seenModelIndices;
  for (Operation &op : packageBody) {
    if (auto capture = dyn_cast<artifact::CaptureOp>(op)) {
      result.captureSites.push_back(capture.getId());
      continue;
    }
    if (!isa<artifact::ExportOp, artifact::BufferOp, artifact::DispatchOp,
             artifact::ModelOp>(op))
      continue;
    auto fields = toJson(op.getAttr("fields"));
    auto *object = fields ? fields->getAsObject() : nullptr;
    if (!object) {
      op.emitError("missing or invalid compiler record fields");
      return failure();
    }
    if (auto entry = dyn_cast<artifact::ExportOp>(op)) {
      if (object->getString("public_name") != entry.getName() ||
          !object->getInteger("id")) {
        op.emitError("invalid compiler export record identity");
        return failure();
      }
      exports.push_back(std::move(*fields));
    } else if (auto entry = dyn_cast<artifact::BufferOp>(op)) {
      if (object->getInteger("id") != entry.getIdAttr().getInt()) {
        op.emitError("invalid compiler buffer record identity");
        return failure();
      }
      buffers.push_back(std::move(*fields));
    } else if (auto entry = dyn_cast<artifact::ModelOp>(op)) {
      auto index =
          op.getAttrOfType<DictionaryAttr>("fields").getAs<IntegerAttr>(
              "model_index");
      if (object->getString("model_name") != entry.getName() ||
          !object->getInteger("model_index") || !index || index.getInt() < 0 ||
          !seenModelIndices.insert(index.getInt()).second) {
        op.emitError("invalid compiler model record identity");
        return failure();
      }
      modelIndices.try_emplace(entry.getName(), index);
      models.push_back(std::move(*fields));
    } else {
      auto role = object->getString("role");
      if (role != "site" && !(finalized && role == "material")) {
        op.emitError("invalid compiler dispatch record role");
        return failure();
      }
      bool material = role == "material";
      object->erase("role");
      (material ? materials : dispatches).push_back(std::move(*fields));
    }
  }
  result.manifest["exports"] = std::move(exports);
  result.manifest["dispatch_sites"] = std::move(dispatches);
  if (finalized)
    result.manifest["dispatch_materials"] = std::move(materials);
  (*result.manifest.getObject("device"))["buffers"] = std::move(buffers);
  if (linkedModels)
    result.manifest["onnx_bindings"] = std::move(models);
  else if (models.size() == 1)
    result.manifest["onnx_binding"] = std::move(models.front());
  else if (!models.empty()) {
    result.package.emitError("multiple models require linked model metadata");
    return failure();
  }

  StringMap<StringRef> resourcePaths;
  for (auto resource : packageBody.getOps<artifact::ResourceOp>()) {
    resourcePaths.try_emplace(resource.getName(), resource.getPath());
    if (resource.getKind() != "diagnostic_ir")
      continue;
    StringRef relativePath = resource.getPath();
    if (!result.includeIntermediateIR || resource.getName() != relativePath ||
        (relativePath != "frontend.recovered.mlir" &&
         relativePath != "host.static-initialized.mlir" &&
         relativePath != "host.async-runtime.mlir" &&
         relativePath != "host.udon-async.mlir")) {
      resource.emitError("invalid diagnostic IR record");
      return failure();
    }
    auto resolved = containedResourcePath(path, relativePath);
    auto expectedLength = resource.getByteLengthAttr();
    uint64_t length;
    if (!resolved || !expectedLength || sys::fs::file_size(*resolved, length) ||
        length != static_cast<uint64_t>(expectedLength.getInt())) {
      resource.emitError("missing or incomplete diagnostic IR sidecar");
      return failure();
    }
    result.diagnosticPaths.try_emplace(relativePath.str(),
                                       std::move(*resolved));
  }
  SmallVector<Attribute> tensorMetadata;
  for (auto tensor : packageBody.getOps<artifact::StaticTensorOp>()) {
    auto resource = tensor->getAttrOfType<StringAttr>("resource");
    auto fields = tensor->getAttrOfType<DictionaryAttr>("fields");
    auto relativePath =
        resource ? resourcePaths.lookup(resource.getValue()) : StringRef();
    if (relativePath.empty() || !fields) {
      tensor.emitError("missing compiler tensor metadata or sidecar");
      return failure();
    }
    auto resolved = containedResourcePath(path, relativePath);
    if (!resolved) {
      tensor.emitError("cannot resolve checkpoint-relative sidecar ")
          << relativePath;
      return failure();
    }
    result.tensorPaths.try_emplace(
        tensor.getId(),
        ArtifactTensorSidecar{relativePath.str(), std::move(*resolved)});
    NamedAttrList attrs(fields);
    for (StringRef key : {"id", "name", "byte_length"})
      attrs.set(key, tensor->getAttr(key));
    if (auto model = tensor->getAttrOfType<StringAttr>("model"))
      attrs.set("source_model", modelIndices.lookup(model.getValue()));
    if (auto id = tensor->getAttrOfType<IntegerAttr>("source_id"))
      attrs.set("source_id", id);
    tensorMetadata.push_back(attrs.getDictionary(&context));
  }
  // The ONNX frontend always declares its inventory, even for weightless
  // models. Checkpoints written before the presence flag retain that fact in
  // their model records.
  if (!tensorMetadata.empty() ||
      hasStaticTensorMetadata.value_or(!modelIndices.empty()))
    result.staticTensors = ArrayAttr::get(&context, tensorMetadata);
  return result;
}

} // namespace udoncl
