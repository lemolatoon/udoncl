#include "ONNXStaticTensor.h"
#include "VRC/Conversion/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"

#include <vector>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DEDUPLICATEONNXSTATICTENSORSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// One record of `udoncl.static_tensors`.
struct Resource {
  DictionaryAttr record;
  IntegerAttr id;
  int64_t byteLength;
};

std::vector<char> toVector(ArrayRef<char> bytes) {
  return std::vector<char>(bytes.begin(), bytes.end());
}

/// `record` with resource id `id`, keeping the integer type of its old id.
DictionaryAttr withId(DictionaryAttr record, IntegerAttr old, int64_t id) {
  NamedAttrList fields(record);
  fields.set("id", IntegerAttr::get(old.getType(), id));
  return fields.getDictionary(record.getContext());
}

struct DeduplicateONNXStaticTensorsPass
    : impl::DeduplicateONNXStaticTensorsPassBase<
          DeduplicateONNXStaticTensorsPass> {
  using Base::Base;

  /// The payload of `resource`: its inline data, otherwise its file in the
  /// static data directory.
  FailureOr<std::vector<char>> payload(ModuleOp module,
                                       const Resource &resource) {
    if (auto data = resource.record.getAs<DenseElementsAttr>("data"))
      if (isStaticTensorRepresentable(data))
        return toVector(staticTensorBytes(data));
    if (!staticDataDirectory.empty()) {
      auto buffer = llvm::MemoryBuffer::getFile(
          staticTensorPayloadPath(staticDataDirectory, resource.id.getInt()),
          /*IsText=*/false, /*RequiresNullTerminator=*/false);
      if (buffer)
        return std::vector<char>((*buffer)->getBufferStart(),
                                 (*buffer)->getBufferEnd());
    }
    module.emitError() << "static tensor " << resource.id.getInt()
                       << " has no inline data and no static data directory "
                          "holds its payload";
    return failure();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto records = module->getAttrOfType<ArrayAttr>(onnxStaticTensorsAttr);
    if (!records) {
      module.emitError("static tensor deduplication requires ONNX initializer "
                       "externalization");
      return signalPassFailure();
    }
    SmallVector<Resource> resources;
    llvm::DenseMap<int64_t, unsigned> indexOfId;
    for (Attribute attribute : records) {
      auto record = dyn_cast<DictionaryAttr>(attribute);
      auto id = record ? record.getAs<IntegerAttr>("id") : IntegerAttr();
      auto byteLength =
          record ? record.getAs<IntegerAttr>("byte_length") : IntegerAttr();
      if (!id || !byteLength || !record.getAs<StringAttr>("sha256") ||
          !record.getAs<StringAttr>("layout") ||
          !indexOfId.try_emplace(id.getInt(), resources.size()).second) {
        module.emitError("static tensor record is malformed");
        return signalPassFailure();
      }
      resources.push_back({record, id, byteLength.getInt()});
    }
    SmallVector<func::FuncOp> declarations;
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      auto record =
          function->getAttrOfType<DictionaryAttr>(onnxStaticTensorAttr);
      if (!record)
        continue;
      auto id = record.getAs<IntegerAttr>("id");
      if (!id || !indexOfId.contains(id.getInt())) {
        function.emitError()
            << "static tensor declaration reads unrecorded resource "
            << (id ? id.getInt() : -1);
        return signalPassFailure();
      }
      declarations.push_back(function);
    }

    // Records with one layout, length and hash are candidates. A hash is
    // only evidence: a candidate shares a resource after its bytes compare
    // equal, so each key keeps every distinct payload seen with it.
    SmallVector<unsigned> owner(resources.size());
    llvm::StringMap<SmallVector<unsigned, 1>> candidates;
    // Payloads live in std::vector so a loaded one stays put while the
    // cache grows.
    llvm::DenseMap<unsigned, std::vector<char>> payloads;
    auto loaded = [&](unsigned index) -> FailureOr<ArrayRef<char>> {
      auto found = payloads.find(index);
      if (found == payloads.end()) {
        FailureOr<std::vector<char>> bytes = payload(module, resources[index]);
        if (failed(bytes))
          return failure();
        found = payloads.try_emplace(index, std::move(*bytes)).first;
      }
      return ArrayRef<char>(found->second);
    };
    bool shared = false;
    for (auto [index, resource] : llvm::enumerate(resources)) {
      owner[index] = index;
      std::string key =
          (resource.record.getAs<StringAttr>("layout").getValue() + "\n" +
           Twine(resource.byteLength) + "\n" +
           resource.record.getAs<StringAttr>("sha256").getValue())
              .str();
      SmallVector<unsigned, 1> &distinct = candidates[key];
      for (unsigned earlier : distinct) {
        FailureOr<ArrayRef<char>> mine = loaded(index);
        if (failed(mine))
          return signalPassFailure();
        FailureOr<ArrayRef<char>> theirs = loaded(earlier);
        if (failed(theirs))
          return signalPassFailure();
        if (*mine == *theirs) {
          owner[index] = earlier;
          break;
        }
      }
      if (owner[index] == index) {
        distinct.push_back(index);
        continue;
      }
      shared = true;
    }
    payloads.clear();
    if (!shared)
      return;

    // The surviving resources are renumbered contiguously in record order;
    // a shared one takes the id of the resource it reads.
    SmallVector<int64_t> renumbered(resources.size());
    int64_t next = 0;
    for (auto [index, resource] : llvm::enumerate(resources))
      renumbered[index] =
          owner[index] == index ? next++ : renumbered[owner[index]];

    if (!staticDataDirectory.empty()) {
      // Shared payloads are dropped first. Moving the others through a
      // temporary name keeps a renumbered file from replacing one that has
      // not moved yet.
      SmallVector<std::pair<std::string, std::string>> moves;
      for (auto [index, resource] : llvm::enumerate(resources)) {
        std::string path =
            staticTensorPayloadPath(staticDataDirectory, resource.id.getInt());
        if (owner[index] != index) {
          if (std::error_code error = llvm::sys::fs::remove(path)) {
            module.emitError() << "cannot remove shared static tensor payload "
                               << path << ": " << error.message();
            return signalPassFailure();
          }
          continue;
        }
        if (renumbered[index] == resource.id.getInt() ||
            !llvm::sys::fs::exists(path))
          continue;
        std::string moving = path + ".renumbered";
        if (std::error_code error = llvm::sys::fs::rename(path, moving)) {
          module.emitError() << "cannot renumber static tensor payload " << path
                             << ": " << error.message();
          return signalPassFailure();
        }
        moves.emplace_back(
            std::move(moving),
            staticTensorPayloadPath(staticDataDirectory, renumbered[index]));
      }
      for (auto &[from, to] : moves)
        if (std::error_code error = llvm::sys::fs::rename(from, to)) {
          module.emitError() << "cannot renumber static tensor payload " << to
                             << ": " << error.message();
          return signalPassFailure();
        }
    }

    SmallVector<Attribute> kept;
    for (auto [index, resource] : llvm::enumerate(resources))
      if (owner[index] == index)
        kept.push_back(withId(resource.record, resource.id, renumbered[index]));
    module->setAttr(onnxStaticTensorsAttr,
                    ArrayAttr::get(module.getContext(), kept));
    // Every declaration keeps its type and value and reads the resource that
    // now holds its bytes.
    for (func::FuncOp declaration : declarations) {
      auto record =
          declaration->getAttrOfType<DictionaryAttr>(onnxStaticTensorAttr);
      auto id = record.getAs<IntegerAttr>("id");
      declaration->setAttr(
          onnxStaticTensorAttr,
          withId(record, id, renumbered[indexOfId.lookup(id.getInt())]));
    }
  }
};
} // namespace
} // namespace vrc
