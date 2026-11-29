// Place Host objects whose every access is typed in typed heaps.
//
// Every Host C object that is not a Udon variable lives in the raw heap, one
// SystemInt32Array addressed by byte offsets, where a byte access is a packed
// read-modify-write of a word. An object whose accesses all have one type
// can instead live in a Udon array of that type
// (docs/architecture/host-typed-heaps.md).
//
// The points-to analysis of Host memory (VRC/Analysis/HostPointsTo.h) lists
// every access that may reach an object and every other use of its
// addresses. An object moves only when every use of every address of it is
// traced and is a typed access, and every access that may reach it goes
// through an address that can only reach placed objects. Its address is then
// never observed as a number beyond its own bytes, so it needs no raw-heap
// address at all: an address of a placed object is its address in its typed
// heap, and every access is resolved to that heap at compile time, with no
// run-time translation. A comparison or difference of two addresses inside
// the one object, and a comparison with null, is the only way a number is
// observed: Byte heap addresses keep the order and distance of the bytes of
// an object, and element 0 is reserved, so these give the C result. A
// comparison or difference that may relate two objects, a ptrtoint with any
// other use, and every other integer use keep an object raw.
//
// The layout is derived from the access types: for an eligible object every
// offset class is accessed with one type and width, which is its partial
// struct. This stage places the objects whose every access is an i8 load or
// store, or a memcpy, memmove or memset of any size, in the Byte heap (a
// SystemByteArray), where the heap address of a byte is the object's base
// plus the byte offset, so even an address that is advanced at run time
// stays exact. A memory operation copies bytes, so it may also have its
// other end in the raw heap, as long as each end is known at compile time
// to be in one heap. The other heaps come later.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <string>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_PLACEHOSTOBJECTSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

/// The other address uses that keep an object raw, most specific first:
/// the first one an object has is its reason. An integer computed from an
/// address is returned to Udon only after it was observed as an integer, so
/// the observation comes first.
constexpr HostAddressUseReason useReasonPriority[] = {
    HostAddressUseReason::EscapeToExtern,
    HostAddressUseReason::RawHeapContract,
    HostAddressUseReason::VariadicArgument,
    HostAddressUseReason::PointerCompare,
    HostAddressUseReason::Masking,
    HostAddressUseReason::PointerToInteger,
    HostAddressUseReason::IntegerToPointer,
    HostAddressUseReason::ReturnedToUdon,
    HostAddressUseReason::IntegerUse,
    HostAddressUseReason::Unmodeled,
};

/// The Byte heap elements before the first object. Element 0 is never an
/// object address, so a null pointer is never the address of a placed
/// object, as in the raw heap, which reserves its first word.
constexpr uint64_t reservedBytes = 1;

/// One object of the module, with what the placement decided.
struct Candidate {
  HostMemoryObject *object = nullptr;
  std::string name;
  StringRef kind;
  uint64_t bytes = 0;
  /// The initializer of a global; empty when it is all zero.
  SmallVector<int8_t> image;
  /// Why it stays in the raw heap; empty while it may be placed.
  std::string reason;
  uint64_t base = 0;
};

/// The initializer bytes of `global`, or failure when the initializer is not
/// a byte image, an integer or a float.
FailureOr<SmallVector<int8_t>> initialBytes(host::GlobalOp global,
                                            uint64_t bytes) {
  SmallVector<int8_t> image(bytes, 0);
  Attribute initial = global.getInitialValueAttr();
  if (!initial || isa<UnitAttr>(initial))
    return image;
  if (auto array = dyn_cast<DenseI8ArrayAttr>(initial)) {
    if (array.size() != static_cast<int64_t>(bytes))
      return failure();
    llvm::copy(array.asArrayRef(), image.begin());
    return image;
  }
  APInt bits;
  if (auto integer = dyn_cast<IntegerAttr>(initial))
    bits = integer.getValue();
  else if (auto floating = dyn_cast<FloatAttr>(initial))
    bits = floating.getValue().bitcastToAPInt();
  else
    return failure();
  bits = bits.zextOrTrunc(bytes * 8);
  for (uint64_t byte = 0; byte < bytes; ++byte)
    image[byte] = static_cast<int8_t>(
        bits.extractBitsAsZExtValue(8, static_cast<unsigned>(byte * 8)));
  return image;
}

/// A memset, or an end of a memcpy or memmove.
bool isMemoryOperation(const HostAccessRecord &access) {
  return access.kind != HostAccessKind::Load &&
         access.kind != HostAccessKind::Store;
}

/// Why every access of `object` is not an i8 load or store or a memory
/// operation of known bytes, or empty. A memory operation copies or fills
/// bytes, which the Byte heap holds whatever their type.
std::string accessReason(const HostMemoryObject &object, uint64_t bytes) {
  if (object.accesses.empty())
    return "unaccessed";
  // A dynamic size (width 0) has no bound to check.
  for (const HostAccessRecord &access : object.accesses)
    if (access.offset.isExact() &&
        (access.offset.base < 0 ||
         static_cast<uint64_t>(access.offset.base) + access.width > bytes))
      return "out_of_bounds_access";
  // Loads and stores of different types or widths over the same bytes
  // reinterpret them: the object has no partial struct.
  for (auto [index, access] : llvm::enumerate(object.accesses))
    for (const HostAccessRecord &other :
         llvm::drop_begin(object.accesses, index + 1))
      if (!isMemoryOperation(access) && !isMemoryOperation(other) &&
          (access.type != other.type || access.width != other.width) &&
          hostAccessesMayOverlap(access.offset, access.width, other.offset,
                                 other.width))
        return "reinterpreted_access";
  for (const HostAccessRecord &access : object.accesses)
    if (!isMemoryOperation(access) &&
        (!access.type || !access.type.isInteger(8)))
      return "non_byte_access";
  return "";
}

struct PlaceHostObjectsPass
    : impl::PlaceHostObjectsPassBase<PlaceHostObjectsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // The Byte heap of a module is laid out once.
    if (module->hasAttr("vrc.byte_heap"))
      return;
    MLIRContext *context = module.getContext();
    Builder builder(context);

    // Name every alloca by its position in its function before any moves.
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      unsigned index = 0;
      function.walk([&](host::AllocaOp alloca) {
        alloca->setAttr(
            "vrc.object_name",
            builder.getStringAttr(
                (function.getSymName() + ":alloca" + Twine(index++)).str()));
      });
    }

    HostPointsTo analysis(module);
    analysis.run();

    // The globals each global's relocations name.
    llvm::DenseMap<Operation *, SmallVector<host::GlobalOp>> relocatedBy;
    for (host::GlobalOp global : module.getOps<host::GlobalOp>())
      if (auto relocations = global.getRelocations())
        for (Attribute attribute : *relocations)
          if (auto relocation = host::GlobalRelocation::parse(attribute);
              relocation && relocation->symbol)
            if (Operation *target = SymbolTable::lookupSymbolIn(
                    module, relocation->symbol.getValue()))
              relocatedBy[target].push_back(global);

    SmallVector<Candidate> candidates;
    llvm::DenseMap<HostMemoryObject *, unsigned> candidateOf;
    for (const std::unique_ptr<HostMemoryObject> &entry : analysis.objects()) {
      HostMemoryObject *object = entry.get();
      Candidate candidate;
      candidate.object = object;
      if (host::GlobalOp global = object->global) {
        // A Udon variable and storage outside the raw heap are not raw
        // objects.
        if (global->hasAttr("vrc.udon_variable") ||
            global.getAddressSpace() != 0 || global.getLinkage() != "internal")
          continue;
        candidate.name = global.getSymName().str();
        candidate.kind = "global";
        std::optional<uint64_t> bytes = global.getObjectByteSize();
        if (!bytes || !object->bytes) {
          candidate.reason = "unsized_storage";
        } else {
          candidate.bytes = *bytes;
          FailureOr<SmallVector<int8_t>> image = initialBytes(global, *bytes);
          if (failed(image))
            candidate.reason = "unserializable_initializer";
          else if (llvm::any_of(*image, [](int8_t byte) { return byte; }))
            candidate.image = std::move(*image);
        }
        if (candidate.reason.empty())
          candidate.reason = symbolReason(module, global, relocatedBy);
      } else if (auto alloca = dyn_cast<host::AllocaOp>(object->definition)) {
        candidate.name =
            alloca->getAttrOfType<StringAttr>("vrc.object_name").str();
        candidate.kind = "alloca";
        APInt size;
        if (!matchPattern(alloca.getByteSize(), m_ConstantInt(&size)) ||
            !size.isStrictlyPositive() || size.getActiveBits() > 31)
          candidate.reason = "dynamic_size";
        else
          candidate.bytes = size.getZExtValue();
      } else {
        continue;
      }
      if (candidate.reason.empty())
        candidate.reason = useReason(*object);
      if (candidate.reason.empty())
        candidate.reason = accessReason(*object, candidate.bytes);
      if (candidate.reason.empty() && object->global &&
          object->global.getRelocations())
        candidate.reason = "relocated_initializer";
      candidateOf[object] = candidates.size();
      candidates.push_back(std::move(candidate));
    }

    // An access that may reach a placed object must reach only placed
    // objects: its address is a heap address. Each end of a memory
    // operation is such an access, so either end is in one heap known at
    // compile time. Dropping one object can make the accesses of another
    // shared, so iterate.
    auto placeable = [&](HostMemoryObject *object) {
      auto found = candidateOf.find(object);
      return found != candidateOf.end() &&
             candidates[found->second].reason.empty();
    };
    bool changed;
    do {
      changed = false;
      for (Candidate &candidate : candidates) {
        if (!candidate.reason.empty())
          continue;
        auto shared = llvm::find_if(
            candidate.object->accesses, [&](const HostAccessRecord &access) {
              const HostPointsToSet &pointer =
                  analysis.pointsTo(access.pointer);
              return pointer.unknown ||
                     llvm::any_of(pointer.targets, [&](const auto &target) {
                       return !target.first || !placeable(target.first);
                     });
            });
        if (shared == candidate.object->accesses.end())
          continue;
        // A memory operation whose end may be this object or raw memory
        // would need a run-time heap choice.
        candidate.reason = !isMemoryOperation(*shared)
                               ? "shared_with_raw_memory"
                           : shared->width ? "bulk_memory_operation"
                                           : "variable_size_memory_operation";
        changed = true;
      }
    } while (changed);

    // Element 0 is reserved: no object is at the null address, so a placed
    // object's address compares with null as in C. Initialized objects come
    // next: the initial image, which starts with the reserved zero byte, is
    // one prefix.
    SmallVector<Candidate *> placed;
    for (Candidate &candidate : candidates)
      if (candidate.reason.empty() && !candidate.image.empty())
        placed.push_back(&candidate);
    uint64_t imageBytes = reservedBytes;
    for (Candidate *candidate : placed) {
      candidate->base = imageBytes;
      imageBytes += candidate->bytes;
    }
    uint64_t heapBytes = imageBytes;
    for (Candidate &candidate : candidates)
      if (candidate.reason.empty() && candidate.image.empty()) {
        candidate.base = heapBytes;
        heapBytes += candidate.bytes;
        placed.push_back(&candidate);
      }
    if (heapBytes > static_cast<uint64_t>(INT32_MAX)) {
      module.emitError("the Host Byte heap exceeds SystemInt32 indexing");
      return signalPassFailure();
    }

    for (Candidate &candidate : candidates)
      if (!candidate.reason.empty())
        candidate.object->definition->setAttr(
            "vrc.raw_heap_reason", builder.getStringAttr(candidate.reason));
    numKeptInRawHeap += candidates.size() - placed.size();
    numPlaced += placed.size();
    if (placed.empty())
      return;

    llvm::DenseMap<Operation *, uint64_t> baseOf;
    for (Candidate *candidate : placed)
      baseOf[candidate->object->definition] = candidate->base;

    // A relocated word naming a placed object holds its heap address.
    for (host::GlobalOp global : module.getOps<host::GlobalOp>()) {
      auto relocations = global.getRelocations();
      if (!relocations)
        continue;
      SmallVector<Attribute> kept;
      SmallVector<int8_t> image;
      if (auto array =
              dyn_cast_or_null<DenseI8ArrayAttr>(global.getInitialValueAttr()))
        image.assign(array.asArrayRef().begin(), array.asArrayRef().end());
      bool patched = false;
      for (Attribute attribute : *relocations) {
        auto relocation = host::GlobalRelocation::parse(attribute);
        Operation *target = relocation && relocation->symbol
                                ? SymbolTable::lookupSymbolIn(
                                      module, relocation->symbol.getValue())
                                : nullptr;
        auto base = target ? baseOf.find(target) : baseOf.end();
        if (base == baseOf.end()) {
          kept.push_back(attribute);
          continue;
        }
        // symbolReason keeps the target raw unless the holder is a byte
        // image.
        uint32_t word = static_cast<uint32_t>(base->second) +
                        static_cast<uint32_t>(relocation->addend);
        for (unsigned byte = 0; byte < 4; ++byte)
          image[relocation->offset + byte] =
              static_cast<int8_t>((word >> (byte * 8)) & 0xff);
        patched = true;
      }
      if (!patched)
        continue;
      global.setInitialValueAttr(DenseI8ArrayAttr::get(context, image));
      if (kept.empty())
        global.removeRelocationsAttr();
      else
        global.setRelocationsAttr(builder.getArrayAttr(kept));
    }

    // Accesses become Byte heap accesses. An end of a copy that reaches no
    // placed object reaches only raw memory.
    auto inByteHeap = [&](Value pointer) {
      return llvm::any_of(analysis.pointsTo(pointer).targets,
                          [&](const auto &target) {
                            return target.first && placeable(target.first);
                          });
    };
    llvm::SetVector<Operation *> accesses;
    for (Candidate *candidate : placed)
      for (const HostAccessRecord &access : candidate->object->accesses)
        accesses.insert(access.operation);
    for (Operation *operation : accesses) {
      OpBuilder rewriter(operation);
      if (auto load = dyn_cast<host::LoadOp>(operation)) {
        Value byte = host::ByteHeapLoadOp::create(rewriter, load.getLoc(),
                                                  load.getResult().getType(),
                                                  load.getPointer());
        load.getResult().replaceAllUsesWith(byte);
      } else if (auto store = dyn_cast<host::StoreOp>(operation)) {
        host::ByteHeapStoreOp::create(rewriter, store.getLoc(),
                                      store.getValue(), store.getPointer());
      } else if (auto fill = dyn_cast<host::MemsetOp>(operation)) {
        host::ByteHeapFillOp::create(rewriter, fill.getLoc(),
                                     fill.getDestination(), fill.getByteValue(),
                                     fill.getByteSize());
      } else {
        assert((isa<host::MemcpyOp, host::MemmoveOp>(operation)) &&
               "a placed object's access is a load, a store or a memory "
               "operation");
        Value destination = operation->getOperand(0);
        Value source = operation->getOperand(1);
        auto copy = host::ByteHeapCopyOp::create(rewriter, operation->getLoc(),
                                                 destination, source,
                                                 operation->getOperand(2));
        copy.setRawDestination(!inByteHeap(destination));
        copy.setRawSource(!inByteHeap(source));
      }
      operation->erase();
    }

    // Addresses become heap addresses.
    auto heapAddress = [&](Operation *at, uint64_t base) {
      OpBuilder rewriter(at);
      Value index = arith::ConstantOp::create(
          rewriter, at->getLoc(),
          rewriter.getI32IntegerAttr(static_cast<int32_t>(base)));
      return host::IntToPtrOp::create(rewriter, at->getLoc(),
                                      host::PtrType::get(context, 0), index)
          .getResult();
    };
    SmallVector<std::pair<Operation *, uint64_t>> addresses;
    module.walk([&](Operation *operation) {
      Operation *definition = operation;
      if (auto address = dyn_cast<host::AddressOfOp>(operation))
        definition = SymbolTable::lookupSymbolIn(module, address.getGlobal());
      else if (!isa<host::AllocaOp>(operation))
        return;
      if (auto base = baseOf.find(definition); base != baseOf.end())
        addresses.emplace_back(operation, base->second);
    });
    for (auto [operation, base] : addresses) {
      Value address = operation->getResult(0);
      // A lifetime marker of a heap address marks nothing.
      for (Operation *user : llvm::make_early_inc_range(address.getUsers()))
        if (isa<host::LifetimeStartOp, host::LifetimeEndOp>(user))
          user->erase();
      address.replaceAllUsesWith(heapAddress(operation, base));
      operation->erase();
    }
    for (Candidate *candidate : placed)
      if (candidate->object->global)
        candidate->object->global.erase();

    // A heap without initialized objects has no image at all.
    SmallVector<int8_t> image;
    if (imageBytes > reservedBytes)
      image.assign(reservedBytes, 0);
    image.reserve(imageBytes);
    SmallVector<Attribute> objects;
    for (Candidate *candidate : placed) {
      llvm::append_range(image, candidate->image);
      objects.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr("name", builder.getStringAttr(candidate->name)),
          builder.getNamedAttr("kind", builder.getStringAttr(candidate->kind)),
          builder.getNamedAttr(
              "base",
              builder.getI64IntegerAttr(static_cast<int64_t>(candidate->base))),
          builder.getNamedAttr("bytes",
                               builder.getI64IntegerAttr(
                                   static_cast<int64_t>(candidate->bytes))),
      }));
    }
    module->setAttr(
        "vrc.byte_heap",
        builder.getDictionaryAttr({
            builder.getNamedAttr("bytes", builder.getI64IntegerAttr(
                                              static_cast<int64_t>(heapBytes))),
            builder.getNamedAttr("initial_value",
                                 DenseI8ArrayAttr::get(context, image)),
            builder.getNamedAttr("objects", builder.getArrayAttr(objects)),
        }));
  }

  /// Why the symbol of `global` is referenced other than by an address or a
  /// relocation of a byte image, or empty.
  static std::string
  symbolReason(ModuleOp module, host::GlobalOp global,
               const llvm::DenseMap<Operation *, SmallVector<host::GlobalOp>>
                   &relocatedBy) {
    if (auto holders = relocatedBy.find(global); holders != relocatedBy.end())
      for (host::GlobalOp holder : holders->second)
        if (!isa_and_nonnull<DenseI8ArrayAttr>(holder.getInitialValueAttr()))
          return "address_in_scalar_initializer";
    auto uses = SymbolTable::getSymbolUses(global, module);
    if (!uses)
      return "symbol_referenced";
    for (const SymbolTable::SymbolUse &use : *uses)
      if (!isa<host::AddressOfOp, host::GlobalOp>(use.getUser()))
        return "symbol_referenced";
    return "";
  }

  /// The reason of the most specific address use that is not an access, or
  /// an exposure the uses do not explain, or empty.
  static std::string useReason(const HostMemoryObject &object) {
    for (HostAddressUseReason reason : useReasonPriority)
      if (llvm::any_of(object.otherUses, [&](const HostAddressUse &use) {
            return use.reason == reason;
          }))
        return stringifyHostAddressUseReason(reason).str();
    if (object.clobbered)
      return "clobbered";
    if (object.exposed)
      return "address_exposed";
    return "";
  }
};

} // namespace
} // namespace vrc
