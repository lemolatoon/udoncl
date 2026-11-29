// Fold loads from Host memory no reachable code can store to.
//
// A raw global of a linked Host program is closed-world state: every store
// that can ever reach it is an operation of this module (or the completion of
// a readback this module issues). A byte range no such store can touch keeps
// its initializer for the life of the Udon instance, under every interleaving
// of export events and continuations, so a load from it is a constant. This
// is the MLIR counterpart of LLVM GlobalOpt's constant-global folding, for
// the byte memory model of `udonhl`.
//
// The flow-insensitive, field-sensitive points-to analysis of Host memory
// (VRC/Analysis/HostPointsTo.h) says which (object, offset) targets every
// address may have and which bytes of every object some store may write; a
// load whose address is exact and whose bytes no store can write reads the
// initializer.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_FOLDIMMUTABLEHOSTMEMORYPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;
namespace runtime = ::vrc::vrc;

/// Replaces `load` by the value its initializer holds, when that value has a
/// constant form. Returns whether it did.
bool foldLoad(host::LoadOp load, HostMemoryObject &object, int64_t offset) {
  host::GlobalOp global = object.global;
  Type type = load.getResult().getType();
  unsigned width = hostPointsToAccessBytes(type);
  OpBuilder builder(load);
  Location location = load.getLoc();
  Type i32 = builder.getI32Type();
  auto token = [&](Value word) -> Value {
    if (word.getType() == type)
      return word;
    if (isa<host::PtrType>(type))
      return host::IntToPtrOp::create(builder, location, type, word)
          .getResult();
    return UnrealizedConversionCastOp::create(builder, location,
                                              TypeRange{type}, ValueRange{word})
        .getResult(0);
  };
  Value replacement;
  if (auto relocations = global.getRelocations())
    for (Attribute attribute : *relocations) {
      auto relocation = host::GlobalRelocation::parse(attribute);
      if (!relocation ||
          !hostAccessesMayOverlap(HostCongruence::exact(offset), width,
                                  HostCongruence::exact(relocation->offset), 4))
        continue;
      if (relocation->offset != offset || width != 4 || type.isF32())
        return false;
      if (relocation->symbol) {
        Value address = host::AddressOfOp::create(
            builder, location, host::PtrType::get(load.getContext(), 0),
            relocation->symbol.getValue());
        if (relocation->addend)
          address = host::PtrAddOp::create(
                        builder, location, address.getType(), address,
                        arith::ConstantOp::create(
                            builder, location,
                            builder.getI32IntegerAttr(relocation->addend)))
                        .getResult();
        replacement = isa<host::PtrType>(type)
                          ? address
                          : token(host::PtrToIntOp::create(builder, location,
                                                           i32, address)
                                      .getResult());
      } else {
        OperationState state(location,
                             runtime::AssignedBufferOp::getOperationName());
        for (NamedAttribute field : relocation->assignedBuffer)
          state.addAttribute(field.getName(), field.getValue());
        state.addTypes(runtime::BufferType::get(load.getContext()));
        Value buffer = builder.create(state)->getResult(0);
        // A token is the buffer converted to its word.
        replacement = isa<runtime::BufferType>(type)
                          ? buffer
                          : token(UnrealizedConversionCastOp::create(
                                      builder, location, TypeRange{i32},
                                      ValueRange{buffer})
                                      .getResult(0));
      }
    }
  if (!replacement) {
    APInt bits(width * 8, 0);
    Attribute initial = global.getInitialValueAttr();
    if (auto bytes = dyn_cast_or_null<DenseI8ArrayAttr>(initial)) {
      for (unsigned byte = 0; byte < width; ++byte)
        bits.insertBits(static_cast<uint8_t>(bytes.asArrayRef()[offset + byte]),
                        byte * 8, 8);
    } else if (auto integer = dyn_cast_or_null<IntegerAttr>(initial)) {
      bits = integer.getValue()
                 .zextOrTrunc(*object.bytes * 8)
                 .lshr(offset * 8)
                 .zextOrTrunc(width * 8);
    } else if (auto floating = dyn_cast_or_null<FloatAttr>(initial)) {
      bits = floating.getValue()
                 .bitcastToAPInt()
                 .lshr(offset * 8)
                 .zextOrTrunc(width * 8);
    } else if (initial && !isa<UnitAttr>(initial)) {
      return false;
    }
    if (auto floating = dyn_cast<FloatType>(type)) {
      replacement = arith::ConstantOp::create(
          builder, location,
          builder.getFloatAttr(type,
                               APFloat(floating.getFloatSemantics(), bits)));
    } else if (type.isInteger(1)) {
      // The Udon lowering loads a boolean as "byte != 0".
      replacement = arith::ConstantOp::create(
          builder, location, builder.getBoolAttr(!bits.isZero()));
    } else if (isa<IntegerType>(type)) {
      replacement = arith::ConstantOp::create(
          builder, location, builder.getIntegerAttr(type, bits));
    } else {
      replacement = token(arith::ConstantOp::create(
          builder, location, builder.getIntegerAttr(i32, bits)));
    }
  }
  load.getResult().replaceAllUsesWith(replacement);
  load.erase();
  return true;
}

struct FoldImmutableHostMemoryPass
    : impl::FoldImmutableHostMemoryPassBase<FoldImmutableHostMemoryPass> {
  using FoldImmutableHostMemoryPassBase::FoldImmutableHostMemoryPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    HostPointsTo analysis(module);
    analysis.run();

    SmallVector<host::LoadOp> loads;
    module.walk([&](host::LoadOp load) {
      if (!load.getVolatile_())
        loads.push_back(load);
    });
    int64_t folded = 0;
    // Why the remaining loads stay, for `explain`.
    int64_t inexact = 0, automatic = 0, stored = 0, unrepresentable = 0;
    llvm::StringMap<int64_t> storedGlobals;
    struct Foldable {
      host::LoadOp load;
      HostMemoryObject *object;
      int64_t offset;
    };
    SmallVector<Foldable> foldable;
    for (host::LoadOp load : loads) {
      auto address = analysis.exactAddress(load.getPointer());
      unsigned width = hostPointsToAccessBytes(load.getResult().getType());
      if (!address || !width) {
        ++inexact;
        continue;
      }
      auto [object, offset] = *address;
      if (!object->global || !object->bytes || offset < 0 ||
          static_cast<uint64_t>(offset) + width > *object->bytes) {
        ++automatic;
        continue;
      }
      // A constant global is immutable by declaration.
      if (!object->global.getConstant() &&
          analysis.mayBeStored(*object, offset, width)) {
        ++stored;
        ++storedGlobals[object->global.getSymName()];
        continue;
      }
      foldable.push_back({load, object, offset});
    }
    // Folding replaces values the analysis describes, so decide first.
    for (auto &[load, object, offset] : foldable) {
      if (foldLoad(load, *object, offset))
        ++folded;
      else
        ++unrepresentable;
    }
    if (explain) {
      llvm::errs() << "fold-immutable-host-memory: folded=" << folded
                   << " address-not-exact=" << inexact
                   << " not-a-global=" << automatic
                   << " may-be-stored=" << stored
                   << " no-constant-form=" << unrepresentable << "\n";
      SmallVector<std::pair<StringRef, int64_t>> ranked;
      for (const auto &entry : storedGlobals)
        ranked.emplace_back(entry.getKey(), entry.getValue());
      llvm::sort(ranked, [](const auto &left, const auto &right) {
        return left.second != right.second ? left.second > right.second
                                           : left.first < right.first;
      });
      for (const auto &[symbol, count] : ranked)
        llvm::errs() << "  may-be-stored @" << symbol << " loads=" << count
                     << analysis.describe(symbol) << "\n";
    }
    int64_t constants = 0;
    for (const std::unique_ptr<HostMemoryObject> &object : analysis.objects())
      if (object->global && object->bytes && !object->global.getConstant() &&
          object->global.getInitialValue() && !analysis.isStored(*object)) {
        object->global.setConstant(true);
        ++constants;
      }
    foldedLoads += folded;
    constantGlobals += constants;
    // Callers alternate this pass with scalar simplification until it
    // reports nothing.
    Builder builder(module.getContext());
    module->setAttr(
        "vrc.immutable_host_memory",
        builder.getDictionaryAttr(
            {builder.getNamedAttr("constant_globals",
                                  builder.getI64IntegerAttr(constants)),
             builder.getNamedAttr("folded_loads",
                                  builder.getI64IntegerAttr(folded))}));
  }
};

} // namespace
} // namespace vrc
