#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"

#include <cstdlib>
#include <numeric>

using namespace mlir;

namespace vrc {
namespace host = ::vrc::udonhl;
namespace runtime = ::vrc::vrc;

HostCongruence HostCongruence::normalized(int64_t base, uint64_t stride) {
  if (stride == 0)
    return {base, 0};
  int64_t modulus = static_cast<int64_t>(stride);
  int64_t reduced = base % modulus;
  return {reduced < 0 ? reduced + modulus : reduced, stride};
}

HostCongruence HostCongruence::join(const HostCongruence &other) const {
  uint64_t distance =
      base > other.base
          ? static_cast<uint64_t>(base) - static_cast<uint64_t>(other.base)
          : static_cast<uint64_t>(other.base) - static_cast<uint64_t>(base);
  return normalized(base, std::gcd(std::gcd(stride, other.stride), distance));
}

HostCongruence HostCongruence::add(const HostCongruence &other) const {
  return normalized(base + other.base, std::gcd(stride, other.stride));
}

HostCongruence HostCongruence::negate() const {
  return normalized(-base, stride);
}

HostCongruence HostCongruence::multiply(int64_t factor) const {
  uint64_t magnitude = factor < 0 ? static_cast<uint64_t>(-factor)
                                  : static_cast<uint64_t>(factor);
  return normalized(base * factor, stride * magnitude);
}

void HostCongruence::print(llvm::raw_ostream &os) const {
  os << base;
  if (!isExact())
    os << " + " << stride << "*i";
}

bool hostAccessesMayOverlap(HostCongruence left, uint64_t width,
                            HostCongruence right, uint64_t otherWidth) {
  uint64_t stride = std::gcd(left.stride, right.stride);
  if (stride == 0)
    return left.base < right.base + static_cast<int64_t>(otherWidth) &&
           right.base < left.base + static_cast<int64_t>(width);
  if (width >= stride || otherWidth >= stride)
    return true;
  int64_t modulus = static_cast<int64_t>(stride);
  int64_t distance = (right.base - left.base) % modulus;
  if (distance < 0)
    distance += modulus;
  // `right` starts `distance` bytes after `left`, or `stride - distance`
  // bytes before it.
  return static_cast<uint64_t>(distance) < width ||
         stride - static_cast<uint64_t>(distance) < otherWidth;
}

unsigned hostPointsToAccessBytes(Type type) {
  if (isa<host::PtrType, runtime::BufferType, runtime::EventType>(type))
    return 4;
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth() == 1 ? 1 : integer.getWidth() / 8;
  if (type.isF32())
    return 4;
  if (type.isF64())
    return 8;
  return 0;
}

bool HostPointsToSet::addressesObjects() const {
  return llvm::any_of(targets, [](const auto &target) { return target.first; });
}

bool HostPointsToSet::join(HostMemoryObject *object, HostCongruence offset) {
  for (auto &target : targets)
    if (target.first == object) {
      HostCongruence joined = target.second.join(offset);
      if (joined == target.second)
        return false;
      target.second = joined;
      return true;
    }
  targets.emplace_back(object, offset);
  return true;
}

bool HostPointsToSet::join(const HostPointsToSet &other) {
  bool changed = other.unknown && !unknown;
  unknown |= other.unknown;
  for (const auto &target : other.targets)
    changed |= join(target.first, target.second);
  return changed;
}

namespace {
/// The defined function a `udonhl.call` with the normal policy calls, which
/// the analysis follows like a `func.call`. A call that may suspend keeps
/// its arguments in the frame of the suspended callee, and a recursive one
/// has no single activation; their arguments escape.
func::FuncOp followedCallee(ModuleOp module, host::CallOp call) {
  auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
  if (!callee || callee.isExternal() ||
      call.getCallPolicy() != host::CallPolicy::Normal)
    return {};
  return callee;
}

bool carriesAddress(Type type) {
  if (isa<host::PtrType>(type))
    return cast<host::PtrType>(type).getAddressSpace() == 0;
  return isa<IntegerType>(type) || type.isIndex();
}
} // namespace

HostPointsTo::HostPointsTo(ModuleOp module) : module(module) {}

bool HostPointsTo::isStored(const HostMemoryObject &object) const {
  return object.clobbered || (object.exposed && unknownStore) ||
         !object.stores.empty();
}

HostMemoryObject *HostPointsTo::lookup(Operation *definition) const {
  return objectOf.lookup(definition);
}

void HostPointsTo::run() {
  for (host::GlobalOp global : module.getOps<host::GlobalOp>())
    objectFor(global.getOperation());
  // The transfer functions are monotone over a lattice of finite height:
  // an offset only widens to a coarser congruence class.
  do {
    changed = false;
    for (func::FuncOp function : module.getOps<func::FuncOp>())
      if (!function.isExternal())
        visit(function);
    propagateExposure();
  } while (changed);
  recordUses();
}

StringRef stringifyHostAddressUseReason(HostAddressUseReason reason) {
  switch (reason) {
  case HostAddressUseReason::EscapeToExtern:
    return "escape_to_extern";
  case HostAddressUseReason::ReturnedToUdon:
    return "returned_to_udon";
  case HostAddressUseReason::RawHeapContract:
    return "raw_heap_contract";
  case HostAddressUseReason::VariadicArgument:
    return "variadic_argument";
  case HostAddressUseReason::PointerCompare:
    return "pointer_compare";
  case HostAddressUseReason::SameObjectCompare:
    return "same_object_compare";
  case HostAddressUseReason::SameObjectDifference:
    return "same_object_difference";
  case HostAddressUseReason::PointerToInteger:
    return "pointer_to_integer";
  case HostAddressUseReason::IntegerToPointer:
    return "integer_to_pointer";
  case HostAddressUseReason::Masking:
    return "masking";
  case HostAddressUseReason::IntegerUse:
    return "integer_use";
  case HostAddressUseReason::Unmodeled:
    return "unmodeled_operation";
  }
  llvm_unreachable("unknown address use reason");
}

/// Every operand of a defined function that may hold an address is either
/// an access, a flow the propagation followed, or another use.
void HostPointsTo::recordUses() {
  for (const std::unique_ptr<HostMemoryObject> &object : storage) {
    object->accesses.clear();
    object->otherUses.clear();
  }
  for (func::FuncOp function : module.getOps<func::FuncOp>()) {
    if (function.isExternal())
      continue;
    function.walk([&](Operation *operation) {
      for (OpOperand &operand : operation->getOpOperands()) {
        const HostPointsToSet &info = pointsTo(operand.get());
        if (info.addressesObjects())
          recordUse(function, operand, info);
      }
    });
  }
}

void HostPointsTo::recordUse(func::FuncOp function, OpOperand &operand,
                             const HostPointsToSet &info) {
  Operation *operation = operand.getOwner();
  unsigned index = operand.getOperandNumber();
  auto access = [&](HostAccessKind kind, uint64_t width, Type type) {
    for (const auto &[object, offset] : info.targets)
      if (object)
        object->accesses.push_back(
            {operation, kind, operand.get(), offset, width, type});
  };
  auto other = [&](HostAddressUseReason reason) {
    for (const auto &[object, offset] : info.targets)
      if (object)
        object->otherUses.push_back({operation, reason});
  };
  auto constantBytes = [](Value bytes) -> uint64_t {
    APInt constant;
    if (matchPattern(bytes, m_ConstantInt(&constant)) &&
        constant.isStrictlyPositive() && constant.getActiveBits() <= 63)
      return constant.getZExtValue();
    return 0;
  };
  auto addressType = [](Type type) {
    return isa<host::PtrType>(type) &&
           cast<host::PtrType>(type).getAddressSpace() == 0;
  };

  if (auto load = dyn_cast<host::LoadOp>(operation)) {
    Type type = load.getResult().getType();
    return access(HostAccessKind::Load, hostPointsToAccessBytes(type), type);
  }
  if (auto store = dyn_cast<host::StoreOp>(operation)) {
    Type type = store.getValue().getType();
    if (index == 1)
      return access(HostAccessKind::Store, hostPointsToAccessBytes(type), type);
    // A stored address is followed into the store records.
    return;
  }
  if (auto fill = dyn_cast<host::MemsetOp>(operation)) {
    if (index == 0)
      return access(HostAccessKind::Fill, constantBytes(fill.getByteSize()),
                    Type());
    return other(HostAddressUseReason::IntegerUse);
  }
  if (isa<host::MemcpyOp, host::MemmoveOp>(operation)) {
    if (index == 2)
      return other(HostAddressUseReason::IntegerUse);
    return access(index == 0 ? HostAccessKind::CopyTo
                             : HostAccessKind::CopyFrom,
                  constantBytes(operation->getOperand(2)), Type());
  }
  if (isa<host::PtrAddOp, host::LifetimeStartOp, host::LifetimeEndOp>(
          operation))
    return;
  if (isa<arith::SelectOp>(operation)) {
    if (index == 0)
      other(HostAddressUseReason::IntegerUse);
    return;
  }
  if (auto branch = dyn_cast<BranchOpInterface>(operation)) {
    if (!branch.getSuccessorBlockArgument(index))
      other(HostAddressUseReason::IntegerUse);
    return;
  }
  if (auto call = dyn_cast<func::CallOp>(operation)) {
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (callee && !callee.isExternal())
      return;
    return other(HostAddressUseReason::EscapeToExtern);
  }
  if (auto call = dyn_cast<host::CallOp>(operation))
    if (followedCallee(module, call))
      return;
  if (isa<host::CallOp, host::ExternCallOp>(operation))
    return other(HostAddressUseReason::EscapeToExtern);
  if (isa<func::ReturnOp>(operation)) {
    if (function.isPublic())
      other(HostAddressUseReason::ReturnedToUdon);
    return;
  }
  if (isa<runtime::BufferUploadOp, runtime::BufferReadbackOp,
          runtime::BufferFillOp, host::StringFromUtf16Op, host::RawWordIndexOp,
          host::CheckedAssignedBufferResolveOp>(operation))
    return other(HostAddressUseReason::RawHeapContract);
  if (isa<host::VaStackSetOp>(operation))
    return other(HostAddressUseReason::VariadicArgument);
  if (isSameObjectCompare(operation))
    return other(HostAddressUseReason::SameObjectCompare);
  if (isa<arith::CmpIOp, host::RefCmpOp>(operation))
    return other(HostAddressUseReason::PointerCompare);
  if (isSameObjectDifference(operation))
    return other(HostAddressUseReason::SameObjectDifference);
  if (auto toInteger = dyn_cast<host::PtrToIntOp>(operation)) {
    // The integer is followed like the address; when it is only compared
    // or subtracted within one object, those uses say all it observes.
    Value integer = toInteger.getResult();
    if (!integer.use_empty() &&
        llvm::all_of(integer.getUsers(), [&](Operation *user) {
          return isSameObjectCompare(user) || isSameObjectDifference(user);
        }))
      return;
    return other(HostAddressUseReason::PointerToInteger);
  }
  if (isa<host::IntToPtrOp>(operation))
    return other(HostAddressUseReason::IntegerToPointer);
  if (isa<arith::AndIOp, arith::TruncIOp>(operation))
    return other(HostAddressUseReason::Masking);
  if (isa<UnrealizedConversionCastOp>(operation) &&
      operation->getNumResults() == 1 &&
      addressType(operation->getResult(0).getType()) &&
      addressType(operand.get().getType()))
    return;
  if (operation->getDialect() &&
      isa<arith::ArithDialect>(operation->getDialect()))
    return other(HostAddressUseReason::IntegerUse);
  other(HostAddressUseReason::Unmodeled);
}

bool HostPointsTo::withinOneObject(Operation *operation, bool allowNull) const {
  HostMemoryObject *object = nullptr;
  for (Value operand : operation->getOperands()) {
    const HostPointsToSet &info = pointsTo(operand);
    if (info.unknown || info.targets.empty())
      return false;
    for (const auto &[target, offset] : info.targets) {
      if (!target) {
        if (!allowNull || !(offset == HostCongruence::exact(0)))
          return false;
        continue;
      }
      if (object && object != target)
        return false;
      object = target;
    }
  }
  return object != nullptr;
}

bool HostPointsTo::isSameObjectCompare(Operation *operation) const {
  return isa<arith::CmpIOp>(operation) &&
         withinOneObject(operation, /*allowNull=*/true);
}

bool HostPointsTo::isSameObjectDifference(Operation *operation) const {
  return isa<arith::SubIOp>(operation) &&
         withinOneObject(operation, /*allowNull=*/false);
}

std::optional<std::pair<HostMemoryObject *, int64_t>>
HostPointsTo::exactAddress(Value value) const {
  const HostPointsToSet &info = pointsTo(value);
  if (info.unknown || info.targets.size() != 1 || !info.targets[0].first ||
      !info.targets[0].second.isExact())
    return std::nullopt;
  return std::make_pair(info.targets[0].first, info.targets[0].second.base);
}

bool HostPointsTo::mayBeStored(const HostMemoryObject &object, int64_t offset,
                               uint64_t width) const {
  if (object.clobbered || (object.exposed && unknownStore))
    return true;
  return llvm::any_of(object.stores, [&](const HostStoreRecord &store) {
    return hostAccessesMayOverlap(HostCongruence::exact(offset), width,
                                  store.offset, store.width);
  });
}

std::string HostPointsTo::describe(StringRef symbol) const {
  Operation *definition = SymbolTable::lookupSymbolIn(module, symbol);
  HostMemoryObject *object = definition ? objectOf.lookup(definition) : nullptr;
  if (!object)
    return "";
  std::string text;
  llvm::raw_string_ostream stream(text);
  stream << (object->clobbered ? " clobbered" : "")
         << (object->exposed ? " exposed" : "")
         << (object->exposed && unknownStore ? " unknown-store" : "")
         << " stores=" << object->stores.size();
  return text;
}

HostMemoryObject *HostPointsTo::objectFor(Operation *definition) {
  auto [entry, inserted] = objectOf.try_emplace(definition, nullptr);
  if (!inserted)
    return entry->second;
  auto object = std::make_unique<HostMemoryObject>();
  object->definition = definition;
  if (auto global = dyn_cast<host::GlobalOp>(definition)) {
    object->global = global;
    // Only an internal global is closed-world state.
    if (global.getLinkage() == "internal" && global.getAddressSpace() == 0)
      object->bytes = global.getObjectByteSize();
    else
      object->clobbered = true;
  }
  entry->second = object.get();
  storage.push_back(std::move(object));
  return entry->second;
}

const HostPointsToSet &HostPointsTo::pointsTo(Value value) const {
  auto found = infos.find(value);
  return found == infos.end() ? none : found->second;
}

void HostPointsTo::join(Value value, const HostPointsToSet &info) {
  // `info` may live in the map the insertion below rehashes.
  HostPointsToSet incoming = info;
  if (infos[value].join(incoming))
    changed = true;
}

void HostPointsTo::expose(const HostPointsToSet &info) {
  for (const auto &target : info.targets)
    if (target.first && !target.first->exposed) {
      target.first->exposed = true;
      changed = true;
    }
}

/// An exposed object hands out every address stored in it, and the
/// addresses its initializer relocates.
void HostPointsTo::propagateExposure() {
  for (const std::unique_ptr<HostMemoryObject> &object : storage) {
    if (!object->exposed)
      continue;
    for (const HostStoreRecord &store : object->stores)
      expose(store.content);
    if (object->global)
      expose(initialContent(*object, HostCongruence::any(), 1));
  }
}

/// What the initializer holds in the bytes an access may read. Automatic
/// storage has no initial content: reading it before a store is undefined.
HostPointsToSet HostPointsTo::initialContent(HostMemoryObject &object,
                                             HostCongruence offset,
                                             uint64_t width) {
  HostPointsToSet info;
  if (!object.global)
    return info;
  if (auto relocations = object.global.getRelocations())
    for (Attribute attribute : *relocations) {
      auto relocation = host::GlobalRelocation::parse(attribute);
      if (!relocation ||
          !hostAccessesMayOverlap(offset, width,
                                  HostCongruence::exact(relocation->offset), 4))
        continue;
      bool whole =
          offset.isExact() && width == 4 && offset.base == relocation->offset;
      HostPointsToSet word;
      if (relocation->symbol) {
        if (Operation *target = SymbolTable::lookupSymbolIn(
                module, relocation->symbol.getValue()))
          word.join(objectFor(target),
                    HostCongruence::exact(relocation->addend));
        else
          word = HostPointsToSet::lost();
      } else {
        word = HostPointsToSet::anyInteger();
      }
      // The access reads exactly this word, or it also reads plain bytes.
      if (whole)
        return word;
      info.join(word);
    }
  info.join(nullptr, HostCongruence::any());
  return info;
}

HostPointsToSet HostPointsTo::loaded(const HostPointsToSet &pointer,
                                     uint64_t width) {
  if (pointer.unknown)
    return HostPointsToSet::lost();
  HostPointsToSet result;
  for (const auto &[object, offset] : pointer.targets) {
    if (!object)
      continue;
    if (object->clobbered || (object->exposed && unknownStore))
      return HostPointsToSet::lost();
    result.join(initialContent(*object, offset, width));
    for (const HostStoreRecord &store : object->stores)
      if (hostAccessesMayOverlap(offset, width, store.offset, store.width))
        result.join(store.content);
  }
  if (result.targets.empty())
    result = HostPointsToSet::anyInteger();
  return result;
}

void HostPointsTo::stored(const HostPointsToSet &pointer, uint64_t width,
                          const HostPointsToSet &content) {
  if (pointer.unknown) {
    // The store lands in some exposed object, which then holds `content`.
    if (!unknownStore) {
      unknownStore = true;
      changed = true;
    }
    expose(content);
  }
  for (const auto &[object, offset] : pointer.targets) {
    if (!object)
      continue;
    auto record = llvm::find_if(object->stores, [&](const HostStoreRecord &s) {
      return s.offset == offset && s.width == width;
    });
    if (record == object->stores.end()) {
      object->stores.push_back({offset, width, content});
      changed = true;
    } else if (record->content.join(content)) {
      changed = true;
    }
  }
}

/// A store of `bytes` bytes, or of an unknown amount when it is not a
/// constant.
void HostPointsTo::storedRange(const HostPointsToSet &pointer, Value bytes,
                               const HostPointsToSet &content) {
  APInt constant;
  if (matchPattern(bytes, m_ConstantInt(&constant)) &&
      constant.isStrictlyPositive()) {
    stored(pointer, constant.getZExtValue(), content);
    return;
  }
  HostPointsToSet anywhere;
  anywhere.unknown = pointer.unknown;
  for (const auto &target : pointer.targets)
    anywhere.join(target.first, HostCongruence::any());
  stored(anywhere, 1, content);
}

/// Everything the objects `pointer` may address can hold.
HostPointsToSet HostPointsTo::contentOf(const HostPointsToSet &pointer) {
  HostPointsToSet anywhere;
  anywhere.unknown = pointer.unknown;
  for (const auto &target : pointer.targets)
    anywhere.join(target.first, HostCongruence::any());
  return loaded(anywhere, 1);
}

/// An operation the analysis does not model was handed `info`: it may
/// keep the addresses and store through them.
void HostPointsTo::escape(const HostPointsToSet &info) {
  if (!info.unknown && !info.addressesObjects())
    return;
  expose(info);
  if (!unknownStore) {
    unknownStore = true;
    changed = true;
  }
  for (const auto &target : info.targets)
    if (target.first && !target.first->clobbered) {
      target.first->clobbered = true;
      changed = true;
    }
}

HostPointsToSet HostPointsTo::sum(const HostPointsToSet &left,
                                  const HostPointsToSet &right, bool subtract) {
  if (left.unknown || right.unknown) {
    // Lost plus an offset stays inside an exposed object; an address
    // combined with something lost is itself lost.
    expose(left);
    expose(right);
    return HostPointsToSet::lost();
  }
  HostPointsToSet result;
  for (const auto &[leftObject, leftOffset] : left.targets)
    for (const auto &[rightObject, rightOffset] : right.targets) {
      if (leftObject && rightObject) {
        // The distance of two addresses is an integer; their sum is not
        // an address the analysis follows.
        if (!subtract) {
          expose(left);
          expose(right);
          return HostPointsToSet::lost();
        }
        result.join(nullptr, HostCongruence::any());
      } else if (rightObject && subtract) {
        expose(right);
        return HostPointsToSet::lost();
      } else {
        result.join(
            leftObject ? leftObject : rightObject,
            leftOffset.add(subtract ? rightOffset.negate() : rightOffset));
      }
    }
  return result;
}

HostPointsToSet HostPointsTo::transfer(Operation *operation) {
  if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
    if (auto value = dyn_cast<IntegerAttr>(constant.getValue()))
      if (value.getValue().getSignificantBits() <= 64)
        return HostPointsToSet::integer(
            HostCongruence::exact(value.getValue().getSExtValue()));
    return HostPointsToSet::anyInteger();
  }
  if (auto address = dyn_cast<host::AddressOfOp>(operation)) {
    Operation *global =
        SymbolTable::lookupSymbolIn(module, address.getGlobal());
    HostPointsToSet info;
    if (global)
      info.join(objectFor(global), HostCongruence::exact(0));
    else
      info = HostPointsToSet::lost();
    return info;
  }
  if (isa<host::RawMemoryArrayOp>(operation)) {
    // The raw heap array reaches every raw object: an extern handed it may
    // read and write any of them.
    for (const std::unique_ptr<HostMemoryObject> &object : storage)
      if (!object->exposed) {
        object->exposed = true;
        changed = true;
      }
    return HostPointsToSet::lost();
  }
  if (isa<host::AllocaOp>(operation)) {
    HostPointsToSet info;
    info.join(objectFor(operation), HostCongruence::exact(0));
    return info;
  }
  if (isa<host::PtrAddOp, arith::AddIOp>(operation))
    return sum(pointsTo(operation->getOperand(0)),
               pointsTo(operation->getOperand(1)), /*subtract=*/false);
  if (isa<arith::SubIOp>(operation))
    return sum(pointsTo(operation->getOperand(0)),
               pointsTo(operation->getOperand(1)), /*subtract=*/true);
  if (isa<host::PtrToIntOp, host::IntToPtrOp, UnrealizedConversionCastOp,
          arith::ExtUIOp, arith::ExtSIOp, arith::IndexCastOp,
          arith::IndexCastUIOp>(operation) &&
      operation->getNumOperands() == 1)
    return pointsTo(operation->getOperand(0));
  if (auto select = dyn_cast<arith::SelectOp>(operation)) {
    HostPointsToSet info = pointsTo(select.getTrueValue());
    info.join(pointsTo(select.getFalseValue()));
    return info;
  }
  if (auto load = dyn_cast<host::LoadOp>(operation)) {
    unsigned width = hostPointsToAccessBytes(load.getResult().getType());
    HostPointsToSet pointer = pointsTo(load.getPointer());
    if (!width) {
      escape(pointer);
      return HostPointsToSet::lost();
    }
    return loaded(pointer, width);
  }
  if (isa<arith::MulIOp, arith::ShLIOp>(operation)) {
    const HostPointsToSet &left = pointsTo(operation->getOperand(0));
    const HostPointsToSet &right = pointsTo(operation->getOperand(1));
    if (!left.unknown && !right.unknown && !left.addressesObjects() &&
        !right.addressesObjects() && left.targets.size() == 1 &&
        right.targets.size() == 1) {
      HostCongruence a = left.targets[0].second, b = right.targets[0].second;
      if (isa<arith::ShLIOp>(operation)) {
        if (b.isExact() && b.base >= 0 && b.base < 31)
          return HostPointsToSet::integer(a.multiply(int64_t{1} << b.base));
      } else if (b.isExact() && std::abs(b.base) < (int64_t{1} << 31)) {
        return HostPointsToSet::integer(a.multiply(b.base));
      } else if (a.isExact() && std::abs(a.base) < (int64_t{1} << 31)) {
        return HostPointsToSet::integer(b.multiply(a.base));
      }
      return HostPointsToSet::anyInteger();
    }
  }
  if (auto mask = dyn_cast<arith::AndIOp>(operation)) {
    // The mask of integers is a multiple of every power of two that divides
    // either of them: `(i << 2) & 60` is a multiple of 4.
    const HostPointsToSet &left = pointsTo(mask.getLhs());
    const HostPointsToSet &right = pointsTo(mask.getRhs());
    if (!left.unknown && !right.unknown && !left.addressesObjects() &&
        !right.addressesObjects() && left.targets.size() == 1 &&
        right.targets.size() == 1) {
      HostCongruence a = left.targets[0].second, b = right.targets[0].second;
      if (a.isExact() && b.isExact())
        return HostPointsToSet::integer(HostCongruence::exact(a.base & b.base));
      // The largest power of two that divides every value of a congruence;
      // 0 for the single value 0.
      auto divisor = [](HostCongruence value) -> uint64_t {
        uint64_t common =
            std::gcd(value.stride, static_cast<uint64_t>(std::abs(value.base)));
        return common & (~common + 1);
      };
      uint64_t power = std::max(divisor(a), divisor(b));
      if ((a.isExact() && a.base == 0) || (b.isExact() && b.base == 0))
        return HostPointsToSet::integer(HostCongruence::exact(0));
      return HostPointsToSet::integer(power > 1 && power <= (uint64_t{1} << 31)
                                          ? HostCongruence{0, power}
                                          : HostCongruence::any());
    }
  }
  if (isa<arith::AndIOp, arith::TruncIOp>(operation)) {
    // Masking keeps an address inside its object.
    HostPointsToSet info;
    for (Value operand : operation->getOperands()) {
      const HostPointsToSet &operandInfo = pointsTo(operand);
      info.unknown |= operandInfo.unknown;
      for (const auto &target : operandInfo.targets)
        info.join(target.first, HostCongruence::any());
    }
    info.join(nullptr, HostCongruence::any());
    return info;
  }
  if (isa<arith::CmpIOp, arith::CmpFOp, runtime::AssignedBufferOp,
          runtime::StaticBufferOp, memref::LoadOp>(operation))
    return HostPointsToSet::anyInteger();
  // A variadic argument holds what some variadic call stored.
  if (isa<host::VaStackGetOp>(operation))
    return vaStack;
  // Any other computation: an address that enters it is no longer
  // followed, and an operation with effects may also store through it.
  bool lost = false;
  bool pure = isMemoryEffectFree(operation);
  for (Value operand : operation->getOperands()) {
    HostPointsToSet info = pointsTo(operand);
    if (info.unknown || info.addressesObjects()) {
      if (pure)
        expose(info);
      else
        escape(info);
      lost = true;
    }
  }
  return lost ? HostPointsToSet::lost() : HostPointsToSet::anyInteger();
}

void HostPointsTo::visit(func::FuncOp function) {
  // An export is called from Udon, which holds no Host address: its
  // integer parameters are plain integers.
  if (function.isPublic())
    for (BlockArgument argument : function.getArguments())
      join(argument, isa<host::PtrType>(argument.getType()) &&
                             carriesAddress(argument.getType())
                         ? HostPointsToSet::lost()
                         : HostPointsToSet::anyInteger());
  for (Block &block : function.getBody())
    for (Operation &operation : block)
      visit(function, &operation);
}

void HostPointsTo::forward(Block *destination, OperandRange operands) {
  for (auto [argument, value] :
       llvm::zip(destination->getArguments(), operands))
    join(argument, pointsTo(value));
}

void HostPointsTo::visit(func::FuncOp function, Operation *operation) {
  if (auto branch = dyn_cast<cf::BranchOp>(operation))
    return forward(branch.getDest(), branch.getDestOperands());
  if (auto branch = dyn_cast<cf::CondBranchOp>(operation)) {
    forward(branch.getTrueDest(), branch.getTrueDestOperands());
    return forward(branch.getFalseDest(), branch.getFalseDestOperands());
  }
  if (auto branch = dyn_cast<cf::SwitchOp>(operation)) {
    forward(branch.getDefaultDestination(), branch.getDefaultOperands());
    for (unsigned index = 0; index < branch.getCaseDestinations().size();
         ++index)
      forward(branch.getCaseDestinations()[index],
              branch.getCaseOperands(index));
    return;
  }
  if (auto done = dyn_cast<func::ReturnOp>(operation)) {
    HostPointsToSet &result = returns[function.getOperation()];
    for (Value operand : done.getOperands()) {
      // A value returned to Udon leaves the module.
      if (function.isPublic())
        escape(pointsTo(operand));
      if (result.join(pointsTo(operand)))
        changed = true;
    }
    return;
  }
  if (auto call = dyn_cast<host::CallOp>(operation)) {
    func::FuncOp callee = followedCallee(module, call);
    if (!callee) {
      for (Value operand : call.getArgs())
        escape(pointsTo(operand));
      for (Value result : call.getResults())
        join(result, HostPointsToSet::lost());
      // The callee is reached with what escaped.
      auto defined = module.lookupSymbol<func::FuncOp>(call.getCallee());
      if (defined && !defined.isExternal())
        for (BlockArgument argument : defined.getArguments())
          join(argument, HostPointsToSet::lost());
      return;
    }
    for (auto [argument, operand] :
         llvm::zip(callee.getArguments(), call.getArgs()))
      join(argument, pointsTo(operand));
    for (Value result : call.getResults())
      join(result, returns[callee.getOperation()]);
    return;
  }
  if (auto call = dyn_cast<func::CallOp>(operation)) {
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee || callee.isExternal()) {
      for (Value operand : call.getOperands())
        escape(pointsTo(operand));
      for (Value result : call.getResults())
        join(result, HostPointsToSet::lost());
      return;
    }
    for (auto [argument, operand] :
         llvm::zip(callee.getArguments(), call.getOperands()))
      join(argument, pointsTo(operand));
    // Results are joined into one summary: precise for the single-result
    // functions C produces.
    for (Value result : call.getResults())
      join(result, returns[callee.getOperation()]);
    return;
  }
  if (auto store = dyn_cast<host::StoreOp>(operation)) {
    unsigned width = hostPointsToAccessBytes(store.getValue().getType());
    if (!width) {
      escape(pointsTo(store.getPointer()));
      escape(pointsTo(store.getValue()));
      return;
    }
    return stored(pointsTo(store.getPointer()), width,
                  pointsTo(store.getValue()));
  }
  if (auto fill = dyn_cast<host::MemsetOp>(operation))
    return storedRange(pointsTo(fill.getDestination()), fill.getByteSize(),
                       HostPointsToSet::anyInteger());
  if (isa<host::MemcpyOp, host::MemmoveOp>(operation))
    return storedRange(pointsTo(operation->getOperand(0)),
                       operation->getOperand(2),
                       contentOf(pointsTo(operation->getOperand(1))));
  if (isa<host::LifetimeStartOp, host::LifetimeEndOp>(operation))
    return;
  if (auto resolve =
          dyn_cast<host::CheckedAssignedBufferResolveOp>(operation)) {
    stored(pointsTo(resolve.getOutputCell()), 4, HostPointsToSet::anyInteger());
    return join(resolve.getStatus(), HostPointsToSet::anyInteger());
  }
  // The generated binding stores the bytes of a completed readback into
  // the raw heap at the Host pointer of the command.
  if (auto readback = dyn_cast<runtime::BufferReadbackOp>(operation)) {
    storedRange(pointsTo(readback.getHostPointer()), readback.getByteSize(),
                HostPointsToSet::anyInteger());
    return join(readback.getEvent(), HostPointsToSet::anyInteger());
  }
  // An upload or a fill only reads Host memory.
  if (isa<runtime::BufferUploadOp, runtime::BufferFillOp>(operation))
    return join(operation->getResult(0), HostPointsToSet::anyInteger());
  if (auto store = dyn_cast<memref::StoreOp>(operation))
    return escape(pointsTo(store.getValueToStore()));
  // The va stack is one more tracked cell, which every word of it shares:
  // an address passed as a variadic argument is followed into its callee.
  if (auto set = dyn_cast<host::VaStackSetOp>(operation)) {
    HostPointsToSet value = pointsTo(set.getValue());
    if (vaStack.join(value))
      changed = true;
    return;
  }
  if (operation->getNumRegions() != 0 || operation->getNumSuccessors() != 0) {
    // Structured or unknown control flow is not expected in Host code.
    for (Value operand : operation->getOperands())
      escape(pointsTo(operand));
    operation->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        escape(pointsTo(operand));
      for (Value result : nested->getResults())
        join(result, HostPointsToSet::lost());
    });
    return;
  }
  if (operation->getNumResults() == 0) {
    for (Value operand : operation->getOperands())
      escape(pointsTo(operand));
    return;
  }
  HostPointsToSet info = transfer(operation);
  for (Value result : operation->getResults())
    join(result, info);
}
} // namespace vrc
