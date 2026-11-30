// Which Host objects, and which bytes of them, every pointer of a linked
// Host program may address.
//
// IR level: the analysis runs on UdonHL, after vrc-raise-llvm-raw-memory and
// vrc-link-host-libraries, on the byte memory model of `udonhl`: objects are
// `udonhl.global` and `udonhl.alloca` operations, addresses are formed by
// `udonhl.address_of`, `udonhl.alloca` and byte-offset `udonhl.ptr_add` (or
// integer arithmetic on `udonhl.ptrtoint`), and memory is accessed by
// `udonhl.load`, `udonhl.store`, `udonhl.memset`, `udonhl.memcpy` and
// `udonhl.memmove`. LLVM types, GEP element types and TBAA are gone at that
// level; an access knows only the type of the value it loads or stores.
//
// The analysis is interprocedural, flow- and context-insensitive and
// field-sensitive. Every integer or pointer SSA value gets a set of
// (object, offset) targets it may be an address of, where an offset is a
// congruence class `base + stride * i`: exact for a field, strided for an
// element of an array of records. Memory holds, per object, which congruence
// classes are stored to and what the stored values may point to, so an
// address loaded back from a table of handles still names its record.
// Addresses only originate at `udonhl.address_of` and `udonhl.alloca`; a
// value the analysis cannot follow *exposes* the objects it may address, and
// an untracked store clobbers exactly the exposed objects. An address that
// only ever sits in tracked cells exposes nothing. An object handed to an
// operation the analysis does not model is *clobbered*: that operation may
// store anything into it.
//
// Once propagation is done, every object lists the accesses that may reach
// it (loads and stores with their types, memory operations with their
// sizes) and every other use of its addresses with the reason it is not an
// access, such as a comparison or an escape to an extern. A comparison or a
// difference of two addresses that can only be inside one and the same
// object (a comparison also with null) is told apart from one that may
// relate two objects: only the latter observes where objects lie.
//
// vrc-fold-immutable-host-memory folds loads with it; vrc-place-host-objects
// places objects in typed heaps with it
// (docs/architecture/host-typed-heaps.md).

#ifndef VRC_ANALYSIS_HOSTPOINTSTO_H
#define VRC_ANALYSIS_HOSTPOINTSTO_H

#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vrc {

/// The integers `base + stride * i`. A zero stride is the single integer
/// `base`; a stride of one is every integer.
struct HostCongruence {
  int64_t base = 0;
  uint64_t stride = 0;

  static HostCongruence exact(int64_t value) { return {value, 0}; }
  static HostCongruence any() { return {0, 1}; }
  bool isExact() const { return stride == 0; }
  bool operator==(const HostCongruence &other) const {
    return base == other.base && stride == other.stride;
  }

  static HostCongruence normalized(int64_t base, uint64_t stride);
  HostCongruence join(const HostCongruence &other) const;
  HostCongruence add(const HostCongruence &other) const;
  HostCongruence negate() const;
  HostCongruence multiply(int64_t factor) const;

  /// Prints `base` when exact, otherwise `base + stride*i`.
  void print(llvm::raw_ostream &os) const;
};

/// Whether a `width`-byte access at some offset of `left` can share a byte
/// with a `otherWidth`-byte access at some offset of `right`.
bool hostAccessesMayOverlap(HostCongruence left, uint64_t width,
                            HostCongruence right, uint64_t otherWidth);

/// Bytes a `udonhl.load` or `udonhl.store` of `type` covers for the
/// points-to analysis, or 0 for a type it does not model as memory content.
unsigned hostPointsToAccessBytes(mlir::Type type);

struct HostMemoryObject;

/// What an SSA value, or the content of memory, may be: an integer, an
/// address inside one of `targets`, or (when `unknown`) something the
/// analysis lost, which can only be an address inside an exposed object.
struct HostPointsToSet {
  /// A null object is the plain integer part of the value.
  llvm::SmallVector<std::pair<HostMemoryObject *, HostCongruence>, 1> targets;
  bool unknown = false;

  static HostPointsToSet integer(HostCongruence value) {
    HostPointsToSet info;
    info.targets.emplace_back(nullptr, value);
    return info;
  }
  static HostPointsToSet anyInteger() { return integer(HostCongruence::any()); }
  static HostPointsToSet lost() {
    HostPointsToSet info;
    info.unknown = true;
    return info;
  }
  bool addressesObjects() const;
  /// Adds a target; returns whether anything was new.
  bool join(HostMemoryObject *object, HostCongruence offset);
  bool join(const HostPointsToSet &other);
};

/// One store the program may perform into an object.
struct HostStoreRecord {
  HostCongruence offset;
  uint64_t width;
  /// What the stored bytes may point to.
  HostPointsToSet content;
};

/// How an operation reaches the bytes of an object.
enum class HostAccessKind {
  Load,
  Store,
  /// `udonhl.memset`.
  Fill,
  /// The destination of a `udonhl.memcpy` or `udonhl.memmove`.
  CopyTo,
  /// The source of a `udonhl.memcpy` or `udonhl.memmove`.
  CopyFrom,
};

/// One access the program may perform to an object through `pointer`.
struct HostAccessRecord {
  mlir::Operation *operation = nullptr;
  HostAccessKind kind = HostAccessKind::Load;
  /// The address operand of `operation`; it may also address other objects.
  mlir::Value pointer;
  /// The first byte accessed, within the object.
  HostCongruence offset;
  /// Bytes accessed; 0 for a memory operation whose size is not a constant.
  uint64_t width = 0;
  /// The type a load or store accesses; null for a memory operation.
  mlir::Type type;
};

/// Why a use of an address is neither an access nor a flow the analysis
/// follows (an offset, a branch, a call of a defined function, `func.call`
/// or `udonhl.call` with the normal policy, a return from an internal
/// function, a select or a store of the address into memory).
enum class HostAddressUseReason {
  /// An operand of a call of a function without a definition, of an
  /// extern, or of a `udonhl.call` that may suspend or recurse.
  EscapeToExtern,
  /// Returned from an export to Udon.
  ReturnedToUdon,
  /// An operation whose lowering reads or writes the raw heap at the
  /// address: a buffer upload, readback or fill, `udonhl.string_from_utf16`,
  /// `udonhl.raw_word_index` or an assigned buffer resolve.
  RawHeapContract,
  /// A word of the va stack.
  VariadicArgument,
  /// A comparison of the address as an integer.
  PointerCompare,
  /// A comparison of two addresses that can only be inside one and the same
  /// object, either of which may also be null (the integer 0).
  SameObjectCompare,
  /// The difference of two addresses that can only be inside one and the
  /// same object.
  SameObjectDifference,
  /// `udonhl.ptrtoint`, unless its result is only compared or subtracted
  /// within one object (`SameObjectCompare`, `SameObjectDifference`).
  PointerToInteger,
  /// `udonhl.inttoptr` of an address.
  IntegerToPointer,
  /// An `and` or a truncation of the address.
  Masking,
  /// Another integer computation of the address.
  IntegerUse,
  /// An operation the analysis does not model.
  Unmodeled,
};

llvm::StringRef stringifyHostAddressUseReason(HostAddressUseReason reason);

struct HostAddressUse {
  mlir::Operation *operation = nullptr;
  HostAddressUseReason reason = HostAddressUseReason::Unmodeled;
};

/// A `udonhl.global` or `udonhl.alloca`.
struct HostMemoryObject {
  mlir::Operation *definition = nullptr;
  /// Set when `definition` is a global.
  udonhl::GlobalOp global;
  /// Byte size of an internal, address space 0 global: closed-world state.
  std::optional<uint64_t> bytes;
  std::vector<HostStoreRecord> stores;
  /// Every access that may reach it, in program order.
  std::vector<HostAccessRecord> accesses;
  /// The uses of its addresses that are not accesses, in program order.
  std::vector<HostAddressUse> otherUses;
  /// Its address reached something the analysis does not follow.
  bool exposed = false;
  /// An untracked operation was handed its address.
  bool clobbered = false;
};

class HostPointsTo {
public:
  explicit HostPointsTo(mlir::ModuleOp module);

  /// Propagates to a fixed point, then records the accesses and the other
  /// address uses of every object.
  void run();

  /// What `value` may be. A value the analysis never reached has no
  /// targets.
  const HostPointsToSet &pointsTo(mlir::Value value) const;

  /// The single address `value` can be, if it is one inside an object.
  std::optional<std::pair<HostMemoryObject *, int64_t>>
  exactAddress(mlir::Value value) const;

  /// Whether some store may write a byte of [offset, offset + width).
  bool mayBeStored(const HostMemoryObject &object, int64_t offset,
                   uint64_t width) const;
  /// Whether anything may store to `object`.
  bool isStored(const HostMemoryObject &object) const;
  /// Some store goes through an address the analysis lost: it may land in
  /// any exposed object.
  bool hasUnknownStore() const { return unknownStore; }

  /// The object of a `udonhl.global` or `udonhl.alloca`, or null.
  HostMemoryObject *lookup(mlir::Operation *definition) const;
  /// Every object, globals first in module order, then allocas in the
  /// order the analysis reached them.
  llvm::iterator_range<
      std::vector<std::unique_ptr<HostMemoryObject>>::const_iterator>
  objects() const {
    return llvm::make_range(storage.begin(), storage.end());
  }

  /// Why loads of the global `symbol` are not folded, for `explain`.
  std::string describe(llvm::StringRef symbol) const;

private:
  HostMemoryObject *objectFor(mlir::Operation *definition);
  void join(mlir::Value value, const HostPointsToSet &info);
  void expose(const HostPointsToSet &info);
  void propagateExposure();
  HostPointsToSet initialContent(HostMemoryObject &object,
                                 HostCongruence offset, uint64_t width);
  HostPointsToSet loaded(const HostPointsToSet &pointer, uint64_t width);
  void stored(const HostPointsToSet &pointer, uint64_t width,
              const HostPointsToSet &content);
  void storedRange(const HostPointsToSet &pointer, mlir::Value bytes,
                   const HostPointsToSet &content);
  HostPointsToSet contentOf(const HostPointsToSet &pointer);
  void escape(const HostPointsToSet &info);
  HostPointsToSet sum(const HostPointsToSet &left, const HostPointsToSet &right,
                      bool subtract);
  HostPointsToSet transfer(mlir::Operation *operation);
  void visit(mlir::func::FuncOp function);
  void forward(mlir::Block *destination, mlir::OperandRange operands);
  void visit(mlir::func::FuncOp function, mlir::Operation *operation);
  void recordUses();
  void recordUse(mlir::func::FuncOp function, mlir::OpOperand &operand,
                 const HostPointsToSet &info);
  /// Whether every operand of `operation` can only be an address inside one
  /// and the same object, or, where `allowNull` is set, null.
  bool withinOneObject(mlir::Operation *operation, bool allowNull) const;
  /// Whether `operation` is a comparison or a subtraction of addresses
  /// within one object.
  bool isSameObjectCompare(mlir::Operation *operation) const;
  bool isSameObjectDifference(mlir::Operation *operation) const;

  mlir::ModuleOp module;
  std::vector<std::unique_ptr<HostMemoryObject>> storage;
  llvm::DenseMap<mlir::Operation *, HostMemoryObject *> objectOf;
  llvm::DenseMap<mlir::Value, HostPointsToSet> infos;
  llvm::DenseMap<mlir::Operation *, HostPointsToSet> returns;
  /// What the words of the va stack may be.
  HostPointsToSet vaStack;
  bool unknownStore = false;
  bool changed = false;
  const HostPointsToSet none;
};

} // namespace vrc

#endif // VRC_ANALYSIS_HOSTPOINTSTO_H
