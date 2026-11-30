// Place Host objects whose every access is typed in typed heaps.
//
// Every Host C object that is not a Udon variable lives in the raw heap, one
// SystemInt32Array addressed by byte offsets, where a byte access is a packed
// read-modify-write of a word and a float a bit conversion. An object whose
// accesses all have known types can instead live in Udon arrays of those
// types (docs/architecture/host-typed-heaps.md).
//
// The points-to analysis of Host memory (VRC/Analysis/HostPointsTo.h) lists
// every access that may reach an object and every other use of its
// addresses. An object moves only when every use of every address of it is
// traced and is a typed access, and every access that may reach it goes
// through an address that can only reach placed objects of its layout. Its
// address is then never observed as a number beyond its own bytes, so it
// needs no raw-heap address at all, and every access is resolved to its heap
// and element at compile time, with no run-time translation. A comparison or
// difference of two addresses inside the one object, and a comparison with
// null, is the only way a number is observed; the addresses of a placed
// object keep the order and distance of its bytes, and no object is at the
// null address, so these give the C result. A comparison or difference that
// may relate two objects, a ptrtoint with any other use, and every other
// integer use keep an object raw.
//
// The layout is derived from the access types. An object whose every load
// and store is i8 or i1 (a byte of 0 or 1, as in the raw heap), with any
// memcpy, memmove or memset of any size, moves to the Byte heap (a
// SystemByteArray) as a whole: its address is the Byte heap index of its
// byte, so even an address that is advanced at run time stays exact, and a
// memory operation may also have its other end in the raw heap.
//
// Any other object is split into partial structs. Its record stride is the
// smallest period of its loads and stores at which every offset class
// (offset mod stride) is one field of one type and width. The fields of each
// primitive type are one part, an array of structures in the heap of that
// type: i32 and pointers in the Int32 heap (a SystemInt32Array), f32 in the
// Single heap (a SystemSingleArray), i8 and i1 in the Byte heap, i16 in the
// UInt16 heap (a SystemUInt16Array). A field of a type without a heap (i64,
// f64, a handle) keeps the object raw. Objects of one
// layout, which may share an address, have their parts next to each other in
// each heap, in the same order, as if they were one array of records. Their
// addresses are logical byte addresses in a range of their own, after the
// Byte heap's: `origin + stride * record + offset`, so the element of an
// access is `(address / stride) * fields + constant` for every object of the
// layout. When the address is the object's base plus a constant and
// multiples of the stride, the element is computed from those multipliers
// instead. A whole-record memcpy, memmove or memset becomes one copy or
// clear per part.
#include "VRC/Analysis/HostPointsTo.h"
#include "VRC/Conversion/HostObjectEligibility.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <numeric>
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

constexpr StringLiteral int32Heap = "Int32";
constexpr StringLiteral singleHeap = "Single";
constexpr StringLiteral byteHeap = "Byte";
constexpr StringLiteral uint16Heap = "UInt16";
/// The heaps of split objects, in the order of their parts.
constexpr StringLiteral splitHeaps[] = {int32Heap, singleHeap, byteHeap,
                                        uint16Heap};
/// The heaps of split objects that are not the Byte heap: their elements
/// are only ever addressed by element indices.
constexpr StringLiteral elementHeaps[] = {int32Heap, singleHeap, uint16Heap};

/// One field of a split object: the bytes at `offset` of every record.
struct Field {
  uint64_t offset = 0;
  uint64_t width = 0;
  Type type;
  StringRef heap;
  /// Its position among the fields of its heap, by offset.
  unsigned rank = 0;
};

/// The partial structs of a split object.
struct Layout {
  uint64_t stride = 0;
  /// Sorted by offset.
  SmallVector<Field> fields;
  /// Equal for objects of the same layout.
  std::string key;

  /// The fields of `heap` in one record.
  unsigned fieldsIn(StringRef heap) const {
    return llvm::count_if(
        fields, [&](const Field &field) { return field.heap == heap; });
  }
  const Field *at(uint64_t offset) const {
    auto found = llvm::find_if(
        fields, [&](const Field &field) { return field.offset == offset; });
    return found == fields.end() ? nullptr : &*found;
  }
};

/// `value` mod `modulus`, in [0, modulus).
uint64_t remainder(int64_t value, uint64_t modulus) {
  int64_t reduced = value % static_cast<int64_t>(modulus);
  return static_cast<uint64_t>(reduced < 0 ? reduced + modulus : reduced);
}

struct LayoutClass;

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
  /// Set for an object split into partial structs; unset for an object of
  /// the Byte heap whose addresses are Byte heap indices.
  std::optional<Layout> layout;
  /// Its address: the Byte heap index of its first byte, or the logical
  /// byte address of a split object.
  uint64_t base = 0;
  /// For a split object: its records, its layout's objects and its first
  /// record among them.
  uint64_t records = 0;
  LayoutClass *layoutClass = nullptr;
  uint64_t firstRecord = 0;

  StringRef layoutKey() const { return layout ? StringRef(layout->key) : ""; }
};

/// The split objects of one layout: their parts follow each other in each
/// heap, as one array of records.
struct LayoutClass {
  Layout layout;
  SmallVector<Candidate *> objects;
  uint64_t records = 0;
  bool initialized = false;
  /// The logical address of the first record, a multiple of the stride.
  uint64_t origin = 0;
  /// The first element of the parts in each heap.
  llvm::StringMap<uint64_t> partBase;

  /// The element of `heap` that holds the field of rank `rank` of record 0
  /// of the class, as a function of the address: (address / stride) *
  /// fields + this.
  int64_t addressOffset(StringRef heap, unsigned rank) const {
    return static_cast<int64_t>(partBase.lookup(heap)) + rank -
           static_cast<int64_t>(origin / layout.stride) * layout.fieldsIn(heap);
  }
};

/// What an address operand of an access reaches, decided before any access
/// is rewritten.
struct PointerPlan {
  /// The layout of the split objects it reaches; null for Byte heap
  /// objects or raw memory.
  LayoutClass *layoutClass = nullptr;
  /// The one object it reaches, if it reaches only one.
  Candidate *single = nullptr;
  /// The offset class within a record of a split object.
  uint64_t offset = 0;
  /// Whether it reaches a placed object.
  bool placed = false;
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

/// The byte count operand of a memory operation.
Value byteCount(Operation *operation) {
  if (auto fill = dyn_cast<host::MemsetOp>(operation))
    return fill.getByteSize();
  return operation->getOperand(2);
}

/// Whether a load or store of `type` reaches one byte of the Byte heap: an
/// i8, or an i1 stored as the byte 0 or 1, as in the raw heap.
bool isByteType(Type type) {
  return type && (type.isInteger(8) || type.isInteger(1));
}

/// The heap of a split field of `type`, or why there is none.
FailureOr<StringRef> fieldHeap(Type type, std::string &reason) {
  if (isByteType(type))
    return StringRef(byteHeap);
  if (type && (type.isInteger(32) ||
               (isa<host::PtrType>(type) &&
                cast<host::PtrType>(type).getAddressSpace() == 0)))
    return StringRef(int32Heap);
  if (type && type.isF32())
    return StringRef(singleHeap);
  if (type && type.isInteger(16))
    return StringRef(uint16Heap);
  if (type && type.isInteger(64))
    reason = "int64_field";
  else
    reason = "unsupported_field_type";
  return failure();
}

/// The fields of the loads and stores of `object` at the record stride
/// `stride`, or failure when an offset class has two types or widths, or
/// two fields share a byte.
std::optional<Layout> layoutAt(const HostMemoryObject &object,
                               uint64_t stride) {
  Layout layout;
  layout.stride = stride;
  for (const HostAccessRecord &access : object.accesses) {
    if (isMemoryOperation(access))
      continue;
    uint64_t offset = remainder(access.offset.base, stride);
    if (offset + access.width > stride)
      return std::nullopt;
    if (const Field *field = layout.at(offset)) {
      if (field->type != access.type || field->width != access.width)
        return std::nullopt;
      continue;
    }
    std::string ignored;
    layout.fields.push_back(
        {offset, access.width, access.type, *fieldHeap(access.type, ignored)});
  }
  llvm::sort(layout.fields, [](const Field &left, const Field &right) {
    return left.offset < right.offset;
  });
  for (auto [index, field] : llvm::enumerate(layout.fields))
    if (index + 1 < layout.fields.size() &&
        field.offset + field.width > layout.fields[index + 1].offset)
      return std::nullopt;
  llvm::raw_string_ostream key(layout.key);
  key << stride;
  for (Field &field : layout.fields) {
    field.rank = llvm::count_if(layout.fields, [&](const Field &other) {
      return other.heap == field.heap && other.offset < field.offset;
    });
    key << ';' << field.offset << ':' << field.width << ':' << field.type;
  }
  return layout;
}

/// The partial structs of `object`: the smallest record stride, a divisor
/// of every stride of its loads and stores and a multiple of the distances
/// of their offsets, at which every offset class is one field. An object
/// accessed only at constant offsets may take any stride up to its size.
std::optional<Layout> findLayout(const HostMemoryObject &object,
                                 uint64_t bytes) {
  uint64_t strides = 0;
  std::optional<int64_t> first;
  uint64_t distances = 0, width = 0;
  for (const HostAccessRecord &access : object.accesses) {
    if (isMemoryOperation(access))
      continue;
    strides = std::gcd(strides, access.offset.stride);
    if (!first) {
      first = access.offset.base;
      width = access.width;
    }
    distances =
        std::gcd(distances,
                 static_cast<uint64_t>(std::abs(access.offset.base - *first)));
  }
  if (strides) {
    uint64_t step = std::gcd(strides, distances);
    for (uint64_t stride = step; stride <= strides; stride += step)
      if (strides % stride == 0)
        if (std::optional<Layout> layout = layoutAt(object, stride))
          return layout;
    return std::nullopt;
  }
  uint64_t step = distances ? distances : width;
  // Bounded: a larger record is one record of the whole object.
  for (uint64_t stride = step; stride < bytes && stride <= 4096; stride += step)
    if (std::optional<Layout> layout = layoutAt(object, stride))
      return layout;
  return layoutAt(object, bytes);
}

/// Whether the integer `value` is a multiple of `stride` at run time.
bool isMultipleOf(const HostPointsTo &analysis, Value value, uint64_t stride) {
  const HostPointsToSet &info = analysis.pointsTo(value);
  if (info.unknown || info.targets.size() != 1 || info.targets[0].first)
    return false;
  HostCongruence congruence = info.targets[0].second;
  return congruence.stride % stride == 0 &&
         remainder(congruence.base, stride) == 0;
}

/// Why every access of `object` is not an i8 or i1 load or store or a memory
/// operation of known bytes, and is not a typed access of partial structs
/// either, or empty. A memory operation copies or fills bytes, which the
/// Byte heap holds whatever their type; a split object takes only whole
/// records. `layout` is set for an object that is split.
std::string accessReason(const HostPointsTo &analysis,
                         const HostMemoryObject &object, uint64_t bytes,
                         std::optional<Layout> &layout) {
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
  if (llvm::all_of(object.accesses, [](const HostAccessRecord &access) {
        return isMemoryOperation(access) || isByteType(access.type);
      }))
    return "";
  for (const HostAccessRecord &access : object.accesses) {
    std::string reason;
    if (!isMemoryOperation(access) && failed(fieldHeap(access.type, reason)))
      return reason;
  }
  layout = findLayout(object, bytes);
  if (!layout)
    return "inexact_element_index";
  uint64_t stride = layout->stride;
  for (const HostAccessRecord &access : object.accesses) {
    if (!isMemoryOperation(access))
      continue;
    if (auto fill = dyn_cast<host::MemsetOp>(access.operation)) {
      APInt value;
      if (!matchPattern(fill.getByteValue(), m_ConstantInt(&value)) ||
          !value.isZero())
        return "nonzero_fill";
    }
    // Whole records: from the start of a record, a multiple of the stride.
    if (access.offset.stride % stride != 0 ||
        remainder(access.offset.base, stride) != 0 ||
        !isMultipleOf(analysis, byteCount(access.operation), stride))
      return "partial_record_memory_operation";
  }
  return "";
}

/// `operation` is the access of an address, the element of which is
/// computed before it.
struct IndexBuilder {
  explicit IndexBuilder(OpBuilder &rewriter) : rewriter(rewriter) {}

  OpBuilder &rewriter;
  /// The constants of each function, at the start of its entry block.
  llvm::DenseMap<std::pair<Region *, int64_t>, Value> constants;
  /// Operations already created in a block, reused by later ones.
  llvm::DenseMap<std::tuple<Block *, Value, int64_t, int>, Value> memo;
  unsigned dividedAccesses = 0;

  Value constant(Operation *at, int64_t value) {
    Region *body = &at->getParentOfType<func::FuncOp>().getBody();
    Value &cached = constants[{body, value}];
    if (!cached) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&body->front());
      cached = arith::ConstantOp::create(
          rewriter, at->getLoc(),
          rewriter.getI32IntegerAttr(static_cast<int32_t>(value)));
    }
    return cached;
  }

  /// `value op operand` before `at`, once per block.
  template <typename OpTy>
  Value binary(Operation *at, Value value, int64_t operand, int kind) {
    Value &cached = memo[{at->getBlock(), value, operand, kind}];
    if (!cached) {
      rewriter.setInsertionPoint(at);
      cached =
          OpTy::create(rewriter, at->getLoc(), value, constant(at, operand));
    }
    return cached;
  }
  Value multiply(Operation *at, Value value, int64_t factor) {
    if (factor == 0)
      return constant(at, 0);
    if (factor == 1)
      return value;
    return binary<arith::MulIOp>(at, value, factor, 0);
  }
  Value add(Operation *at, Value value, int64_t addend) {
    if (addend == 0)
      return value;
    return binary<arith::AddIOp>(at, value, addend, 1);
  }
  Value sum(Operation *at, Value left, Value right) {
    rewriter.setInsertionPoint(at);
    return arith::AddIOp::create(rewriter, at->getLoc(), left, right);
  }
  /// `value / divisor` of a non-negative multiple of `divisor`.
  Value divide(Operation *at, Value value, uint64_t divisor) {
    if (divisor == 1)
      return value;
    if (llvm::isPowerOf2_64(divisor))
      return binary<arith::ShRSIOp>(at, value, llvm::Log2_64(divisor), 2);
    return binary<arith::DivSIOp>(at, value, static_cast<int64_t>(divisor), 3);
  }

  /// `value` as `constant + sum(term * coefficient)`.
  bool decomposeInteger(Value value, int64_t &offset,
                        SmallVectorImpl<std::pair<Value, int64_t>> &terms,
                        int64_t scale = 1, unsigned depth = 0) {
    if (depth > 16)
      return false;
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant))) {
      if (constant.getSignificantBits() > 32)
        return false;
      offset += constant.getSExtValue() * scale;
      return true;
    }
    Operation *definition = value.getDefiningOp();
    if (auto add = dyn_cast_or_null<arith::AddIOp>(definition))
      return decomposeInteger(add.getLhs(), offset, terms, scale, depth + 1) &&
             decomposeInteger(add.getRhs(), offset, terms, scale, depth + 1);
    if (isa_and_nonnull<arith::MulIOp, arith::ShLIOp>(definition)) {
      APInt factor;
      Value other = definition->getOperand(0);
      if (!matchPattern(definition->getOperand(1), m_ConstantInt(&factor))) {
        if (!isa<arith::MulIOp>(definition) ||
            !matchPattern(other, m_ConstantInt(&factor)))
          return false;
        other = definition->getOperand(1);
      }
      int64_t coefficient = factor.getSExtValue();
      if (isa<arith::ShLIOp>(definition)) {
        if (coefficient < 0 || coefficient > 30)
          return false;
        coefficient = int64_t{1} << coefficient;
      }
      if (std::abs(coefficient) > (int64_t{1} << 31))
        return false;
      terms.emplace_back(other, coefficient * scale);
      return true;
    }
    terms.emplace_back(value, scale);
    return true;
  }

  /// `pointer` as the address of `object` plus `offset` and terms.
  bool decomposePointer(Value pointer, Candidate &object, int64_t &offset,
                        SmallVectorImpl<std::pair<Value, int64_t>> &terms,
                        unsigned depth = 0) {
    if (depth > 16)
      return false;
    Operation *definition = pointer.getDefiningOp();
    if (auto add = dyn_cast_or_null<host::PtrAddOp>(definition))
      return decomposePointer(add.getPointer(), object, offset, terms,
                              depth + 1) &&
             decomposeInteger(add.getByteOffset(), offset, terms);
    if (auto address = dyn_cast_or_null<host::AddressOfOp>(definition))
      return object.object->global &&
             address.getGlobal() == object.object->global.getSymName();
    return definition == object.object->definition;
  }

  /// The element of the part of `heap` that holds the field at `offset`
  /// (rank `rank`) of the record `pointer` points into, before `at`.
  Value element(Operation *at, Value pointer, const PointerPlan &plan,
                uint64_t offset, StringRef heap, unsigned rank) {
    LayoutClass &layoutClass = *plan.layoutClass;
    uint64_t stride = layoutClass.layout.stride;
    int64_t fields = layoutClass.layout.fieldsIn(heap);
    if (plan.single) {
      Candidate &object = *plan.single;
      int64_t constantOffset = 0;
      SmallVector<std::pair<Value, int64_t>> terms;
      if (decomposePointer(pointer, object, constantOffset, terms) &&
          llvm::all_of(terms,
                       [&](const auto &term) {
                         return term.second % static_cast<int64_t>(stride) == 0;
                       }) &&
          remainder(constantOffset - static_cast<int64_t>(offset), stride) ==
              0) {
        int64_t record = (constantOffset - static_cast<int64_t>(offset)) /
                         static_cast<int64_t>(stride);
        int64_t base =
            static_cast<int64_t>(layoutClass.partBase.lookup(heap)) +
            (static_cast<int64_t>(object.firstRecord) + record) * fields + rank;
        Value index;
        for (auto [term, coefficient] : terms) {
          Value scaled = multiply(
              at, term, coefficient / static_cast<int64_t>(stride) * fields);
          index = index ? sum(at, index, scaled) : scaled;
        }
        return index ? add(at, index, base) : constant(at, base);
      }
    }
    // The address is a logical byte address `origin + stride * record +
    // offset`, and the origin a multiple of the stride.
    ++dividedAccesses;
    Value &bits = memo[{at->getBlock(), pointer, 0, 4}];
    if (!bits) {
      rewriter.setInsertionPoint(at);
      bits = host::PtrToIntOp::create(rewriter, at->getLoc(),
                                      rewriter.getI32Type(), pointer);
    }
    Value record = divide(at, bits, stride);
    return add(at, multiply(at, record, fields),
               layoutClass.addressOffset(heap, rank));
  }

  /// The elements of `heap` that `bytes` bytes of whole records hold.
  Value count(Operation *at, Value bytes, const Layout &layout,
              StringRef heap) {
    int64_t stride = static_cast<int64_t>(layout.stride);
    int64_t fields = layout.fieldsIn(heap);
    int64_t offset = 0;
    SmallVector<std::pair<Value, int64_t>> terms;
    if (decomposeInteger(bytes, offset, terms) && offset % stride == 0 &&
        llvm::all_of(terms, [&](const auto &term) {
          return term.second % stride == 0;
        })) {
      Value total;
      for (auto [term, coefficient] : terms) {
        Value scaled = multiply(at, term, coefficient / stride * fields);
        total = total ? sum(at, total, scaled) : scaled;
      }
      return total ? add(at, total, offset / stride * fields)
                   : constant(at, offset / stride * fields);
    }
    return multiply(at, divide(at, bytes, layout.stride), fields);
  }
};

/// Which objects of a module are placed, and why the others stay raw.
struct Decision {
  SmallVector<Candidate, 0> candidates;
  llvm::DenseMap<HostMemoryObject *, unsigned> candidateOf;
};

struct PlaceHostObjectsPass
    : impl::PlaceHostObjectsPassBase<PlaceHostObjectsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // The heaps of a module are laid out once.
    if (module->hasAttr("vrc.byte_heap") || module->hasAttr("vrc.typed_heaps"))
      return;
    MLIRContext *context = module.getContext();
    Builder builder(context);

    nameAllocas(module);
    HostPointsTo analysis(module);
    analysis.run();
    Decision decision = decide(module, analysis);
    SmallVector<Candidate, 0> &candidates = decision.candidates;
    auto placeable = [&](HostMemoryObject *object) -> Candidate * {
      auto found = decision.candidateOf.find(object);
      if (found == decision.candidateOf.end() ||
          !candidates[found->second].reason.empty())
        return nullptr;
      return &candidates[found->second];
    };

    // The Byte heap. Element 0 is reserved: no object is at the null
    // address, so a placed object's address compares with null as in C.
    // Initialized objects come next (the Byte parts of initialized layouts
    // after the Byte heap objects): the initial image, which starts with the
    // reserved zero byte, is one prefix.
    SmallVector<LayoutClass, 0> classes;
    llvm::StringMap<unsigned> classOf;
    for (Candidate &candidate : candidates) {
      if (!candidate.reason.empty() || !candidate.layout)
        continue;
      auto [entry, inserted] =
          classOf.try_emplace(candidate.layout->key, classes.size());
      if (inserted) {
        classes.emplace_back();
        classes.back().layout = *candidate.layout;
      }
      classes[entry->second].objects.push_back(&candidate);
    }
    // Initialized objects first within a layout, and initialized layouts
    // first.
    for (LayoutClass &layoutClass : classes) {
      std::stable_partition(
          layoutClass.objects.begin(), layoutClass.objects.end(),
          [](Candidate *candidate) { return !candidate->image.empty(); });
      layoutClass.initialized = !layoutClass.objects.front()->image.empty();
      for (Candidate *candidate : layoutClass.objects) {
        candidate->records =
            llvm::divideCeil(candidate->bytes, layoutClass.layout.stride);
        candidate->firstRecord = layoutClass.records;
        layoutClass.records += candidate->records;
      }
    }
    std::stable_partition(
        classes.begin(), classes.end(),
        [](const LayoutClass &layoutClass) { return layoutClass.initialized; });
    for (LayoutClass &layoutClass : classes)
      for (Candidate *candidate : layoutClass.objects)
        candidate->layoutClass = &layoutClass;

    SmallVector<Candidate *> placed;
    for (Candidate &candidate : candidates)
      if (candidate.reason.empty() && !candidate.layout &&
          !candidate.image.empty())
        placed.push_back(&candidate);
    uint64_t imageBytes = reservedBytes;
    for (Candidate *candidate : placed) {
      candidate->base = imageBytes;
      imageBytes += candidate->bytes;
    }
    uint64_t heapBytes = imageBytes;
    for (LayoutClass &layoutClass : classes) {
      unsigned fields = layoutClass.layout.fieldsIn(byteHeap);
      if (!fields)
        continue;
      layoutClass.partBase[byteHeap] = heapBytes;
      heapBytes += layoutClass.records * fields;
      if (layoutClass.initialized)
        imageBytes = heapBytes;
    }
    for (Candidate &candidate : candidates)
      if (candidate.reason.empty() && !candidate.layout &&
          candidate.image.empty()) {
        candidate.base = heapBytes;
        heapBytes += candidate.bytes;
        placed.push_back(&candidate);
      }
    unsigned byteObjects = placed.size();
    // The Int32, Single and UInt16 heaps, and the logical addresses of
    // split objects after the Byte heap's.
    llvm::StringMap<uint64_t> heapLength, imageLength;
    uint64_t logical = std::max(heapBytes, reservedBytes);
    for (LayoutClass &layoutClass : classes) {
      for (StringRef heap : elementHeaps)
        if (unsigned fields = layoutClass.layout.fieldsIn(heap)) {
          layoutClass.partBase[heap] = heapLength[heap];
          heapLength[heap] += layoutClass.records * fields;
          if (layoutClass.initialized)
            imageLength[heap] = heapLength[heap];
        }
      uint64_t stride = layoutClass.layout.stride;
      layoutClass.origin = llvm::divideCeil(logical, stride) * stride;
      logical = layoutClass.origin + layoutClass.records * stride;
      for (Candidate *candidate : layoutClass.objects) {
        candidate->base = layoutClass.origin + candidate->firstRecord * stride;
        placed.push_back(candidate);
      }
    }
    if (heapBytes > static_cast<uint64_t>(INT32_MAX) ||
        logical > static_cast<uint64_t>(INT32_MAX) ||
        heapLength[int32Heap] > static_cast<uint64_t>(INT32_MAX) ||
        heapLength[singleHeap] > static_cast<uint64_t>(INT32_MAX) ||
        heapLength[uint16Heap] > static_cast<uint64_t>(INT32_MAX)) {
      module.emitError("the Host typed heaps exceed SystemInt32 indexing");
      return signalPassFailure();
    }

    for (Candidate &candidate : candidates)
      if (!candidate.reason.empty())
        candidate.object->definition->setAttr(
            "vrc.raw_heap_reason", builder.getStringAttr(candidate.reason));
    numKeptInRawHeap += candidates.size() - placed.size();
    numPlaced += byteObjects;
    numSplit += placed.size() - byteObjects;
    if (placed.empty())
      return;

    llvm::DenseMap<Operation *, uint64_t> baseOf;
    llvm::DenseMap<Operation *, Candidate *> candidateOfDefinition;
    for (Candidate *candidate : placed) {
      baseOf[candidate->object->definition] = candidate->base;
      candidateOfDefinition[candidate->object->definition] = candidate;
    }

    // A relocated word naming a placed object holds its heap or logical
    // address.
    for (host::GlobalOp global : module.getOps<host::GlobalOp>()) {
      auto relocations = global.getRelocations();
      if (!relocations)
        continue;
      SmallVector<Attribute> kept;
      SmallVector<int8_t> image;
      bool word = isPointerWord(global);
      if (auto array =
              dyn_cast_or_null<DenseI8ArrayAttr>(global.getInitialValueAttr()))
        image.assign(array.asArrayRef().begin(), array.asArrayRef().end());
      else if (word)
        for (unsigned byte = 0; byte < 4; ++byte)
          image.push_back(static_cast<int8_t>(
              cast<IntegerAttr>(global.getInitialValueAttr())
                  .getValue()
                  .extractBitsAsZExtValue(8, byte * 8)));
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
      if (word) {
        // A word that is not null is an integer in memory, as
        // vrc-evaluate-host-constructors leaves one.
        uint32_t value = 0;
        for (unsigned byte = 0; byte < 4; ++byte)
          value |= static_cast<uint32_t>(static_cast<uint8_t>(image[byte]))
                   << (byte * 8);
        if (value)
          global.setStorageType(builder.getI32Type());
        global.setInitialValueAttr(builder.getI32IntegerAttr(value));
      } else {
        global.setInitialValueAttr(DenseI8ArrayAttr::get(context, image));
      }
      if (kept.empty())
        global.removeRelocationsAttr();
      else
        global.setRelocationsAttr(builder.getArrayAttr(kept));
    }

    // Accesses become heap accesses, in program order so that an element
    // computed for one access is reused by the later ones of its block. An
    // end of a Byte heap copy that reaches no placed object reaches only
    // raw memory.
    auto planOf = [&](Value pointer) {
      PointerPlan plan;
      const HostPointsToSet &info = analysis.pointsTo(pointer);
      for (const auto &target : info.targets) {
        Candidate *candidate = target.first ? placeable(target.first) : nullptr;
        if (!candidate)
          continue;
        plan.placed = true;
        plan.layoutClass = candidate->layoutClass;
        if (info.targets.size() == 1)
          plan.single = candidate;
        if (candidate->layout)
          plan.offset =
              remainder(target.second.base, candidate->layout->stride);
      }
      return plan;
    };
    llvm::DenseSet<Operation *> accessSet;
    for (Candidate *candidate : placed)
      for (const HostAccessRecord &access : candidate->object->accesses)
        accessSet.insert(access.operation);
    SmallVector<Operation *> accesses;
    module.walk([&](Operation *operation) {
      if (accessSet.contains(operation))
        accesses.push_back(operation);
    });
    // Every address operand: the pointer of a load or store, the
    // destination and the source of a memory operation.
    llvm::DenseMap<Operation *, SmallVector<PointerPlan, 2>> plans;
    for (Operation *operation : accesses) {
      SmallVector<PointerPlan, 2> &operands = plans[operation];
      if (auto store = dyn_cast<host::StoreOp>(operation))
        operands.push_back(planOf(store.getPointer()));
      else
        operands.push_back(planOf(operation->getOperand(0)));
      if (isa<host::MemcpyOp, host::MemmoveOp>(operation))
        operands.push_back(planOf(operation->getOperand(1)));
    }
    // The accesses stay until every one is rewritten, so no value the plans
    // and the reused elements name is freed and reused meanwhile.
    OpBuilder rewriter(context);
    IndexBuilder elements{rewriter};
    // The operations that computed the addresses of rewritten accesses of
    // split objects; an erased operation leaves it.
    llvm::SetVector<Operation *> dead;
    for (Operation *operation : accesses) {
      rewriter.setInsertionPoint(operation);
      ArrayRef<PointerPlan> operands = plans[operation];
      if (operands.front().layoutClass) {
        rewriteSplitAccess(operation, operands, elements);
      } else if (auto load = dyn_cast<host::LoadOp>(operation)) {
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
        copy.setRawDestination(!operands[0].placed);
        copy.setRawSource(!operands[1].placed);
      }
      if (operands.front().layoutClass)
        for (Value operand : operation->getOperands())
          if (Operation *definition = operand.getDefiningOp())
            dead.insert(definition);
    }
    for (Operation *operation : accesses) {
      dead.remove(operation);
      operation->erase();
    }
    numDividedAccesses += elements.dividedAccesses;

    // Addresses become heap or logical addresses.
    auto heapAddress = [&](Operation *at, uint64_t base) {
      OpBuilder rewriter(at);
      Value index = arith::ConstantOp::create(
          rewriter, at->getLoc(),
          rewriter.getI32IntegerAttr(static_cast<int32_t>(base)));
      return host::IntToPtrOp::create(rewriter, at->getLoc(),
                                      host::PtrType::get(context, 0), index)
          .getResult();
    };
    SmallVector<std::pair<Operation *, Candidate *>> addresses;
    module.walk([&](Operation *operation) {
      Operation *definition = operation;
      if (auto address = dyn_cast<host::AddressOfOp>(operation))
        definition = SymbolTable::lookupSymbolIn(module, address.getGlobal());
      else if (!isa<host::AllocaOp>(operation))
        return;
      if (Candidate *candidate = candidateOfDefinition.lookup(definition))
        addresses.emplace_back(operation, candidate);
    });
    for (auto [operation, candidate] : addresses) {
      Value address = operation->getResult(0);
      // A lifetime marker of a heap address marks nothing.
      for (Operation *user : llvm::make_early_inc_range(address.getUsers()))
        if (isa<host::LifetimeStartOp, host::LifetimeEndOp>(user))
          user->erase();
      // The address of a split object that only its rewritten accesses
      // used is gone with them.
      if (!address.use_empty() || !candidate->layout)
        address.replaceAllUsesWith(heapAddress(operation, candidate->base));
      dead.remove(operation);
      operation->erase();
    }
    for (Candidate *candidate : placed)
      if (candidate->object->global)
        candidate->object->global.erase();

    // What the rewritten accesses of split objects computed their addresses
    // with, and nothing else uses, is gone too.
    while (!dead.empty()) {
      Operation *operation = dead.pop_back_val();
      if (!operation->use_empty() || !isMemoryEffectFree(operation) ||
          operation->getNumRegions() ||
          operation->hasTrait<OpTrait::IsTerminator>())
        continue;
      for (Value operand : operation->getOperands())
        if (Operation *definition = operand.getDefiningOp())
          dead.insert(definition);
      operation->erase();
    }

    writeHeaps(module, candidates, placed, classes, imageBytes, heapBytes,
               heapLength, imageLength);
  }

  /// Names every alloca by its position in its function before any moves.
  static void nameAllocas(ModuleOp module) {
    Builder builder(module.getContext());
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      unsigned index = 0;
      function.walk([&](host::AllocaOp alloca) {
        alloca->setAttr(
            "vrc.object_name",
            builder.getStringAttr(
                (function.getSymName() + ":alloca" + Twine(index++)).str()));
      });
    }
  }

  /// Which objects of `module` are placed, and why the others stay raw,
  /// from `analysis` of it.
  static Decision decide(ModuleOp module, const HostPointsTo &analysis) {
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

    Decision decision;
    SmallVector<Candidate, 0> &candidates = decision.candidates;
    llvm::DenseMap<HostMemoryObject *, unsigned> &candidateOf =
        decision.candidateOf;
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
        candidate.reason =
            accessReason(analysis, *object, candidate.bytes, candidate.layout);
      if (candidate.reason.empty() && object->global &&
          object->global.getRelocations())
        candidate.reason = "relocated_initializer";
      if (!candidate.reason.empty())
        candidate.layout.reset();
      candidateOf[object] = candidates.size();
      candidates.push_back(std::move(candidate));
    }

    // An access that may reach a placed object must reach only placed
    // objects of its layout: its address is a heap address, and the element
    // it reaches is known at compile time. Each end of a memory operation
    // is such an access; a copy of split objects has both ends of one
    // layout, while a copy of a Byte heap object may have its other end in
    // the raw heap. Dropping one object can make the accesses of another
    // shared, so iterate.
    auto placeable = [&](HostMemoryObject *object) -> Candidate * {
      auto found = candidateOf.find(object);
      if (found == candidateOf.end() ||
          !candidates[found->second].reason.empty())
        return nullptr;
      return &candidates[found->second];
    };
    // Whether every target of `pointer` is placed with the layout `key`.
    auto onlyLayout = [&](Value pointer, StringRef key) {
      const HostPointsToSet &info = analysis.pointsTo(pointer);
      return !info.unknown &&
             llvm::all_of(info.targets, [&](const auto &target) {
               Candidate *other =
                   target.first ? placeable(target.first) : nullptr;
               return other && other->layoutKey() == key;
             });
    };
    // First the addresses shared by objects of different layouts, all at
    // once: each of them is the reason of both, whichever comes first.
    SmallVector<std::pair<Candidate *, std::string>> mixed;
    for (Candidate &candidate : candidates)
      if (candidate.reason.empty())
        if (std::string reason = sharedReason(analysis, candidate, placeable,
                                              onlyLayout, /*layoutsOnly=*/true);
            !reason.empty())
          mixed.emplace_back(&candidate, std::move(reason));
    for (auto &[candidate, reason] : mixed) {
      candidate->reason = std::move(reason);
      candidate->layout.reset();
    }
    bool changed;
    do {
      changed = false;
      for (Candidate &candidate : candidates) {
        if (!candidate.reason.empty())
          continue;
        std::string reason = sharedReason(analysis, candidate, placeable,
                                          onlyLayout, /*layoutsOnly=*/false);
        if (reason.empty())
          continue;
        candidate.reason = std::move(reason);
        candidate.layout.reset();
        changed = true;
      }
    } while (changed);

    return decision;
  }

  /// Replaces a load, store or memory operation of split objects of
  /// `layoutClass` with the accesses of their parts.
  void rewriteSplitAccess(Operation *operation, ArrayRef<PointerPlan> operands,
                          IndexBuilder &elements) {
    OpBuilder &rewriter = elements.rewriter;
    const Layout &layout = operands.front().layoutClass->layout;
    Location location = operation->getLoc();
    auto byteAddress = [&](Value index) {
      rewriter.setInsertionPoint(operation);
      return host::IntToPtrOp::create(
          rewriter, location, host::PtrType::get(rewriter.getContext(), 0),
          index);
    };
    if (isa<host::LoadOp, host::StoreOp>(operation)) {
      auto store = dyn_cast<host::StoreOp>(operation);
      Value pointer = operation->getOperand(store ? 1 : 0);
      const Field *field = layout.at(operands.front().offset);
      assert(field && "a placed access reaches a field of its layout");
      Value index = elements.element(operation, pointer, operands.front(),
                                     field->offset, field->heap, field->rank);
      rewriter.setInsertionPoint(operation);
      if (field->heap == byteHeap) {
        Value address = byteAddress(index);
        rewriter.setInsertionPoint(operation);
        if (store) {
          host::ByteHeapStoreOp::create(rewriter, location, store.getValue(),
                                        address);
        } else {
          auto load = cast<host::LoadOp>(operation);
          load.getResult().replaceAllUsesWith(host::ByteHeapLoadOp::create(
              rewriter, location, load.getResult().getType(), address));
        }
        return;
      }
      if (store) {
        host::TypedHeapStoreOp::create(rewriter, location, store.getValue(),
                                       field->heap, index);
      } else {
        auto load = cast<host::LoadOp>(operation);
        load.getResult().replaceAllUsesWith(host::TypedHeapLoadOp::create(
            rewriter, location, load.getResult().getType(), field->heap,
            index));
      }
      return;
    }
    Value bytes = byteCount(operation);
    for (StringRef heap : splitHeaps) {
      if (!layout.fieldsIn(heap))
        continue;
      Value destination = elements.element(operation, operation->getOperand(0),
                                           operands[0], 0, heap, 0);
      Value count = elements.count(operation, bytes, layout, heap);
      if (auto fill = dyn_cast<host::MemsetOp>(operation)) {
        rewriter.setInsertionPoint(operation);
        if (heap == byteHeap)
          host::ByteHeapFillOp::create(rewriter, location,
                                       byteAddress(destination),
                                       fill.getByteValue(), count);
        else
          host::TypedHeapClearOp::create(rewriter, location, heap, destination,
                                         count);
        continue;
      }
      Value source = elements.element(operation, operation->getOperand(1),
                                      operands[1], 0, heap, 0);
      rewriter.setInsertionPoint(operation);
      if (heap == byteHeap) {
        Value to = byteAddress(destination);
        Value from = byteAddress(source);
        rewriter.setInsertionPoint(operation);
        host::ByteHeapCopyOp::create(rewriter, location, to, from, count);
      } else {
        host::TypedHeapCopyOp::create(rewriter, location, heap, destination,
                                      source, count);
      }
    }
  }

  /// Records the heaps in the module attributes `vrc.byte_heap` and
  /// `vrc.typed_heaps`.
  void writeHeaps(ModuleOp module, ArrayRef<Candidate> candidates,
                  ArrayRef<Candidate *> placed, ArrayRef<LayoutClass> classes,
                  uint64_t imageBytes, uint64_t heapBytes,
                  llvm::StringMap<uint64_t> &heapLength,
                  llvm::StringMap<uint64_t> &imageLength) {
    MLIRContext *context = module.getContext();
    Builder builder(context);
    auto integer = [&](StringRef name, uint64_t value) {
      return builder.getNamedAttr(
          name, builder.getI64IntegerAttr(static_cast<int64_t>(value)));
    };
    auto string = [&](StringRef name, StringRef value) {
      return builder.getNamedAttr(name, builder.getStringAttr(value));
    };

    // The initial images: whole objects of the Byte heap, and the parts of
    // initialized split objects.
    SmallVector<int8_t> byteImage(imageBytes > reservedBytes ? imageBytes : 0,
                                  0);
    llvm::StringMap<SmallVector<int32_t>> wordImages;
    for (StringRef heap : elementHeaps)
      wordImages[heap].assign(imageLength.lookup(heap), 0);
    SmallVector<Attribute> byteObjects, splitObjects;
    for (Candidate *candidate : placed) {
      if (!candidate->layout) {
        llvm::copy(candidate->image, byteImage.begin() + candidate->base);
        byteObjects.push_back(builder.getDictionaryAttr(
            {string("name", candidate->name), string("kind", candidate->kind),
             integer("base", candidate->base),
             integer("bytes", candidate->bytes)}));
        continue;
      }
      const LayoutClass &layoutClass = *candidate->layoutClass;
      const Layout &layout = layoutClass.layout;
      SmallVector<Attribute> parts;
      for (StringRef heap : splitHeaps) {
        unsigned fields = layout.fieldsIn(heap);
        if (!fields)
          continue;
        uint64_t base =
            layoutClass.partBase.lookup(heap) + candidate->firstRecord * fields;
        SmallVector<Attribute> offsets;
        for (const Field &field : layout.fields)
          if (field.heap == heap)
            offsets.push_back(builder.getI64IntegerAttr(field.offset));
        parts.push_back(builder.getDictionaryAttr(
            {string("heap", heap), integer("base", base),
             integer("length", candidate->records * fields),
             builder.getNamedAttr("fields", builder.getArrayAttr(offsets))}));
        if (candidate->image.empty())
          continue;
        for (uint64_t record = 0; record < candidate->records; ++record)
          for (const Field &field : layout.fields) {
            uint64_t start = record * layout.stride + field.offset;
            if (field.heap != heap || start + field.width > candidate->bytes)
              continue;
            uint64_t index = base + record * fields + field.rank;
            uint32_t value = 0;
            for (uint64_t byte = 0; byte < field.width; ++byte)
              value |= static_cast<uint32_t>(
                           static_cast<uint8_t>(candidate->image[start + byte]))
                       << (8 * byte);
            if (heap == byteHeap)
              byteImage[index] = static_cast<int8_t>(value);
            else
              wordImages[heap][index] = static_cast<int32_t>(value);
          }
      }
      splitObjects.push_back(builder.getDictionaryAttr(
          {string("name", candidate->name), string("kind", candidate->kind),
           integer("bytes", candidate->bytes),
           integer("logical_base", candidate->base),
           integer("stride", layout.stride),
           builder.getNamedAttr("parts", builder.getArrayAttr(parts))}));
    }
    if (heapBytes > reservedBytes)
      module->setAttr(
          "vrc.byte_heap",
          builder.getDictionaryAttr(
              {integer("bytes", heapBytes),
               builder.getNamedAttr("initial_value",
                                    DenseI8ArrayAttr::get(context, byteImage)),
               builder.getNamedAttr("objects",
                                    builder.getArrayAttr(byteObjects))}));
    if (classes.empty())
      return;
    SmallVector<NamedAttribute> heaps;
    for (auto [heap, key] :
         {std::pair<StringRef, StringRef>{int32Heap, "int32"},
          {singleHeap, "single"}})
      if (uint64_t length = heapLength.lookup(heap))
        heaps.push_back(builder.getNamedAttr(
            key, builder.getDictionaryAttr(
                     {integer("length", length),
                      builder.getNamedAttr("initial_value",
                                           DenseI32ArrayAttr::get(
                                               context, wordImages[heap]))})));
    // The UInt16 heap's image holds the 16 bits of each element.
    if (uint64_t length = heapLength.lookup(uint16Heap)) {
      SmallVector<int16_t> halves;
      for (int32_t value : wordImages[uint16Heap])
        halves.push_back(static_cast<int16_t>(value));
      heaps.push_back(builder.getNamedAttr(
          "uint16",
          builder.getDictionaryAttr(
              {integer("length", length),
               builder.getNamedAttr("initial_value", DenseI16ArrayAttr::get(
                                                         context, halves))})));
    }
    heaps.push_back(
        builder.getNamedAttr("objects", builder.getArrayAttr(splitObjects)));
    module->setAttr("vrc.typed_heaps", builder.getDictionaryAttr(heaps));
  }

  /// Why an access of `candidate` may reach something other than placed
  /// objects of its layout, or empty. With `layoutsOnly`, only why it may
  /// reach placed objects of another layout.
  template <typename Placeable, typename OnlyLayout>
  static std::string
  sharedReason(const HostPointsTo &analysis, const Candidate &candidate,
               Placeable &placeable, OnlyLayout &onlyLayout, bool layoutsOnly) {
    StringRef key = candidate.layoutKey();
    auto reachesRaw = [&](Value value) {
      const HostPointsToSet &pointer = analysis.pointsTo(value);
      return pointer.unknown ||
             llvm::any_of(pointer.targets, [&](const auto &target) {
               return !target.first || !placeable(target.first);
             });
    };
    for (const HostAccessRecord &access : candidate.object->accesses) {
      const HostPointsToSet &pointer = analysis.pointsTo(access.pointer);
      if (reachesRaw(access.pointer)) {
        if (layoutsOnly)
          continue;
        // A memory operation whose end may be this object or raw memory
        // would need a run-time heap choice.
        if (!isMemoryOperation(access))
          return "shared_with_raw_memory";
        return access.width ? "bulk_memory_operation"
                            : "variable_size_memory_operation";
      }
      if (!onlyLayout(access.pointer, key))
        return "shared_with_other_layout";
      if (!candidate.layout)
        continue;
      // Every object the address may reach holds the field at the same
      // offset of a record.
      if (!isMemoryOperation(access) &&
          llvm::any_of(pointer.targets, [&](const auto &target) {
            return remainder(target.second.base, candidate.layout->stride) !=
                   remainder(access.offset.base, candidate.layout->stride);
          }))
        return "shared_with_other_layout";
      // A copy of split objects has both ends of one layout.
      if (access.kind != HostAccessKind::CopyTo &&
          access.kind != HostAccessKind::CopyFrom)
        continue;
      Value other = access.operation->getOperand(
          access.kind == HostAccessKind::CopyTo ? 1 : 0);
      if ((!layoutsOnly || !reachesRaw(other)) && !onlyLayout(other, key))
        return "copy_across_layouts";
    }
    return "";
  }

  /// Whether `global` is one pointer word whose initializer is an integer,
  /// relocated at offset 0.
  static bool isPointerWord(host::GlobalOp global) {
    auto pointer = dyn_cast<host::PtrType>(global.getStorageType());
    auto integer = dyn_cast_or_null<IntegerAttr>(global.getInitialValueAttr());
    auto relocations = global.getRelocations();
    return pointer && pointer.getAddressSpace() == 0 && integer &&
           integer.getType().isInteger(32) && relocations &&
           llvm::all_of(*relocations, [](Attribute attribute) {
             auto relocation = host::GlobalRelocation::parse(attribute);
             return relocation && relocation->offset == 0;
           });
  }

  /// Why the symbol of `global` is referenced other than by an address or a
  /// relocation of a byte image, or empty.
  static std::string
  symbolReason(ModuleOp module, host::GlobalOp global,
               const llvm::DenseMap<Operation *, SmallVector<host::GlobalOp>>
                   &relocatedBy) {
    // A scalar pointer global may name a once-allocation that the static
    // constructor left in it (vrc-replace-once-host-allocations).
    bool allocation = global->hasAttr("vrc.host_allocation");
    if (auto holders = relocatedBy.find(global); holders != relocatedBy.end())
      for (host::GlobalOp holder : holders->second)
        if (!isa_and_nonnull<DenseI8ArrayAttr>(holder.getInitialValueAttr()) &&
            !(allocation && isPointerWord(holder)))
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

std::string hostObjectUseReason(const HostMemoryObject &object) {
  return PlaceHostObjectsPass::useReason(object);
}

void nameHostAllocas(ModuleOp module) {
  PlaceHostObjectsPass::nameAllocas(module);
}

std::vector<HostObjectDecision>
decideHostObjectPlacement(ModuleOp module, const HostPointsTo &analysis) {
  Decision decision = PlaceHostObjectsPass::decide(module, analysis);
  std::vector<HostObjectDecision> decisions;
  for (Candidate &candidate : decision.candidates)
    decisions.push_back(
        {candidate.object, candidate.name, std::move(candidate.reason)});
  return decisions;
}

std::string hostObjectAccessReason(const HostPointsTo &analysis,
                                   const HostMemoryObject &object,
                                   uint64_t bytes) {
  std::optional<Layout> layout;
  return accessReason(analysis, object, bytes, layout);
}
} // namespace vrc
