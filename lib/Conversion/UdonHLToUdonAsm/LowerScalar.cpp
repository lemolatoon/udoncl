#include "VRC/Conversion/Passes.h"
#include "HostStorageCapacityInternal.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/ABI/Manifest/UdonSharpABI.h"
#include "VRC/Analysis/HostStorageLiveness.h"
#include "VRC/Conversion/HostStorageCapacity.h"
#include "VRC/Support/HostLiteral.h"
#include "VRC/Support/HostStorageType.h"
#include "VRC/Support/UdonLimits.h"
#include "VRC/Dialect/UdonAsm/UdonAsmDialect.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "udoncl/array.h"
#include "udoncl/string.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/MathExtras.h"
#include <map>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LOWERUDONHLTOUDONASMPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace vm = ::vrc::udonasm;
namespace host = ::vrc::udonhl;
namespace runtime = ::vrc::vrc;

struct Slot {
  std::string name;
  std::string type;
  std::string initial;
  bool isPublic = false;
};

struct FunctionPlan {
  std::string prefix;
  SmallVector<std::string> parameterSlots;
  std::optional<std::string> resultSlot;
  std::optional<std::string> returnSlot;
  std::optional<uint64_t> entryAddress;
};

struct AsyncResumeTarget {
  int64_t frameId;
  int64_t resumePc;
  func::FuncOp function;
  Block *block;
};

struct GlobalPlan {
  std::string slot;
  MemRefType type;
  ElementsAttr initialValue;
  uint64_t base;
};

/// A SystemInt32Array or SystemSingleArray of the program: the typed globals
/// RaiseLLVMMemory keeps out of the raw heap, after the parts of the Int32 or
/// Single heap that vrc-place-host-objects placed in it.
struct GlobalBankPlan {
  std::string slot;
  Type elementType;
  uint64_t length = 0;
  SmallVector<std::pair<uint64_t, ElementsAttr>> initializers;
  /// "Int32" or "Single" when the bank is that typed heap; empty otherwise.
  std::string heap = {};
  /// The words of the heap's initial image, its first elements (float bits
  /// in the Single heap); null when the heap starts all zero.
  DenseI32ArrayAttr image = {};
};

struct ConstantPoolLocation {
  unsigned index = 0;
};

struct UnityBufferPoolEntry {
  int64_t id;
  int64_t logicalBytes;
  std::string heapSlot;
  unsigned index;
};

struct RawObjectPlan {
  std::string name;
  std::string kind;
  std::string reason;
  uint64_t base;
  uint64_t bytes;
  uint64_t alignment;
  /// Why vrc-place-host-objects kept it out of the typed heaps
  /// (`vrc.raw_heap_reason`); empty when the placement did not run.
  std::string typedHeapReason = {};
};

struct ResidentLiteralRequest {
  HostLiteralKey key;
  std::string origin;
  std::string kind;
  std::string slot;
  unsigned useCount = 0;
};

static FailureOr<StringRef> udonType(Type type) {
  return hostStorageUdonType(type);
}

static FailureOr<std::string> slotStorageKey(Type type) {
  return hostStorageKey(type);
}

/// A dispatch that directly follows the creation of its descriptor, and is
/// its only user, reads the descriptor scalars from their own slots: nothing
/// between the two operations can overwrite them, so no snapshot is needed.
static bool
dispatchReadsScalarsDirectly(::vrc::vrc::DispatchDescCreateOp descriptor) {
  Value result = descriptor.getResult();
  if (!result.hasOneUse())
    return false;
  auto dispatch =
      dyn_cast_or_null<::vrc::vrc::DispatchOp>(descriptor->getNextNode());
  return dispatch && dispatch.getDesc() == result;
}

/// The static tensor id the compatibility attribute assigns to resource
/// `index` of `dispatch`.
static std::optional<int64_t>
compatibilityStaticResourceId(::vrc::vrc::DispatchOp dispatch, size_t index) {
  auto ids = dispatch->getAttrOfType<ArrayAttr>("vrc.unity_static_tensor_ids");
  if (ids && index < ids.size())
    if (auto id = dyn_cast<IntegerAttr>(ids[index]); id && id.getInt() >= 0)
      return id.getInt();
  return std::nullopt;
}

/// The static tensor id `resource` is defined from, looking through token
/// conversions.
static std::optional<int64_t> tracedStaticResourceId(Value resource) {
  llvm::SmallPtrSet<Operation *, 4> visited;
  while (Operation *definition = resource.getDefiningOp()) {
    if (!visited.insert(definition).second)
      break;
    if (auto staticBuffer = dyn_cast<::vrc::vrc::StaticBufferOp>(definition))
      return staticBuffer.getResourceId();
    auto cast = dyn_cast<UnrealizedConversionCastOp>(definition);
    if (!cast || cast.getInputs().size() != 1)
      break;
    resource = cast.getInputs().front();
  }
  return std::nullopt;
}

/// The static tensor resource `index` of `dispatch` reads, if any.
static std::optional<int64_t> staticResourceId(::vrc::vrc::DispatchOp dispatch,
                                               size_t index) {
  if (auto compatibility = compatibilityStaticResourceId(dispatch, index))
    return compatibility;
  return tracedStaticResourceId(dispatch.getResources()[index]);
}

/// The Unity heap slot (a fixed entry of the buffer pool) resource `index` of
/// `dispatch` is bound through, or an empty string when the resource is
/// selected by its run-time token.
static StringRef resourceHeapSlot(::vrc::vrc::DispatchOp dispatch,
                                  size_t index) {
  auto slots =
      dispatch->getAttrOfType<ArrayAttr>("vrc.unity_resource_heap_slots");
  if (slots && index < slots.size())
    if (auto slot = dyn_cast<StringAttr>(slots[index]))
      return slot.getValue();
  return {};
}

/// What one dispatch binds to one material property (a kernel argument, or
/// the render target).
struct MaterialBinding {
  enum class Source {
    /// Not bindable through the material plan (malformed descriptor).
    None,
    /// The compile-time constant of a scalar argument.
    Constant,
    /// An immutable static tensor.
    StaticTensor,
    /// A fixed entry of the Unity buffer pool.
    HeapSlot,
    /// A buffer selected by its run-time token.
    Token,
    /// A scalar known only at run time.
    Runtime,
  };
  Source source = Source::None;
  int64_t staticTensorId = 0;
  Attribute constant;
  std::string heapSlot;

  /// Whether the bound value is the same on every execution of the program:
  /// the buffer pool and the static tensor table are immutable after the
  /// program is bound, so a pool entry or a static tensor is as fixed as a
  /// constant.
  bool isFixed() const {
    return source == Source::Constant || source == Source::StaticTensor ||
           source == Source::HeapSlot;
  }

  bool operator==(const MaterialBinding &other) const {
    return source == other.source && staticTensorId == other.staticTensorId &&
           constant == other.constant && heapSlot == other.heapSlot;
  }
  bool operator!=(const MaterialBinding &other) const {
    return !(*this == other);
  }
};

/// What `dispatch` binds to each kernel argument; the output argument's entry
/// describes the render target.
static SmallVector<MaterialBinding>
dispatchMaterialBindings(::vrc::vrc::DispatchOp dispatch) {
  using Source = MaterialBinding::Source;
  SmallVector<MaterialBinding> bindings;
  auto descriptor =
      dispatch.getDesc().getDefiningOp<::vrc::vrc::DispatchDescCreateOp>();
  size_t scalarIndex = 0, bufferIndex = 0;
  for (Attribute kindValue : dispatch.getArgumentKinds()) {
    MaterialBinding &binding = bindings.emplace_back();
    auto kind = dyn_cast<StringAttr>(kindValue);
    if (!kind || !descriptor)
      continue;
    if (kind.getValue() == "buffer") {
      size_t index = bufferIndex++;
      if (index >= dispatch.getResources().size())
        continue;
      // The same precedence as the dispatch lowering: a static tensor, then
      // a fixed pool entry, then the run-time token.
      if (std::optional<int64_t> id = staticResourceId(dispatch, index)) {
        binding.source = Source::StaticTensor;
        binding.staticTensorId = *id;
      } else if (StringRef slot = resourceHeapSlot(dispatch, index);
                 !slot.empty()) {
        binding.source = Source::HeapSlot;
        binding.heapSlot = slot.str();
      } else {
        binding.source = Source::Token;
      }
      continue;
    }
    size_t index = scalarIndex++;
    if (index >= descriptor.getScalars().size())
      continue;
    Attribute constant;
    if (matchPattern(descriptor.getScalars()[index], m_Constant(&constant))) {
      binding.source = Source::Constant;
      binding.constant = constant;
    } else {
      binding.source = Source::Runtime;
    }
  }
  return bindings;
}

/// How the dispatches through one material bind one of its properties.
enum class MaterialBindMode {
  /// Set by every dispatch.
  Always,
  /// Every dispatch binds the same fixed value: the first dispatch through
  /// the material sets it and later ones skip it.
  Once,
  /// The value is an i32 (a scalar, or a buffer token that determines the
  /// texture) remembered in a per-material cache slot: a dispatch sets the
  /// property only when the value differs from the one the material holds.
  Cached,
};

/// The binding plan of one Unity dispatch material.
struct DispatchMaterialPlan {
  /// One mode per kernel argument; the output argument's mode is `target`.
  SmallVector<MaterialBindMode> arguments;
  /// How the render target texture is selected: Once for one fixed pool
  /// entry, Cached for a run-time token, Always for a mix of both.
  MaterialBindMode target = MaterialBindMode::Always;
  int64_t outputArgument = -1;

  /// Whether a dispatch through the material keeps per-material state.
  bool isStateful() const {
    return target != MaterialBindMode::Always ||
           llvm::any_of(arguments, [](MaterialBindMode mode) {
             return mode != MaterialBindMode::Always;
           });
  }
};

/// The argument index of the output (render target) of `dispatch`.
static int64_t dispatchOutputArgument(::vrc::vrc::DispatchOp dispatch) {
  auto outputIndex =
      dispatch->getAttrOfType<IntegerAttr>("vrc.unity_output_resource_index");
  int64_t output = outputIndex ? outputIndex.getInt() : 0;
  int64_t bufferIndex = 0;
  for (auto [argumentIndex, kindValue] :
       llvm::enumerate(dispatch.getArgumentKinds())) {
    auto kind = dyn_cast<StringAttr>(kindValue);
    if (!kind || kind.getValue() != "buffer")
      continue;
    if (bufferIndex++ == output)
      return static_cast<int64_t>(argumentIndex);
  }
  return -1;
}

/// Whether the sign bit of the i32 `value` is clear on every execution.
static bool isKnownNonNegative(Value value, unsigned depth = 0) {
  llvm::APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return constant.isNonNegative();
  Operation *definition = value.getDefiningOp();
  if (!definition || depth == 4)
    return false;
  // Narrower integers are zero-extended, and lengths and UTF-16 code units
  // are never negative.
  if (auto extension = dyn_cast<arith::ExtUIOp>(definition))
    return extension.getIn().getType().getIntOrFloatBitWidth() < 32;
  if (isa<::vrc::udonhl::StringLengthOp, ::vrc::udonhl::StringCodeUnitOp,
          ::vrc::udonhl::Int32ArrayLengthOp>(definition))
    return true;
  if (auto bitAnd = dyn_cast<arith::AndIOp>(definition))
    return isKnownNonNegative(bitAnd.getLhs(), depth + 1) ||
           isKnownNonNegative(bitAnd.getRhs(), depth + 1);
  if (auto bitOr = dyn_cast<arith::OrIOp>(definition))
    return isKnownNonNegative(bitOr.getLhs(), depth + 1) &&
           isKnownNonNegative(bitOr.getRhs(), depth + 1);
  if (auto shift = dyn_cast<arith::ShRUIOp>(definition)) {
    if (matchPattern(shift.getRhs(), m_ConstantInt(&constant)) &&
        constant.ugt(0) && constant.ult(32))
      return true;
    return isKnownNonNegative(shift.getLhs(), depth + 1);
  }
  if (auto shift = dyn_cast<arith::ShRSIOp>(definition))
    return isKnownNonNegative(shift.getLhs(), depth + 1);
  if (auto remainder = dyn_cast<arith::RemSIOp>(definition))
    return isKnownNonNegative(remainder.getLhs(), depth + 1);
  if (auto select = dyn_cast<arith::SelectOp>(definition))
    return isKnownNonNegative(select.getTrueValue(), depth + 1) &&
           isKnownNonNegative(select.getFalseValue(), depth + 1);
  return false;
}

static StringRef arrayLoadExtern(MemRefType type) {
  if (type.getElementType().isF32())
    return "SystemSingleArray.__Get__SystemInt32__SystemSingle";
  if (type.getElementType().isInteger(32))
    return "SystemInt32Array.__Get__SystemInt32__SystemInt32";
  return {};
}

static StringRef arrayStoreExtern(MemRefType type) {
  if (type.getElementType().isF32())
    return "SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid";
  if (type.getElementType().isInteger(32))
    return "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid";
  return {};
}

static FailureOr<UdonSharpMethodABI>
methodABI(func::FuncOp function, UdonSharpABIBuilder &abiBuilder) {
  auto publicNameAttr = function->getAttrOfType<StringAttr>("vrc.public_name");
  StringRef publicName =
      publicNameAttr ? publicNameAttr.getValue() : function.getSymName();
  if (!isUdonSharpIdentifier(publicName))
    return failure();

  SmallVector<std::string> ownedNames;
  SmallVector<StringRef> parameterNames;
  if (auto names = function->getAttrOfType<ArrayAttr>("vrc.parameter_names")) {
    if (names.size() != function.getNumArguments())
      return failure();
    for (Attribute name : names) {
      auto string = dyn_cast<StringAttr>(name);
      if (!string || !isUdonSharpIdentifier(string.getValue()))
        return failure();
      parameterNames.push_back(string.getValue());
    }
  } else {
    ownedNames.reserve(function.getNumArguments());
    parameterNames.reserve(function.getNumArguments());
    for (unsigned index = 0; index < function.getNumArguments(); ++index)
      ownedNames.push_back(defaultUdonSharpParameterName(index));
    for (const std::string &name : ownedNames)
      parameterNames.push_back(name);
  }
  return abiBuilder.buildMethod(publicName, parameterNames,
                                function.getNumResults() != 0);
}

static StringRef binaryExtern(Operation *operation) {
  auto integerSignature = [&](StringRef name) -> StringRef {
    Type type = operation->getOperand(0).getType();
    StringRef systemType = type.isInteger(64) ? "SystemInt64" : "SystemInt32";
    static thread_local std::string signature;
    signature = systemType.str() + ".__op_" + name.str() + "__" +
                systemType.str() + "_" + systemType.str() + "__" +
                systemType.str();
    return signature;
  };
  if (isa<arith::AddIOp>(operation))
    return integerSignature("Addition");
  if (isa<arith::SubIOp>(operation))
    return integerSignature("Subtraction");
  if (isa<arith::MulIOp>(operation))
    return integerSignature("Multiplication");
  if (isa<arith::DivSIOp>(operation))
    return integerSignature("Division");
  if (isa<arith::RemSIOp>(operation))
    return integerSignature("Modulus");
  if (isa<arith::AndIOp>(operation))
    return integerSignature("LogicalAnd");
  if (isa<arith::OrIOp>(operation))
    return integerSignature("LogicalOr");
  if (isa<arith::XOrIOp>(operation))
    return integerSignature("LogicalXor");
  if (isa<arith::ShLIOp>(operation)) {
    Type type = operation->getOperand(0).getType();
    return type.isInteger(64)
               ? "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__"
                 "SystemInt64"
               : "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                 "SystemInt32";
  }
  if (isa<arith::ShRSIOp>(operation)) {
    Type type = operation->getOperand(0).getType();
    return type.isInteger(64)
               ? "SystemInt64.__op_RightShift__SystemInt64_SystemInt32__"
                 "SystemInt64"
               : "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
                 "SystemInt32";
  }
  if (isa<arith::AddFOp>(operation))
    return "SystemSingle.__op_Addition__SystemSingle_SystemSingle__"
           "SystemSingle";
  if (isa<arith::SubFOp>(operation))
    return "SystemSingle.__op_Subtraction__SystemSingle_SystemSingle__"
           "SystemSingle";
  if (isa<arith::MulFOp>(operation))
    return "SystemSingle.__op_Multiplication__SystemSingle_SystemSingle__"
           "SystemSingle";
  if (isa<arith::DivFOp>(operation))
    return "SystemSingle.__op_Division__SystemSingle_SystemSingle__"
           "SystemSingle";
  return {};
}

static StringRef comparisonExtern(arith::CmpIOp operation) {
  StringRef name;
  switch (operation.getPredicate()) {
  case arith::CmpIPredicate::eq:
    name = "Equality";
    break;
  case arith::CmpIPredicate::ne:
    name = "Inequality";
    break;
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
    name = "LessThan";
    break;
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
    name = "LessThanOrEqual";
    break;
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt:
    name = "GreaterThan";
    break;
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge:
    name = "GreaterThanOrEqual";
    break;
  default:
    return {};
  }
  static thread_local std::string signature;
  StringRef systemType = operation.getLhs().getType().isInteger(64)
                             ? "SystemInt64"
                             : "SystemInt32";
  signature = systemType.str() + ".__op_" + name.str() + "__" +
              systemType.str() + "_" + systemType.str() + "__SystemBoolean";
  return signature;
}

static StringRef comparisonExtern(arith::CmpFOp operation) {
  StringRef name;
  switch (operation.getPredicate()) {
  case arith::CmpFPredicate::OEQ:
    name = "Equality";
    break;
  // C# != is true when an operand is NaN: it is une, not one.
  case arith::CmpFPredicate::UNE:
    name = "Inequality";
    break;
  case arith::CmpFPredicate::OLT:
    name = "LessThan";
    break;
  case arith::CmpFPredicate::OLE:
    name = "LessThanOrEqual";
    break;
  case arith::CmpFPredicate::OGT:
    name = "GreaterThan";
    break;
  case arith::CmpFPredicate::OGE:
    name = "GreaterThanOrEqual";
    break;
  default:
    return {};
  }
  static thread_local std::string signature;
  signature = "SystemSingle.__op_" + name.str() +
              "__SystemSingle_SystemSingle__SystemBoolean";
  return signature;
}

struct ScalarLoweringOptions {
  unsigned materializationLimit = 0;
  unsigned rawAddressCacheLimit = 0;
  unsigned unityBufferIdRematerializationCount = 0;
  unsigned unityBufferIdRematerializationAddressDelta = 0;
  unsigned unityBufferIdRematerializationAttempts = 0;
  bool enforceCapacity = true;
};

class ScalarLowering {
public:
  ScalarLowering(ModuleOp module, ScalarLoweringOptions options)
      : module(module), builder(module.getContext()),
        materializationLimit(options.materializationLimit),
        rawAddressCacheLimit(options.rawAddressCacheLimit),
        unityBufferIdRematerializationCount(
            options.unityBufferIdRematerializationCount),
        unityBufferIdRematerializationAddressDelta(
            options.unityBufferIdRematerializationAddressDelta),
        unityBufferIdRematerializationAttempts(
            options.unityBufferIdRematerializationAttempts),
        enforceCapacity(options.enforceCapacity),
        externalRawHeapInitialization(
            module->hasAttr("vrc.external_raw_heap_initialization")) {
    builder.setInsertionPointToEnd(module.getBody());
  }

  LogicalResult run() {
    Operation *residualSpill = nullptr;
    module.walk([&](Operation *operation) {
      if (!residualSpill &&
          isa<host::SpillLoadOp, host::SpillStoreOp>(operation))
        residualSpill = operation;
    });
    if (residualSpill)
      return residualSpill->emitError(
          "async persistent storage must be materialized to SSA before "
          "scalar Udon lowering");

    SmallVector<func::FuncOp> functions;
    SmallVector<func::FuncOp> exportsToLower;
    SmallVector<func::FuncOp> internalsToLower;
    llvm::SmallSet<int64_t, 8> exportIds;
    llvm::SmallSet<std::string, 8> eventNames;
    llvm::SmallSet<std::string, 8> publicNames;
    bool hasCompilerAsyncABI = false;
    if (failed(planUnityBufferPool()) || failed(planByteHeap()) ||
        failed(planTypedHeaps()) || failed(planRawMemory()) ||
        failed(planVaStack()))
      return failure();
    planDispatchMaterials();
    if (module->hasAttr(kTrackIssuedDeviceWorkAttr)) {
      addSlot(kIssuedDeviceWorkSlot, "SystemInt64", "null", true);
      addSlot(kIssuedDeviceWorkActiveSlot, "SystemBoolean", "null", true);
    }
    if (module->hasAttr("vrc.debug_compiler_phases")) {
      llvm::errs() << "udonclc-scalar-lowering=raw-memory-planned"
                   << " raw_heap_bytes=" << rawHeapBytes << "\n";
      llvm::errs().flush();
    }
    for (memref::GlobalOp global : module.getOps<memref::GlobalOp>()) {
      auto type = global.getType();
      auto initial = global.getInitialValue();
      auto elements =
          initial ? dyn_cast<ElementsAttr>(*initial) : ElementsAttr();
      if (type.getRank() != 1 || !type.hasStaticShape() ||
          type.getNumElements() <= 0 || type.getNumElements() > INT32_MAX ||
          (!type.getElementType().isInteger(32) &&
           !type.getElementType().isF32()) ||
          !elements ||
          elements.getNumElements() !=
              static_cast<uint64_t>(type.getNumElements()))
        return global.emitError(
            "Udon global requires an initialized fixed i32/f32 array");
      std::string storageKey = type.getElementType().isF32() ? "f32" : "i32";
      auto bank = globalBankIndices.find(storageKey);
      unsigned bankIndex;
      if (bank == globalBankIndices.end()) {
        bankIndex = globalBanks.size();
        std::string slot = "__vrc_global_bank_" + storageKey;
        addSlot(slot,
                type.getElementType().isF32() ? "SystemSingleArray"
                                              : "SystemInt32Array",
                "null", externalRawHeapInitialization);
        globalBanks.push_back(
            GlobalBankPlan{std::move(slot), type.getElementType()});
        // A bank of typed globals alone is the Int32 or Single heap too.
        globalBanks.back().heap =
            type.getElementType().isF32() ? "Single" : "Int32";
        globalBankIndices.try_emplace(storageKey, bankIndex);
      } else {
        bankIndex = bank->second;
      }
      GlobalBankPlan &bankPlan = globalBanks[bankIndex];
      if (static_cast<uint64_t>(type.getNumElements()) >
          static_cast<uint64_t>(INT32_MAX) - bankPlan.length)
        return global.emitError(
            "packed Udon typed global bank exceeds SystemInt32 indexing");
      uint64_t base = bankPlan.length;
      bankPlan.length += static_cast<uint64_t>(type.getNumElements());
      bankPlan.initializers.emplace_back(base, elements);
      globalPlans.try_emplace(global.getSymName(),
                              GlobalPlan{bankPlan.slot, type, elements, base});
    }
    if (needsGlobalInitialization()) {
      addSlot(globalInitializedSlot, "SystemInt32", "0", false);
      addSlot(globalOneSlot, "SystemInt32", "1", false);
      addSlot(globalReadySlot, "SystemBoolean", "null", false);
    }
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      auto exportId = function->getAttrOfType<IntegerAttr>("vrc.export_id");
      bool compilerCompletion =
          function->hasAttr("vrc.compiler_async_completion");
      hasCompilerAsyncABI |= compilerCompletion;
      if (exportId && compilerCompletion)
        return function.emitError(
            "compiler async completion cannot be a public C export");
      if (compilerCompletion &&
          (function.getNumArguments() != 2 ||
           !function.getArgumentTypes()[0].isInteger(32) ||
           !function.getArgumentTypes()[1].isInteger(32) ||
           function.getNumResults() != 0))
        return function.emitError(
            "compiler async completion requires (i32, i32) -> ()");
      if (exportId && (exportId.getInt() <= 0 ||
                       !exportIds.insert(exportId.getInt()).second))
        return function.emitError("requires a unique positive vrc.export_id");
      if (function.isExternal())
        return function.emitError(
            "Udon lowering requires runtime intrinsics to be substituted and "
            "every remaining function to be defined");
      if (exportId && function.isPrivate())
        return function.emitError("a Udon export cannot be private");
      if (function.getNumResults() > 1)
        return function.emitError(
            "initial scalar Udon ABI supports at most one result");
      for (Type type : function.getArgumentTypes())
        if (failed(udonType(type)))
          return function.emitError("unsupported scalar Udon argument type");
      for (Type type : function.getResultTypes())
        if (failed(udonType(type)))
          return function.emitError("unsupported scalar Udon result type");
      functions.push_back(function);
      (exportId || compilerCompletion ? exportsToLower : internalsToLower)
          .push_back(function);
    }
    if (exportsToLower.empty())
      return module.emitError(
          "scalar Udon lowering requires at least one export");

    llvm::sort(exportsToLower, [](func::FuncOp lhs, func::FuncOp rhs) {
      auto left = lhs->getAttrOfType<IntegerAttr>("vrc.export_id");
      auto right = rhs->getAttrOfType<IntegerAttr>("vrc.export_id");
      if (bool(left) != bool(right))
        return bool(left);
      if (!left)
        return lhs.getSymName() < rhs.getSymName();
      return left.getInt() < right.getInt();
    });
    llvm::sort(internalsToLower, [](func::FuncOp lhs, func::FuncOp rhs) {
      return lhs.getSymName() < rhs.getSymName();
    });
    functions.clear();
    llvm::append_range(functions, exportsToLower);
    llvm::append_range(functions, internalsToLower);
    planMaterializedConstants(functions);
    if (externalRawHeapInitialization && rawHeapBytes) {
      SmallVector<int8_t> image(rawHeapBytes, 0);
      for (auto &entry : rawGlobalInitializers) {
        auto base = rawGlobalBases.find(entry.getKey());
        if (base == rawGlobalBases.end())
          return module.emitError("raw global initializer has no heap base");
        llvm::copy(entry.getValue().asArrayRef(), image.begin() + base->second);
      }
      for (auto [index, value] : llvm::enumerate(constantPoolValues)) {
        uint64_t byteOffset =
            (constantPoolWordBase + static_cast<uint64_t>(index)) * 4;
        for (unsigned byte = 0; byte < 4; ++byte)
          image[byteOffset + byte] =
              static_cast<int8_t>((value >> (byte * 8)) & 0xff);
      }
      module->setAttr("udonasm.raw_heap_initializer",
                      DenseI8ArrayAttr::get(module.getContext(), image));
    }
    if (externalRawHeapInitialization) {
      SmallVector<Attribute> initializers = typedHeapInitializers();
      if (!initializers.empty())
        module->setAttr("udonasm.typed_heap_initializers",
                        ArrayAttr::get(module.getContext(), initializers));
    }
    bool hasAsyncTransfers = false;
    module.walk([&](Operation *operation) {
      hasAsyncTransfers |=
          isa<runtime::BufferUploadOp, runtime::BufferReadbackOp>(operation);
    });
    if (hasAsyncTransfers || hasCompilerAsyncABI) {
      addSlot(asyncCompletionStatusSlot, "SystemInt32", "0", true);
      addSlot(asyncCompletionObjectSlot, "SystemInt32", "0", true);
      addSlot(asyncPendingObjectSlot, "SystemInt32", "0", true);
      addSlot(asyncPendingYieldSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandKindSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandBufferSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandOffsetSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandSizeSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandPointerSlot, "SystemInt32", "0", true);
      addSlot(asyncEventSlot, "SystemInt32", "1", false);
    }

    UdonSharpABIBuilder abiBuilder;
    for (func::FuncOp function : exportsToLower) {
      if (function->hasAttr("vrc.compiler_async_completion")) {
        auto event = function->getAttrOfType<StringAttr>("vrc.udon_event");
        if (!event || event.getValue().empty() ||
            !eventNames.insert(event.getValue().str()).second)
          return function.emitError(
              "compiler async completion requires a unique Udon event");
        continue;
      }
      auto abi = methodABI(function, abiBuilder);
      if (failed(abi))
        return function.emitError(
            "invalid UdonSharp public or parameter identifier ABI");
      if (!publicNames.insert(abi->publicName).second)
        return function.emitError("duplicate UdonSharp public export name");
      if (auto explicitEvent =
              function->getAttrOfType<StringAttr>("vrc.udon_event"))
        if (explicitEvent.getValue() != abi->eventName)
          return function.emitError(
              "vrc.udon_event does not match the pinned UdonSharp ABI");
      if (!eventNames.insert(abi->eventName).second)
        return function.emitError("duplicate UdonSharp export event name");
      methodABIs.try_emplace(function.getOperation(), std::move(*abi));
    }

    llvm::DenseMap<Operation *, unsigned> internalSlotBanks;
    {
      SmallVector<func::FuncOp> bankedFunctions;
      llvm::SmallPtrSet<Operation *, 32> bankedSet;
      for (func::FuncOp function : internalsToLower) {
        if (function->hasAttr("vrc.compiler_async_dispatch"))
          continue;
        bankedFunctions.push_back(function);
        bankedSet.insert(function.getOperation());
      }

      // Every internal function returns through one static slot. Both an
      // ordinary call and an async_enter (which sets the resumed coroutine's
      // return slot to the entering site) are activations that must return
      // before the same slot is written again. Build the activation graph over
      // all internal functions, including the unbanked async dispatcher, so
      // banks are colored through dispatcher/enter edges and any activation
      // cycle is rejected instead of silently clobbering a return address.
      llvm::SmallPtrSet<Operation *, 32> internalSet;
      for (func::FuncOp function : internalsToLower)
        internalSet.insert(function.getOperation());
      llvm::DenseMap<int64_t, Operation *> coroutineByFrame;
      for (func::FuncOp function : functions)
        if (auto frame =
                function->getAttrOfType<IntegerAttr>("vrc.async_frame_id"))
          coroutineByFrame.try_emplace(frame.getInt(), function.getOperation());
      llvm::DenseMap<Operation *, SmallVector<Operation *>> callees;
      for (func::FuncOp function : internalsToLower) {
        function.walk([&](Operation *operation) {
          Operation *target = nullptr;
          if (auto enter = dyn_cast<host::AsyncEnterOp>(operation)) {
            target = coroutineByFrame.lookup(enter.getFrameId());
          } else {
            FlatSymbolRefAttr calleeAttr;
            if (auto call = dyn_cast<func::CallOp>(operation))
              calleeAttr = call.getCalleeAttr();
            else if (auto call = dyn_cast<host::CallOp>(operation))
              calleeAttr = call.getCalleeAttr();
            if (!calleeAttr)
              return;
            if (auto callee =
                    SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
                        operation, calleeAttr))
              target = callee.getOperation();
          }
          if (target && internalSet.contains(target))
            callees[function.getOperation()].push_back(target);
        });
      }

      llvm::DenseMap<Operation *, llvm::SmallPtrSet<Operation *, 32>> reachable;
      for (func::FuncOp function : internalsToLower) {
        llvm::SmallPtrSet<Operation *, 32> visited;
        SmallVector<Operation *> worklist(
            callees[function.getOperation()].begin(),
            callees[function.getOperation()].end());
        while (!worklist.empty()) {
          Operation *callee = worklist.pop_back_val();
          if (!visited.insert(callee).second)
            continue;
          llvm::append_range(worklist, callees[callee]);
        }
        if (visited.contains(function.getOperation())) {
          function.emitError(
              "recursive internal Udon call graph has no static slot plan");
          return failure();
        }
        llvm::SmallPtrSet<Operation *, 32> bankedReachable;
        for (Operation *callee : visited)
          if (bankedSet.contains(callee))
            bankedReachable.insert(callee);
        reachable.try_emplace(function.getOperation(),
                              std::move(bankedReachable));
      }

      SmallVector<func::FuncOp> coloringOrder(bankedFunctions);
      llvm::sort(coloringOrder, [&](func::FuncOp left, func::FuncOp right) {
        auto conflictDegree = [&](func::FuncOp function) {
          unsigned degree = 0;
          for (func::FuncOp candidate : bankedFunctions)
            if (candidate != function &&
                (reachable[function.getOperation()].contains(
                     candidate.getOperation()) ||
                 reachable[candidate.getOperation()].contains(
                     function.getOperation())))
              ++degree;
          return degree;
        };
        unsigned leftDegree = conflictDegree(left);
        unsigned rightDegree = conflictDegree(right);
        if (leftDegree != rightDegree)
          return leftDegree > rightDegree;
        return left.getSymName() < right.getSymName();
      });
      for (func::FuncOp function : coloringOrder) {
        llvm::SmallSet<unsigned, 16> used;
        for (func::FuncOp candidate : bankedFunctions) {
          auto color = internalSlotBanks.find(candidate.getOperation());
          if (color == internalSlotBanks.end())
            continue;
          if (reachable[function.getOperation()].contains(
                  candidate.getOperation()) ||
              reachable[candidate.getOperation()].contains(
                  function.getOperation()))
            used.insert(color->second);
        }
        unsigned color = 0;
        while (used.contains(color))
          ++color;
        internalSlotBanks.try_emplace(function.getOperation(), color);
      }
    }

    llvm::DenseSet<Operation *> allocatableConstants(materializedConstants);
    for (const auto &entry : pooledConstants)
      allocatableConstants.insert(entry.first);
    auto hostStorage = analyzeHostStorageInterference(
        module, functions, [&](Type type) { return slotStorageKey(type); },
        allocatableConstants, true);
    if (failed(hostStorage) ||
        failed(consumeDirectColorAllocations(*hostStorage)) ||
        failed(planInterproceduralValueSlots(*hostStorage)))
      return failure();
    planAddressCaches();

    for (auto [index, function] : llvm::enumerate(functions)) {
      FunctionPlan plan;
      if (auto exportId =
              function->getAttrOfType<IntegerAttr>("vrc.export_id")) {
        plan.prefix = "__vrc_f" + std::to_string(exportId.getInt()) + "_";
        const UdonSharpMethodABI &abi = methodABIs.at(function.getOperation());
        plan.parameterSlots.append(abi.parameterSlots.begin(),
                                   abi.parameterSlots.end());
        plan.resultSlot = abi.resultSlot;
      } else if (function->hasAttr("vrc.compiler_async_completion")) {
        plan.prefix = "__vrc_async_completion_";
        plan.parameterSlots = {asyncCompletionObjectSlot.str(),
                               asyncCompletionStatusSlot.str()};
      } else {
        auto bank = internalSlotBanks.find(function.getOperation());
        plan.prefix =
            bank == internalSlotBanks.end()
                ? "__vrc_internal_" + std::to_string(index) + "_"
                : "__vrc_internal_bank_" + std::to_string(bank->second) + "_";
        for (BlockArgument argument : function.getArguments()) {
          auto slot = interproceduralValueSlots.find(argument);
          if (slot == interproceduralValueSlots.end())
            return function.emitError(
                "internal argument has no interprocedural Udon slot");
          plan.parameterSlots.push_back(slot->second);
        }
        if (function.getNumResults()) {
          auto storageKey = slotStorageKey(function.getResultTypes().front());
          if (failed(storageKey))
            return function.emitError(
                "internal result has no physical Udon type");
          plan.resultSlot = plan.prefix + "result_" + *storageKey;
        }
        plan.returnSlot = plan.prefix + "return";
      }
      functionPlans.try_emplace(function.getOperation(), std::move(plan));
    }

    llvm::SmallSet<std::pair<int64_t, int64_t>, 16> resumeKeys;
    bool invalidResumeRoute = false;
    for (func::FuncOp function : functions) {
      auto frameId = function->getAttrOfType<IntegerAttr>("vrc.async_frame_id");
      function.walk([&](host::AsyncResumePointOp point) {
        std::pair<int64_t, int64_t> key(point.getFrameId(),
                                        point.getResumePc());
        if (!frameId || frameId.getInt() != key.first || key.first <= 0 ||
            key.second <= 0 || !resumeKeys.insert(key).second) {
          point.emitError("requires a unique positive frame/resume route that "
                          "matches its containing coroutine");
          invalidResumeRoute = true;
          return;
        }
        asyncResumeTargets.push_back(
            {key.first, key.second, function, point->getBlock()});
      });
    }
    if (invalidResumeRoute)
      return failure();
    llvm::sort(asyncResumeTargets, [](const AsyncResumeTarget &left,
                                      const AsyncResumeTarget &right) {
      return std::tie(left.frameId, left.resumePc) <
             std::tie(right.frameId, right.resumePc);
    });

    for (func::FuncOp function : functions)
      if (failed(lower(function)))
        return failure();

    for (auto [jump, callee] : callRelocations) {
      auto plan = functionPlans.find(callee.getOperation());
      if (plan == functionPlans.end() || !plan->second.entryAddress)
        return jump->emitError("call target was not lowered");
      jump->setAttr("target", builder.getI64IntegerAttr(static_cast<int64_t>(
                                  *plan->second.entryAddress)));
    }
    for (auto [jump, target] : asyncResumeRelocations) {
      auto found = globalBlockAddresses.find(target);
      if (found == globalBlockAddresses.end())
        return jump->emitError("async resume target was not lowered");
      jump->setAttr("target", builder.getI64IntegerAttr(
                                  static_cast<int64_t>(found->second)));
    }

    StorageSlotClassification storage = classifyStorageSlots();
    if (enforceCapacity && failed(verifyDataSlotCapacity(storage)))
      return failure();

    module->setAttr("udonasm.storage_report", storageReport(storage));

    SmallVector<Attribute> functionAddressMetadata;
    for (auto [index, function] : llvm::enumerate(functions)) {
      const FunctionPlan &plan = functionPlans.at(function.getOperation());
      if (!plan.entryAddress)
        return function.emitError("lowered Udon function has no entry address");
      uint64_t endAddress =
          index + 1 < functions.size()
              ? *functionPlans.at(functions[index + 1].getOperation())
                     .entryAddress
              : address;
      functionAddressMetadata.push_back(DictionaryAttr::get(
          module.getContext(),
          {builder.getNamedAttr("name",
                                builder.getStringAttr(function.getSymName())),
           builder.getNamedAttr("start",
                                builder.getI64IntegerAttr(*plan.entryAddress)),
           builder.getNamedAttr("end",
                                builder.getI64IntegerAttr(endAddress))}));
    }
    for (func::FuncOp function : functions)
      function.erase();
    for (memref::GlobalOp global :
         llvm::make_early_inc_range(module.getOps<memref::GlobalOp>()))
      global.erase();
    for (host::GlobalOp global :
         llvm::make_early_inc_range(module.getOps<host::GlobalOp>()))
      global.erase();
    module->setAttr("udonasm.data", dataMetadata());
    module->setAttr("udonasm.exports",
                    ArrayAttr::get(module.getContext(), exports));
    module->setAttr(
        "udonasm.functions",
        ArrayAttr::get(module.getContext(), functionAddressMetadata));
    module->setAttr("udonasm.stage", builder.getStringAttr("scalar-v1"));
    module->removeAttr("vrc.host_stage");
    return success();
  }

private:
  uint64_t rawHeapWordCount() const {
    return llvm::divideCeil(rawHeapBytes, uint64_t{4});
  }

  /// Whether an export first creates the arrays the program allocates
  /// itself: the va stack, and unless the binding initializes them, the raw
  /// heap and the typed heaps (the typed global banks, the Byte heap and the
  /// UInt16 heap).
  bool needsGlobalInitialization() const {
    bool typedHeaps = !globalBanks.empty() || byteHeapBytes || uint16HeapLength;
    return ((rawHeapBytes || typedHeaps) && !externalRawHeapInitialization) ||
           vaStackWords;
  }

  /// The bits of an initial element of a typed global.
  static uint32_t initialElementBits(Attribute value) {
    if (auto integer = dyn_cast<IntegerAttr>(value))
      return static_cast<uint32_t>(integer.getInt());
    if (auto floating = dyn_cast<FloatAttr>(value))
      return static_cast<uint32_t>(
          floating.getValue().bitcastToAPInt().getZExtValue());
    return 0;
  }

  /// The file of the initializer image of a typed heap, such as
  /// `byte-heap.bytes`.
  static std::string typedHeapInitializerPath(StringRef heap) {
    return heap.lower() + "-heap.bytes";
  }

  /// With an external initializer, the binding sets every typed heap from an
  /// image of its own (docs/architecture/host-typed-heaps.md, stage 8): the
  /// little-endian elements of the whole array, the initial values of the
  /// placed objects and of the typed globals of each bank, zeros elsewhere.
  /// The Byte heap, the Int32 and Single heaps in bank order, then the
  /// UInt16 heap.
  SmallVector<Attribute> typedHeapInitializers() {
    SmallVector<Attribute> initializers;
    auto add = [&](StringRef heap, StringRef slot, StringRef elementType,
                   uint64_t length, ArrayRef<int8_t> image) {
      initializers.push_back(builder.getDictionaryAttr(
          {builder.getNamedAttr("heap", builder.getStringAttr(heap)),
           builder.getNamedAttr("slot", builder.getStringAttr(slot)),
           builder.getNamedAttr("element_type",
                                builder.getStringAttr(elementType)),
           builder.getNamedAttr("length", builder.getI64IntegerAttr(
                                              static_cast<int64_t>(length))),
           builder.getNamedAttr(
               "initializer",
               builder.getStringAttr(typedHeapInitializerPath(heap))),
           builder.getNamedAttr(
               "image", DenseI8ArrayAttr::get(module.getContext(), image))}));
    };
    if (byteHeapBytes) {
      SmallVector<int8_t> image(byteHeapBytes, 0);
      if (byteHeapImage)
        llvm::copy(byteHeapImage.asArrayRef(), image.begin());
      add("Byte", byteHeapSlot, "SystemByte", byteHeapBytes, image);
    }
    for (const GlobalBankPlan &bank : globalBanks) {
      SmallVector<int8_t> image(4 * bank.length, 0);
      auto write = [&](uint64_t index, uint32_t bits) {
        for (unsigned byte = 0; byte < 4; ++byte)
          image[4 * index + byte] =
              static_cast<int8_t>((bits >> (byte * 8)) & 0xff);
      };
      if (bank.image)
        for (auto [index, word] : llvm::enumerate(bank.image.asArrayRef()))
          write(index, static_cast<uint32_t>(word));
      for (auto [base, initializer] : bank.initializers) {
        uint64_t index = base;
        for (Attribute value : initializer.getValues<Attribute>())
          write(index++, initialElementBits(value));
      }
      add(bank.heap, bank.slot,
          bank.elementType.isF32() ? "SystemSingle" : "SystemInt32",
          bank.length, image);
    }
    if (uint16HeapLength) {
      SmallVector<int8_t> image(2 * uint16HeapLength, 0);
      if (uint16HeapImage)
        llvm::copy(uint16HeapImageBytes(), image.begin());
      add("UInt16", uint16HeapSlot, "SystemUInt16", uint16HeapLength, image);
    }
    return initializers;
  }

  /// The little-endian bytes of the initial image of the UInt16 heap.
  SmallVector<int8_t> uint16HeapImageBytes() const {
    SmallVector<int8_t> bytes;
    for (int16_t element : uint16HeapImage.asArrayRef())
      for (unsigned byte = 0; byte < 2; ++byte)
        bytes.push_back(static_cast<int8_t>(
            (static_cast<uint16_t>(element) >> (byte * 8)) & 0xff));
    return bytes;
  }

  /// The Int32 and Single heaps hold the parts vrc-place-host-objects split
  /// out of the raw heap, described by the module attribute
  /// `vrc.typed_heaps`: `int32` and `single`, each with its `length` and
  /// `initial_value` (words, float bits in the Single heap), and `objects`
  /// for the report. They are the typed global banks: the placed parts come
  /// first and the typed globals of RaiseLLVMMemory follow, so the element
  /// indices the placement computed need no offset. The UInt16 heap,
  /// `uint16` (its `initial_value` the 16 bits of each element), is the
  /// SystemUInt16Array of the i16 parts. The binding sets every typed heap
  /// from an image of its own when the raw heap is initialized externally
  /// (typedHeapInitializers); otherwise an export creates each one and
  /// writes its initial values (emitTypedHeapCreation).
  LogicalResult planTypedHeaps() {
    // The first access of each heap.
    llvm::StringMap<Operation *> accesses;
    module.walk([&](Operation *operation) {
      if (isa<host::TypedHeapLoadOp, host::TypedHeapStoreOp,
              host::TypedHeapCopyOp, host::TypedHeapClearOp>(operation))
        accesses.try_emplace(
            operation->getAttrOfType<StringAttr>("heap").getValue(), operation);
    });
    auto heaps = module->getAttrOfType<DictionaryAttr>("vrc.typed_heaps");
    for (auto [heap, key] : {std::pair<StringRef, StringRef>{"Int32", "int32"},
                             {"Single", "single"}}) {
      auto entry = heaps ? heaps.getAs<DictionaryAttr>(key) : DictionaryAttr();
      if (!entry) {
        if (Operation *access = accesses.lookup(heap))
          return access->emitError()
                 << "a typed heap access requires the " << heap
                 << " heap of the vrc.typed_heaps module attribute";
        continue;
      }
      auto length = entry.getAs<IntegerAttr>("length");
      auto image = entry.getAs<DenseI32ArrayAttr>("initial_value");
      if (!length || length.getInt() <= 0 || length.getInt() > INT32_MAX ||
          !image || image.size() > length.getInt())
        return module.emitError()
               << "the " << heap
               << " heap of vrc.typed_heaps requires a positive i32 `length` "
                  "and an `initial_value` no longer than the heap";
      bool single = heap == "Single";
      std::string storageKey = single ? "f32" : "i32";
      std::string slot = "__vrc_global_bank_" + storageKey;
      addSlot(slot, single ? "SystemSingleArray" : "SystemInt32Array", "null",
              externalRawHeapInitialization);
      GlobalBankPlan bank{std::move(slot), single ? Type(builder.getF32Type())
                                                  : Type(builder.getI32Type())};
      bank.length = static_cast<uint64_t>(length.getInt());
      bank.heap = heap.str();
      if (!image.empty())
        bank.image = image;
      globalBankIndices.try_emplace(storageKey, globalBanks.size());
      globalBanks.push_back(std::move(bank));
    }
    if (auto entry =
            heaps ? heaps.getAs<DictionaryAttr>("uint16") : DictionaryAttr()) {
      auto length = entry.getAs<IntegerAttr>("length");
      auto image = entry.getAs<DenseI16ArrayAttr>("initial_value");
      if (!length || length.getInt() <= 0 || length.getInt() > INT32_MAX ||
          !image || image.size() > length.getInt())
        return module.emitError(
            "the UInt16 heap of vrc.typed_heaps requires a positive i32 "
            "`length` and an `initial_value` no longer than the heap");
      uint16HeapLength = static_cast<uint64_t>(length.getInt());
      if (!image.empty())
        uint16HeapImage = image;
      addSlot(uint16HeapSlot, "SystemUInt16Array", "null",
              externalRawHeapInitialization);
      if (!externalRawHeapInitialization)
        addSlot(uint16HeapLengthSlot, "SystemInt32",
                std::to_string(uint16HeapLength), false);
    } else if (Operation *access = accesses.lookup("UInt16")) {
      return access->emitError()
             << "a typed heap access requires the UInt16 heap of the "
                "vrc.typed_heaps module attribute";
    }
    if (heaps)
      if (auto objects = heaps.getAs<ArrayAttr>("objects"))
        splitObjects = objects;
    return success();
  }

  /// The array of the typed heap `heap`.
  StringRef typedHeapSlot(StringRef heap) const {
    if (heap == "UInt16")
      return uint16HeapSlot;
    return heap == "Single" ? StringRef("__vrc_global_bank_f32")
                            : StringRef("__vrc_global_bank_i32");
  }

  /// The Byte heap is the SystemByteArray of the Host objects
  /// vrc-place-host-objects moved out of the raw heap, described by the
  /// module attribute `vrc.byte_heap`, of the length `bytes`; its initial
  /// image is the first bytes of the heap. The binding sets it from its own
  /// image, or an export creates it, like the other typed heaps
  /// (planTypedHeaps).
  LogicalResult planByteHeap() {
    Operation *access = nullptr;
    module.walk([&](Operation *operation) {
      if (isa<host::ByteHeapLoadOp, host::ByteHeapStoreOp, host::ByteHeapCopyOp,
              host::ByteHeapFillOp>(operation)) {
        access = operation;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    auto heap = module->getAttrOfType<DictionaryAttr>("vrc.byte_heap");
    if (!heap) {
      if (access)
        return access->emitError(
            "a Byte heap access requires the vrc.byte_heap module attribute");
      return success();
    }
    auto bytes = heap.getAs<IntegerAttr>("bytes");
    auto image = heap.getAs<DenseI8ArrayAttr>("initial_value");
    auto objects = heap.getAs<ArrayAttr>("objects");
    if (!bytes || bytes.getInt() <= 0 || bytes.getInt() > INT32_MAX || !image ||
        image.size() > bytes.getInt() || !objects)
      return module.emitError(
          "vrc.byte_heap requires a positive i32 `bytes`, an `initial_value` "
          "no longer than the heap and `objects`");
    byteHeapBytes = static_cast<uint64_t>(bytes.getInt());
    if (!image.empty())
      byteHeapImage = image;
    byteHeapObjects = objects;
    addSlot(byteHeapSlot, "SystemByteArray", "null",
            externalRawHeapInitialization);
    if (!externalRawHeapInitialization)
      addSlot(byteHeapLengthSlot, "SystemInt32", std::to_string(byteHeapBytes),
              false);
    return success();
  }

  /// The va stack is the SystemInt32Array that holds the variadic arguments
  /// (`vrc-lower-host-variadics`). It has no initial content, so every
  /// program creates it itself, with the length of `vrc.va_stack_words`. A
  /// program without va stack operations has no va stack.
  LogicalResult planVaStack() {
    Operation *access = nullptr;
    module.walk([&](Operation *operation) {
      if (isa<host::VaStackGetOp, host::VaStackSetOp>(operation)) {
        access = operation;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (!access)
      return success();
    auto words = module->getAttrOfType<IntegerAttr>("vrc.va_stack_words");
    if (!words || words.getInt() <= 0 || words.getInt() > INT32_MAX)
      return access->emitError("a va stack access requires a positive "
                               "vrc.va_stack_words module attribute");
    vaStackWords = static_cast<uint64_t>(words.getInt());
    addSlot(vaStackSlot, "SystemInt32Array", "null", false);
    addSlot(vaStackLengthSlot, "SystemInt32", std::to_string(vaStackWords),
            false);
    return success();
  }

  unsigned dataSlotCapacity() const {
    if (auto capacity =
            module->getAttrOfType<IntegerAttr>("vrc.data_slot_capacity"))
      return static_cast<unsigned>(capacity.getInt());
    return kUdonHeapMaximumCapacity;
  }

  struct StorageSlotClassification {
    llvm::StringSet<> fixed;
    llvm::StringSet<> scalarRegisters;
    llvm::StringSet<> asyncPersistent;
    llvm::StringSet<> arrays;
    llvm::StringSet<> constants;
    llvm::StringSet<> other;
    llvm::StringMap<unsigned> constantTypes;
    llvm::StringMap<unsigned> otherTypes;
  };

  StorageSlotClassification classifyStorageSlots() const {
    StorageSlotClassification result;
    llvm::StringSet<> fixedCandidates;
    llvm::StringSet<> registerCandidates;
    llvm::StringSet<> persistentCandidates;
    llvm::StringSet<> arrayCandidates;
    llvm::StringSet<> constantCandidates;
    for (const Slot &slot : slots)
      if (slot.isPublic)
        fixedCandidates.insert(slot.name);
    for (const auto &method : methodABIs) {
      for (const std::string &parameter : method.second.parameterSlots)
        fixedCandidates.insert(parameter);
      if (method.second.resultSlot)
        fixedCandidates.insert(*method.second.resultSlot);
      auto function = cast<func::FuncOp>(method.first);
      if (auto exportId = function->getAttrOfType<IntegerAttr>("vrc.export_id"))
        fixedCandidates.insert(udonclStatusSlot(exportId.getInt()));
    }
    if (!unityBufferPool.empty())
      fixedCandidates.insert("__udoncl_buffer_pool");
    for (const auto &slot : scalarRegisterSlots)
      registerCandidates.insert(slot.first());
    for (const auto &slot : asyncPersistentSlots)
      persistentCandidates.insert(slot.first());
    for (const GlobalBankPlan &bank : globalBanks)
      arrayCandidates.insert(bank.slot);
    if (rawHeapBytes)
      arrayCandidates.insert(rawHeapSlot);
    if (vaStackWords)
      arrayCandidates.insert(vaStackSlot);
    if (byteHeapBytes)
      arrayCandidates.insert(byteHeapSlot);
    if (uint16HeapLength)
      arrayCandidates.insert(uint16HeapSlot);
    for (const auto &slot : immutableSlots)
      constantCandidates.insert(slot.second);
    for (const auto &slot : sharedConstantSlots)
      constantCandidates.insert(slot.second);

    for (const Slot &slot : slots) {
      if (fixedCandidates.contains(slot.name))
        result.fixed.insert(slot.name);
      else if (registerCandidates.contains(slot.name))
        result.scalarRegisters.insert(slot.name);
      else if (persistentCandidates.contains(slot.name))
        result.asyncPersistent.insert(slot.name);
      else if (arrayCandidates.contains(slot.name))
        result.arrays.insert(slot.name);
      else if (constantCandidates.contains(slot.name)) {
        result.constants.insert(slot.name);
        ++result.constantTypes[slot.type];
      } else {
        result.other.insert(slot.name);
        ++result.otherTypes[slot.type];
      }
    }
    return result;
  }

  LogicalResult
  verifyDataSlotCapacity(const StorageSlotClassification &storage) {
    unsigned capacity = dataSlotCapacity();
    if (!capacity || capacity > kUdonHeapMaximumCapacity)
      return module.emitError()
             << "vrc.data_slot_capacity must be in the range 1.."
             << kUdonHeapMaximumCapacity;
    if (slots.size() <= capacity)
      return success();

    std::string detail;
    llvm::raw_string_ostream detailStream(detail);
    auto printTypes = [&](StringRef label,
                          const llvm::StringMap<unsigned> &types) {
      SmallVector<std::pair<std::string, unsigned>> ordered;
      for (const auto &entry : types)
        ordered.emplace_back(entry.first().str(), entry.second);
      llvm::sort(ordered);
      detailStream << "; " << label << "={";
      for (auto [index, entry] : llvm::enumerate(ordered)) {
        if (index)
          detailStream << ",";
        detailStream << entry.first << ":" << entry.second;
      }
      detailStream << "}";
    };
    printTypes("constant_types", storage.constantTypes);
    printTypes("other_types", storage.otherTypes);
    detailStream.flush();
    return module.emitError()
           << "final Udon data table requires " << slots.size() << " slots, "
           << "exceeding capacity " << capacity
           << "; fixed=" << storage.fixed.size()
           << ", scalar_registers=" << storage.scalarRegisters.size()
           << ", async_persistent=" << storage.asyncPersistent.size()
           << ", typed_arrays=" << storage.arrays.size()
           << ", constants=" << storage.constants.size()
           << ", other=" << storage.other.size() << detail
           << ". Reduce public exports/resources, scalar register pressure, "
              "cached constants, or raw-address scratch state";
  }

  void planMaterializedConstants(ArrayRef<func::FuncOp> functions) {
    auto stage = module->getAttrOfType<StringAttr>("vrc.async_stage");
    if ((!stage || stage.getValue() != "udon-static-v1") &&
        !externalRawHeapInitialization)
      return;
    llvm::DenseMap<uint32_t, ConstantPoolLocation> locations;
    llvm::DenseMap<uint32_t, unsigned> occurrences;
    SmallVector<std::pair<Operation *, uint32_t>> candidates;
    for (func::FuncOp function : functions)
      function.walk([&](arith::ConstantOp constant) {
        // Backend literals have a dedicated exposure, discovery, allocation,
        // and materialization contract.  Generic pooling must preserve their
        // direct SSA edge to the backend consumer instead of turning it into a
        // spill reload.
        if (constant->hasAttr("vrc.host_literal_role"))
          return;
        Type type = constant.getType();
        if (auto floating = dyn_cast<FloatAttr>(constant.getValue())) {
          llvm::SmallString<32> text;
          floating.getValue().toString(text);
          size_t exponent = text.find_first_of("eE");
          if (exponent != llvm::StringRef::npos && exponent + 1 < text.size() &&
              text[exponent + 1] == '+')
            materializedConstants.insert(constant.getOperation());
          return;
        }
        auto integer = dyn_cast<IntegerType>(type);
        if (materializationLimit && integer && integer.getWidth() == 64) {
          materializedConstants.insert(constant.getOperation());
          return;
        }
        if (integer && integer.getWidth() == 32 &&
            cast<IntegerAttr>(constant.getValue())
                .getValue()
                .isMinSignedValue()) {
          materializedConstants.insert(constant.getOperation());
          return;
        }
        if (!materializationLimit ||
            ((!integer || integer.getWidth() != 32) && !type.isIndex()))
          return;
        uint32_t value = static_cast<uint32_t>(
            cast<IntegerAttr>(constant.getValue()).getValue().getZExtValue());
        ++occurrences[value];
        candidates.emplace_back(constant.getOperation(), value);
      });
    SmallVector<uint32_t> orderedValues;
    orderedValues.reserve(occurrences.size());
    for (const auto &entry : occurrences)
      orderedValues.push_back(entry.first);
    llvm::sort(orderedValues, [&](uint32_t left, uint32_t right) {
      if (occurrences.lookup(left) != occurrences.lookup(right))
        return occurrences.lookup(left) > occurrences.lookup(right);
      return left < right;
    });
    for (uint32_t value : orderedValues) {
      ConstantPoolLocation location;
      location.index = constantPoolValues.size();
      constantPoolValues.push_back(value);
      locations.try_emplace(value, location);
    }
    for (auto [operation, value] : candidates)
      pooledConstants.try_emplace(operation, locations.lookup(value));
    if (!constantPoolValues.empty()) {
      bool hadRawHeap = rawHeapBytes != 0;
      uint64_t base = llvm::alignTo(std::max<uint64_t>(rawHeapBytes, 4), 4);
      constantPoolWordBase = base / 4;
      uint64_t poolBytes = constantPoolValues.size() * uint64_t{4};
      if (poolBytes > INT32_MAX || base > INT32_MAX - poolBytes) {
        module.emitError("constant pool exceeds signed i32 raw heap capacity");
        return;
      }
      rawHeapBytes = base + poolBytes;
      rawObjects.push_back({"__vrc_constant_pool", "constant_pool",
                            "aot_initialized_i32_constants", base, poolBytes,
                            4});
      if (!hadRawHeap) {
        addSlot(rawHeapSlot, "SystemInt32Array", "null",
                externalRawHeapInitialization);
        addSlot(rawHeapLengthSlot, "SystemInt32",
                std::to_string(rawHeapWordCount()), false);
      } else {
        for (Slot &slot : slots)
          if (slot.name == rawHeapLengthSlot) {
            slot.initial = std::to_string(rawHeapWordCount());
            break;
          }
      }
    }
  }

  LogicalResult
  consumeDirectColorAllocations(const HostStorageInterference &analysis) {
    bool hasMaterialization = false;
    std::set<std::string> materializationSeedKeys;
    module.walk([&](udonhl::LiteralMaterializeOp materialize) {
      hasMaterialization = true;
      for (Attribute attribute : materialize.getSeedBindings()) {
        auto binding = dyn_cast<DictionaryAttr>(attribute);
        auto key =
            binding ? binding.getAs<StringAttr>("literal_key") : StringAttr();
        if (key)
          materializationSeedKeys.insert(key.getValue().str());
      }
    });
    auto version = module->getAttrOfType<IntegerAttr>(
        "vrc.host_writable_allocation_version");
    auto allocations =
        module->getAttrOfType<ArrayAttr>("vrc.host_direct_color_allocations");
    auto residentVersion = module->getAttrOfType<IntegerAttr>(
        "vrc.host_literal_allocation_version");
    auto residentAllocations =
        module->getAttrOfType<ArrayAttr>("vrc.host_literal_allocations");
    bool hasWritablePlan = version || allocations;
    if (!hasWritablePlan) {
      if (hasMaterialization)
        return module.emitError(
            "literal materialization lacks direct color allocations");
      return success();
    }
    if (!version || version.getInt() != 2 || !allocations)
      return module.emitError("invalid direct color allocation schema");
    hasWritableAllocationPlan = true;
    if (hasMaterialization &&
        (!residentVersion || residentVersion.getInt() != 1 ||
         !residentAllocations))
      return module.emitError(
          "literal materialization lacks direct color allocations");

    std::set<std::pair<std::string, int64_t>> residentColors;
    if (hasMaterialization)
      for (Attribute attribute : residentAllocations) {
        auto allocation = dyn_cast<DictionaryAttr>(attribute);
        auto key =
            allocation ? allocation.getAs<StringAttr>("key_id") : StringAttr();
        auto physicalType = allocation
                                ? allocation.getAs<StringAttr>("physical_type")
                                : StringAttr();
        auto placement = allocation ? allocation.getAs<StringAttr>("placement")
                                    : StringAttr();
        auto color =
            allocation ? allocation.getAs<IntegerAttr>("color") : IntegerAttr();
        auto value =
            allocation ? allocation.getAs<StringAttr>("value") : StringAttr();
        if (!allocation || !key || key.getValue().empty() || !physicalType ||
            physicalType.getValue().empty() || !placement ||
            placement.getValue() != "resident_shared" || !color ||
            color.getInt() < 0 ||
            !residentColors
                 .insert({physicalType.getValue().str(), color.getInt()})
                 .second ||
            allocatorResidentSlots.count(key.getValue().str()))
          return module.emitError("invalid resident literal allocation");
        allocatorResidentSlots.emplace(key.getValue().str(),
                                       "__vrc_resident_" +
                                           physicalType.getValue().str() + "_" +
                                           std::to_string(color.getInt()));
        if (materializationSeedKeys.count(key.getValue().str()) && value) {
          uint64_t bits = 0;
          StringRef encoded = value ? value.getValue() : StringRef();
          if (physicalType.getValue() != "SystemInt32" ||
              !encoded.consume_front("0x") || encoded.getAsInteger(16, bits) ||
              bits > std::numeric_limits<uint32_t>::max())
            return module.emitError(
                "invalid allocated i32 rematerialization seed");
          std::string slot = allocatorResidentSlots.at(key.getValue().str());
          int32_t initial = static_cast<int32_t>(static_cast<uint32_t>(bits));
          addSlot(slot, "SystemInt32", std::to_string(initial), false);
          residentLiteralSlots.try_emplace(key.getValue().str(), slot);
        }
      }

    std::map<std::string, Value> valueById;
    for (const auto &[value, id] : analysis.valueIds)
      if (analysis.ordinals.contains(value))
        valueById.emplace(id, value);

    std::set<std::string> seen;
    for (Attribute attribute : allocations) {
      auto allocation = dyn_cast<DictionaryAttr>(attribute);
      auto valueId =
          allocation ? allocation.getAs<StringAttr>("value_id") : StringAttr();
      auto physicalType = allocation
                              ? allocation.getAs<StringAttr>("physical_type")
                              : StringAttr();
      auto domain = allocation ? allocation.getAs<StringAttr>("storage_domain")
                               : StringAttr();
      auto kind = allocation ? allocation.getAs<StringAttr>("allocation")
                             : StringAttr();
      auto color =
          allocation ? allocation.getAs<IntegerAttr>("color") : IntegerAttr();
      auto value =
          valueId ? valueById.find(valueId.getValue().str()) : valueById.end();
      if (!allocation || !valueId || value == valueById.end() ||
          !physicalType ||
          physicalType.getValue() !=
              analysis.storageKeys.lookup(value->second) ||
          !domain || domain.getValue() != "writable" || !kind ||
          kind.getValue() != "direct_color_candidate" || !color ||
          color.getInt() < 0 || !seen.insert(valueId.getValue().str()).second)
        return module.emitError("invalid direct color allocation");
      allocatorDirectColors.try_emplace(value->second,
                                        static_cast<unsigned>(color.getInt()));
    }
    for (const auto &[value, ordinal] : analysis.ordinals) {
      if (value.getDefiningOp<udonhl::LiteralMaterializeOp>())
        continue;
      Operation *definition = value.getDefiningOp();
      if (definition && (materializedConstants.contains(definition) ||
                         pooledConstants.contains(definition)))
        continue;
      if (hostLiteralPhysicalType(value.getType()) == "unsupported")
        continue;
      if (!allocatorDirectColors.contains(value))
        return module.emitError("direct color allocation is incomplete");
    }
    return success();
  }

  LogicalResult
  planInterproceduralValueSlots(HostStorageInterference &analysis) {
    requestedScalarRegisterBudget = 0;
    minimumScalarRegisterCount = 0;
    auto &functionValues = analysis.functionValues;
    auto &storageKeys = analysis.storageKeys;
    auto &ordinals = analysis.ordinals;
    auto &interference = analysis.interference;
    llvm::StringMap<SmallVector<Value>> valuesByStorage;
    for (const auto &entry : storageKeys)
      valuesByStorage[entry.second].push_back(entry.first);
    for (auto &entry : valuesByStorage) {
      SmallVector<Value> order(entry.getValue().begin(),
                               entry.getValue().end());
      llvm::sort(order, [&](Value left, Value right) {
        size_t leftDegree = interference[left].size();
        size_t rightDegree = interference[right].size();
        if (leftDegree != rightDegree)
          return leftDegree > rightDegree;
        return ordinals.lookup(left) < ordinals.lookup(right);
      });
      llvm::DenseMap<Value, unsigned> colors;
      for (Value value : order) {
        auto allocated = allocatorDirectColors.find(value);
        if (allocated != allocatorDirectColors.end()) {
          colors.try_emplace(value, allocated->second);
          continue;
        }
        if (auto materialize =
                value.getDefiningOp<udonhl::LiteralMaterializeOp>())
          colors.try_emplace(value,
                             static_cast<unsigned>(materialize.getColor()));
      }
      for (const auto &[value, color] : colors)
        for (Value neighbor : interference[value]) {
          auto neighborColor = colors.find(neighbor);
          if (neighborColor != colors.end() && neighborColor->second == color)
            return emitError(value.getLoc())
                   << "allocated writable colors interfere";
        }
      for (Value value : order) {
        auto fixed = colors.find(value);
        if (fixed != colors.end()) {
          minimumScalarRegisterCount =
              std::max(minimumScalarRegisterCount, fixed->second + 1);
          interproceduralValueSlots.try_emplace(
              value, "__vrc_shared_r_" + entry.getKey().str() + "_" +
                         std::to_string(fixed->second));
          continue;
        }
        Operation *definition = value.getDefiningOp();
        bool lateConstant =
            definition && (materializedConstants.contains(definition) ||
                           pooledConstants.contains(definition));
        if (hasWritableAllocationPlan && !lateConstant)
          return emitError(value.getLoc())
                 << "ordinary SSA value is missing its selected Host storage "
                    "allocation";
        llvm::SmallSet<unsigned, 16> used;
        for (Value neighbor : interference[value]) {
          auto color = colors.find(neighbor);
          if (color != colors.end())
            used.insert(color->second);
        }
        unsigned color = 0;
        while (used.contains(color))
          ++color;
        colors.try_emplace(value, color);
        minimumScalarRegisterCount =
            std::max(minimumScalarRegisterCount, color + 1);
        interproceduralValueSlots.try_emplace(
            value, "__vrc_shared_r_" + entry.getKey().str() + "_" +
                       std::to_string(color));
      }
    }
    requestedScalarRegisterBudget = minimumScalarRegisterCount;
    return success();
  }

  /// The flag recording that the properties bound once through `material`
  /// are set.
  static std::string boundMaterialSlot(StringRef material) {
    return materialStateSlot(material, "bound");
  }

  /// A heap slot holding state `what` of the dispatch material `material`.
  static std::string materialStateSlot(StringRef material, StringRef what) {
    StringRef name = material;
    name.consume_front("__udoncl_");
    return ("__udoncl_" + what + "_" + name).str();
  }

  /// Plans, for every kernel material, how its dispatches bind each property.
  /// A material keeps its properties between Blits and only the dispatches
  /// through it write them. An argument every dispatch binds to the same
  /// fixed value is set by the first dispatch that runs (`Once`); an i32
  /// scalar or a token-selected buffer is remembered per material and set
  /// only when it changes (`Cached`); anything else is set by every dispatch.
  void planDispatchMaterials() {
    using Source = MaterialBinding::Source;
    struct Shared {
      SmallVector<SmallVector<MaterialBinding>> users;
      SmallVector<StringRef> kinds;
      int64_t outputArgument = -1;
      bool consistent = true;
    };
    llvm::StringMap<Shared> shared;
    llvm::StringSet<> excluded;
    module.walk([&](Operation *operation) {
      if (auto transfer = operation->getAttrOfType<StringAttr>(
              "vrc.unity_copy_material_slot"))
        excluded.insert(transfer.getValue());
      auto dispatch = dyn_cast<::vrc::vrc::DispatchOp>(operation);
      auto material = operation->getAttrOfType<StringAttr>(
          "vrc.unity_dispatch_material_slot");
      if (!dispatch || !material || material.getValue().empty())
        return;
      SmallVector<StringRef> kinds;
      for (Attribute kind : dispatch.getArgumentKinds())
        kinds.push_back(isa<StringAttr>(kind)
                            ? cast<StringAttr>(kind).getValue()
                            : StringRef());
      int64_t outputArgument = dispatchOutputArgument(dispatch);
      auto [entry, inserted] = shared.try_emplace(material.getValue());
      if (inserted) {
        entry->second.kinds = kinds;
        entry->second.outputArgument = outputArgument;
      } else if (entry->second.kinds != kinds ||
                 entry->second.outputArgument != outputArgument) {
        entry->second.consistent = false;
      }
      entry->second.users.push_back(dispatchMaterialBindings(dispatch));
    });
    for (auto &entry : shared) {
      Shared &material = entry.getValue();
      if (excluded.contains(entry.getKey()) || !material.consistent ||
          material.outputArgument < 0)
        continue;
      DispatchMaterialPlan plan;
      plan.outputArgument = material.outputArgument;
      for (auto [argumentIndex, kind] : llvm::enumerate(material.kinds)) {
        auto sources = llvm::map_range(
            material.users, [&](const SmallVector<MaterialBinding> &user) {
              return user[argumentIndex];
            });
        const MaterialBinding &first = material.users.front()[argumentIndex];
        bool agree = llvm::all_of(sources, [&](const MaterialBinding &binding) {
          return binding == first;
        });
        bool allTokens =
            llvm::all_of(sources, [&](const MaterialBinding &binding) {
              return binding.source == Source::Token;
            });
        bool allScalars =
            llvm::all_of(sources, [&](const MaterialBinding &binding) {
              return binding.source == Source::Constant ||
                     binding.source == Source::Runtime;
            });
        MaterialBindMode mode = MaterialBindMode::Always;
        if (static_cast<int64_t>(argumentIndex) == material.outputArgument) {
          // The render target: one fixed pool entry, or a token.
          if (agree && first.source == Source::HeapSlot)
            plan.target = MaterialBindMode::Once;
          else if (allTokens)
            plan.target = MaterialBindMode::Cached;
        } else if (agree && first.isFixed()) {
          mode = MaterialBindMode::Once;
        } else if (kind == "buffer"
                       ? allTokens
                       : !kind.empty() && kind != "f32" && allScalars) {
          // f32 scalars are not cached: Int32 equality is exact, but a float
          // comparison would equate -0.0 with 0.0.
          mode = MaterialBindMode::Cached;
        }
        plan.arguments.push_back(mode);
      }
      if (plan.isStateful())
        materialPlans.try_emplace(entry.getKey(), std::move(plan));
    }
  }

  LogicalResult planUnityBufferPool() {
    auto pool = module->getAttrOfType<ArrayAttr>("vrc.unity_buffer_pool");
    if (!pool)
      return success();
    if (pool.size() > static_cast<size_t>(INT32_MAX))
      return module.emitError("Unity buffer pool exceeds i32 token capacity");
    llvm::SmallSet<int64_t, 8> ids;
    llvm::SmallSet<std::string, 8> slots;
    for (Attribute attribute : pool) {
      auto entry = dyn_cast<DictionaryAttr>(attribute);
      auto id = entry ? entry.getAs<IntegerAttr>("id") : IntegerAttr();
      auto logicalBytes =
          entry ? entry.getAs<IntegerAttr>("logical_bytes") : IntegerAttr();
      auto heapSlot =
          entry ? entry.getAs<StringAttr>("heap_slot") : StringAttr();
      if (!id || id.getInt() <= 0 || id.getInt() > INT32_MAX || !logicalBytes ||
          logicalBytes.getInt() < 0 || !heapSlot ||
          heapSlot.getValue().empty() || !ids.insert(id.getInt()).second ||
          !slots.insert(heapSlot.getValue().str()).second)
        return module.emitError("invalid Unity buffer pool metadata");
      unityBufferPool.push_back(
          {id.getInt(), logicalBytes.getInt(), heapSlot.getValue().str(),
           static_cast<unsigned>(unityBufferPool.size())});
    }
    addSlot("__udoncl_buffer_pool", "UnityEngineRenderTextureArray", "null",
            true);
    struct Candidate {
      int64_t id;
      bool commonlyShared;
      unsigned nonzeroBytes;
      unsigned shiftedBytes;
    };
    SmallVector<Candidate> candidates;
    candidates.reserve(unityBufferPool.size());
    for (const UnityBufferPoolEntry &entry : unityBufferPool) {
      unsigned nonzeroBytes = 0;
      unsigned shiftedBytes = 0;
      for (unsigned byte = 0; byte < 4; ++byte)
        if ((static_cast<uint32_t>(entry.id) >> (byte * 8)) & 255) {
          ++nonzeroBytes;
          shiftedBytes += byte != 0;
        }
      candidates.push_back(
          {entry.id, entry.id <= 15, nonzeroBytes, shiftedBytes});
    }
    llvm::sort(candidates, [](const Candidate &left, const Candidate &right) {
      if (left.commonlyShared != right.commonlyShared)
        return !left.commonlyShared;
      if (left.nonzeroBytes != right.nonzeroBytes)
        return left.nonzeroBytes < right.nonzeroBytes;
      if (left.shiftedBytes != right.shiftedBytes)
        return left.shiftedBytes < right.shiftedBytes;
      return left.id > right.id;
    });
    for (const Candidate &candidate :
         llvm::ArrayRef(candidates)
             .take_front(std::min<size_t>(unityBufferIdRematerializationCount,
                                          candidates.size())))
      rematerializedUnityBufferIds.insert(candidate.id);
    return success();
  }

  static std::string typedHeapReason(Operation *object) {
    auto reason = object->getAttrOfType<StringAttr>("vrc.raw_heap_reason");
    return reason ? reason.str() : std::string();
  }

  std::string rawFallbackReason(Value root, bool aggregateLayout) const {
    bool volatileAccess = false;
    bool pointerIntegerRoundTrip = false;
    bool byteOrBulkMemory = false;
    bool dynamicIndex = false;
    bool pointerEscape = false;
    SmallVector<Value> worklist{root};
    llvm::DenseSet<Value> visited;
    while (!worklist.empty()) {
      Value pointer = worklist.pop_back_val();
      if (!visited.insert(pointer).second)
        continue;
      for (OpOperand &use : pointer.getUses()) {
        Operation *owner = use.getOwner();
        if (auto load = dyn_cast<host::LoadOp>(owner)) {
          volatileAccess |= bool(load.getVolatile_());
          continue;
        }
        if (auto store = dyn_cast<host::StoreOp>(owner)) {
          volatileAccess |= bool(store.getVolatile_());
          continue;
        }
        if (isa<host::PtrToIntOp, host::IntToPtrOp>(owner)) {
          pointerIntegerRoundTrip = true;
          continue;
        }
        if (isa<host::MemcpyOp, host::MemmoveOp, host::MemsetOp,
                host::ByteHeapCopyOp>(owner)) {
          byteOrBulkMemory = true;
          continue;
        }
        if (auto add = dyn_cast<host::PtrAddOp>(owner)) {
          if (!add.getByteOffset().getDefiningOp<arith::ConstantOp>())
            dynamicIndex = true;
          worklist.push_back(add.getResult());
          continue;
        }
        if (isa<host::LifetimeStartOp, host::LifetimeEndOp>(owner))
          continue;
        pointerEscape = true;
      }
    }
    if (volatileAccess)
      return "volatile_access";
    if (pointerIntegerRoundTrip)
      return "pointer_integer_round_trip";
    if (byteOrBulkMemory)
      return "byte_or_bulk_memory";
    if (dynamicIndex)
      return "dynamic_index";
    if (pointerEscape)
      return "pointer_escape_or_alias";
    if (aggregateLayout)
      return "aggregate_byte_layout";
    return "address_observable_after_promotion";
  }

  DictionaryAttr storageReport(const StorageSlotClassification &storage) {
    auto entry = [&](ArrayRef<NamedAttribute> fields) {
      return DictionaryAttr::get(module.getContext(), fields);
    };
    auto stringField = [&](StringRef name, StringRef value) {
      return builder.getNamedAttr(name, builder.getStringAttr(value));
    };
    auto integerField = [&](StringRef name, uint64_t value) {
      return builder.getNamedAttr(
          name, builder.getI64IntegerAttr(static_cast<int64_t>(value)));
    };

    SmallVector<Attribute> fixed;
    for (const Slot &slot : slots) {
      if (!storage.fixed.contains(slot.name))
        continue;
      SmallVector<NamedAttribute> fields{stringField("name", slot.name),
                                         stringField("type", slot.type)};
      if (slot.isPublic)
        fields.push_back(builder.getNamedAttr("public", builder.getUnitAttr()));
      fixed.push_back(entry(fields));
    }

    SmallVector<std::pair<std::string, std::string>> scalarSlots;
    scalarSlots.reserve(scalarRegisterSlots.size());
    for (const auto &slot : scalarRegisterSlots)
      scalarSlots.emplace_back(slot.first().str(), slot.second);
    llvm::sort(scalarSlots);
    SmallVector<Attribute> scalars;
    llvm::StringMap<uint64_t> scalarCountsByType;
    for (const auto &[name, type] : scalarSlots)
      scalars.push_back(
          entry({stringField("name", name), stringField("type", type)})),
          ++scalarCountsByType[type];
    SmallVector<std::pair<std::string, uint64_t>> orderedScalarCounts;
    for (const auto &count : scalarCountsByType)
      orderedScalarCounts.emplace_back(count.first().str(), count.second);
    llvm::sort(orderedScalarCounts);
    SmallVector<Attribute> registerBanks;
    for (const auto &[type, count] : orderedScalarCounts)
      registerBanks.push_back(
          entry({stringField("type", type), integerField("count", count)}));

    SmallVector<std::pair<std::string, std::string>> persistentSlots;
    persistentSlots.reserve(asyncPersistentSlots.size());
    for (const auto &slot : asyncPersistentSlots)
      persistentSlots.emplace_back(slot.first().str(), slot.second);
    llvm::sort(persistentSlots);
    SmallVector<Attribute> persistent;
    for (const auto &[name, type] : persistentSlots)
      persistent.push_back(
          entry({stringField("name", name), stringField("type", type)}));

    SmallVector<Attribute> globalBankAttributes;
    for (const GlobalBankPlan &bank : globalBanks)
      globalBankAttributes.push_back(
          entry({stringField("name", bank.slot),
                 stringField("element_type", bank.elementType.isF32()
                                                 ? "SystemSingle"
                                                 : "SystemInt32"),
                 integerField("length", bank.length)}));

    SmallVector<RawObjectPlan> raw(rawObjects.begin(), rawObjects.end());
    llvm::sort(raw, [](const RawObjectPlan &left, const RawObjectPlan &right) {
      return std::tie(left.base, left.name) < std::tie(right.base, right.name);
    });
    SmallVector<Attribute> rawAttributes;
    for (const RawObjectPlan &object : raw) {
      SmallVector<NamedAttribute> fields{
          stringField("name", object.name),
          stringField("kind", object.kind),
          stringField("reason", object.reason),
          integerField("base", object.base),
          integerField("bytes", object.bytes),
          integerField("alignment", object.alignment)};
      if (!object.typedHeapReason.empty())
        fields.push_back(
            stringField("typed_heap_reason", object.typedHeapReason));
      rawAttributes.push_back(entry(fields));
    }

    // The typed heaps and the objects vrc-place-host-objects placed in them,
    // each as its parts: one range of elements per heap.
    SmallVector<Attribute> typedHeaps;
    SmallVector<Attribute> typedHeapObjects;
    // With an external initializer, each heap names the file of its image.
    auto typedHeap = [&](SmallVector<NamedAttribute> fields, StringRef heap) {
      if (externalRawHeapInitialization)
        fields.push_back(
            stringField("initializer", typedHeapInitializerPath(heap)));
      return entry(fields);
    };
    if (byteHeapBytes) {
      typedHeaps.push_back(typedHeap(
          {stringField("heap", "Byte"), stringField("slot", byteHeapSlot),
           stringField("element_type", "SystemByte"),
           integerField("length", byteHeapBytes),
           integerField("initialized_length",
                        byteHeapImage ? byteHeapImage.size() : 0)},
          "Byte"));
      for (Attribute attribute : byteHeapObjects) {
        auto object = dyn_cast<DictionaryAttr>(attribute);
        auto name = object ? object.getAs<StringAttr>("name") : StringAttr();
        auto kind = object ? object.getAs<StringAttr>("kind") : StringAttr();
        auto base = object ? object.getAs<IntegerAttr>("base") : IntegerAttr();
        auto bytes =
            object ? object.getAs<IntegerAttr>("bytes") : IntegerAttr();
        if (!name || !kind || !base || !bytes)
          continue;
        typedHeapObjects.push_back(entry(
            {stringField("name", name.getValue()),
             stringField("kind", kind.getValue()),
             integerField("bytes", bytes.getInt()),
             builder.getNamedAttr(
                 "parts", builder.getArrayAttr({entry(
                              {stringField("heap", "Byte"),
                               integerField("base", base.getInt()),
                               integerField("length", bytes.getInt())})}))}));
      }
    }
    for (const GlobalBankPlan &bank : globalBanks)
      typedHeaps.push_back(typedHeap(
          {stringField("heap", bank.heap), stringField("slot", bank.slot),
           stringField("element_type", bank.elementType.isF32()
                                           ? "SystemSingle"
                                           : "SystemInt32"),
           integerField("length", bank.length),
           integerField("initialized_length",
                        bank.image ? bank.image.size() : 0)},
          bank.heap));
    if (uint16HeapLength)
      typedHeaps.push_back(typedHeap(
          {stringField("heap", "UInt16"), stringField("slot", uint16HeapSlot),
           stringField("element_type", "SystemUInt16"),
           integerField("length", uint16HeapLength),
           integerField("initialized_length",
                        uint16HeapImage ? uint16HeapImage.size() : 0)},
          "UInt16"));
    // A split object lists its parts as the placement recorded them.
    if (splitObjects)
      llvm::append_range(typedHeapObjects, splitObjects);

    auto classifiedSlots = [&](const llvm::StringSet<> &names) {
      SmallVector<std::pair<std::string, std::string>> ordered;
      for (const Slot &slot : slots)
        if (names.contains(slot.name))
          ordered.emplace_back(slot.name, slot.type);
      llvm::sort(ordered);
      SmallVector<Attribute> attributes;
      attributes.reserve(ordered.size());
      for (const auto &[name, type] : ordered)
        attributes.push_back(
            entry({stringField("name", name), stringField("type", type)}));
      return builder.getArrayAttr(attributes);
    };
    auto typeCounts = [&](const llvm::StringMap<unsigned> &counts) {
      SmallVector<std::pair<std::string, unsigned>> ordered;
      for (const auto &count : counts)
        ordered.emplace_back(count.first().str(), count.second);
      llvm::sort(ordered);
      SmallVector<Attribute> attributes;
      attributes.reserve(ordered.size());
      for (const auto &[type, count] : ordered)
        attributes.push_back(
            entry({stringField("type", type), integerField("count", count)}));
      return builder.getArrayAttr(attributes);
    };
    DictionaryAttr categoryCounts =
        entry({integerField("fixed", storage.fixed.size()),
               integerField("scalar_register", storage.scalarRegisters.size()),
               integerField("async_persistent", storage.asyncPersistent.size()),
               integerField("array", storage.arrays.size()),
               integerField("constant", storage.constants.size()),
               integerField("other", storage.other.size())});
    SmallVector<int64_t> orderedRematerializedIds;
    for (int64_t id : rematerializedUnityBufferIds)
      orderedRematerializedIds.push_back(id);
    llvm::sort(orderedRematerializedIds);
    SmallVector<Attribute> rematerializedIds;
    for (int64_t id : orderedRematerializedIds)
      rematerializedIds.push_back(builder.getI64IntegerAttr(id));
    SmallVector<Attribute> literalRequests;
    for (const auto &[requestId, request] : residentLiteralRequests)
      literalRequests.push_back(
          entry({stringField("key_id", request.key.id),
                 stringField("physical_type", request.key.physicalType),
                 stringField("value", request.key.value),
                 stringField("origin", request.origin),
                 stringField("kind", request.kind),
                 stringField("placement", "resident_shared"),
                 stringField("slot", request.slot),
                 integerField("use_count", request.useCount)}));
    int64_t finalDataSlotReserve = 0;
    if (auto reserve =
            module->getAttrOfType<IntegerAttr>("vrc.final_data_slot_reserve"))
      finalDataSlotReserve = reserve.getInt();

    SmallVector<NamedAttribute> fields = {
        integerField("version", 3),
        integerField("data_slot_count", slots.size()),
        integerField("data_slot_capacity", dataSlotCapacity()),
        integerField("final_data_slot_reserve", finalDataSlotReserve),
        integerField("scalar_register_budget", requestedScalarRegisterBudget),
        integerField("minimum_simultaneous_registers",
                     minimumScalarRegisterCount),
        integerField("address_cache_budget", rawAddressCacheLimit),
        integerField("address_cache_candidate_count",
                     rawAddressCacheCandidateCount),
        integerField("cached_raw_addresses", cachedRawGlobalSlots.size()),
        integerField("cached_return_addresses",
                     cachedReturnAddressSlots.size()),
        integerField("literal_request_count", literalRequests.size()),
        builder.getNamedAttr("literal_requests",
                             builder.getArrayAttr(literalRequests)),
        integerField("unity_buffer_id_direct_count",
                     unityBufferPool.size() -
                         rematerializedUnityBufferIds.size()),
        integerField("unity_buffer_id_rematerialized_count",
                     rematerializedUnityBufferIds.size()),
        integerField("unity_buffer_id_rematerialization_address_delta",
                     unityBufferIdRematerializationAddressDelta),
        integerField("unity_buffer_id_rematerialization_attempts",
                     unityBufferIdRematerializationAttempts),
        integerField("unity_buffer_id_requested_rematerialization_count",
                     unityBufferIdRematerializationCount),
        builder.getNamedAttr("unity_buffer_id_rematerialized_ids",
                             builder.getArrayAttr(rematerializedIds)),
        builder.getNamedAttr("fixed_named_slots", builder.getArrayAttr(fixed)),
        builder.getNamedAttr("scalar_registers", builder.getArrayAttr(scalars)),
        builder.getNamedAttr("typed_register_banks",
                             builder.getArrayAttr(registerBanks)),
        builder.getNamedAttr("async_persistent_values",
                             builder.getArrayAttr(persistent)),
        builder.getNamedAttr("typed_global_arrays",
                             builder.getArrayAttr(globalBankAttributes)),
        builder.getNamedAttr("slot_category_counts", categoryCounts),
        builder.getNamedAttr("constant_slots",
                             classifiedSlots(storage.constants)),
        builder.getNamedAttr("other_slots", classifiedSlots(storage.other)),
        builder.getNamedAttr("constant_slot_types",
                             typeCounts(storage.constantTypes)),
        builder.getNamedAttr("other_slot_types",
                             typeCounts(storage.otherTypes)),
        builder.getNamedAttr("raw_objects",
                             builder.getArrayAttr(rawAttributes)),
        builder.getNamedAttr("typed_heaps", builder.getArrayAttr(typedHeaps)),
        builder.getNamedAttr("typed_heap_objects",
                             builder.getArrayAttr(typedHeapObjects)),
        integerField("raw_heap_bytes", rawHeapBytes),
        integerField("raw_heap_words", rawHeapWordCount())};
    // The malloc and calloc calls of the Host, the static objects of the
    // once-allocations among them (vrc-replace-once-host-allocations).
    if (auto allocations =
            module->getAttrOfType<ArrayAttr>("vrc.host_allocations"))
      fields.push_back(builder.getNamedAttr("host_allocations", allocations));
    // The clones of the functions called on several combinations of objects
    // (vrc-specialize-host-object-arguments).
    if (auto clones =
            module->getAttrOfType<DictionaryAttr>("vrc.host_function_clones"))
      fields.push_back(builder.getNamedAttr("host_function_clones", clones));
    return entry(fields);
  }

  /// A global marked `vrc.udon_variable` is one named heap slot that starts
  /// with the global's initializer.
  LogicalResult planUdonVariable(host::GlobalOp global) {
    Type type = global.getStorageType();
    auto pointer = dyn_cast<host::PtrType>(type);
    int64_t initial = 0;
    Attribute attribute = global.getInitialValueAttr();
    if (auto integer = dyn_cast_or_null<IntegerAttr>(attribute))
      initial = integer.getValue().getSExtValue();
    else if (attribute && !isa<UnitAttr>(attribute))
      return global.emitError("Udon variable requires an integer initializer");
    // A managed object reference (udon_string_t, udon_int32_array_t) is a
    // slot of its Udon type that starts as null.
    bool managed =
        pointer &&
        (pointer.getAddressSpace() == UDONCL_STRING_ADDRESS_SPACE ||
         pointer.getAddressSpace() == UDONCL_INT32_ARRAY_ADDRESS_SPACE);
    if ((!type.isInteger(32) && !(pointer && pointer.getAddressSpace() == 0) &&
         !managed) ||
        initial == INT32_MIN || !llvm::isInt<32>(initial) ||
        (pointer && initial != 0))
      return global.emitError(
          "Udon variable requires an assemblable i32 or null pointer");
    std::string name = "__vrc_variable_";
    for (char character : global.getSymName())
      name += llvm::isAlnum(character) ? character : '_';
    // Distinct symbols may sanitize to one identifier.
    std::string unique = name;
    for (unsigned suffix = 1; !variableSlotNames.insert(unique).second;
         ++suffix)
      unique = name + "_" + std::to_string(suffix);
    if (managed) {
      auto udonType = hostStorageUdonType(type);
      if (failed(udonType))
        return global.emitError("Udon variable has no Udon type");
      addSlot(unique, udonType->str(), "null", false);
    } else {
      addSlot(unique, "SystemInt32", std::to_string(initial), false);
    }
    variableSlots.try_emplace(global.getSymName(), std::move(unique));
    return success();
  }

  /// Chooses the values of `function` that live in a Udon variable instead of
  /// a register.
  ///
  /// A variable is an ordinary heap slot, so a value can use it as its own
  /// slot while both hold the same value:
  ///  - the result of a variable_load, until the variable is written again;
  ///  - the result of a single-extern integer operation that is stored to a
  ///    variable, from its definition on. The variable then receives the
  ///    value at the definition instead of at the store, so nothing may read
  ///    it in between.
  /// Both are decided within one block, and only where nothing but
  /// effect-free operations and other variable accesses run while the value
  /// is in use: a call, a suspension or an unknown operation may run code
  /// that reads or writes the variable.
  void planVariableAliases(func::FuncOp function,
                           llvm::DenseMap<Value, std::string> &aliases) {
    for (Block &block : function.getBody()) {
      llvm::DenseMap<Operation *, unsigned> positions;
      SmallVector<unsigned> barriersBefore;
      unsigned barriers = 0;
      for (Operation &operation : block) {
        positions.try_emplace(&operation, positions.size());
        barriersBefore.push_back(barriers);
        barriers +=
            !isa<host::VariableLoadOp, host::VariableStoreOp>(operation) &&
            !isMemoryEffectFree(&operation);
      }
      barriersBefore.push_back(barriers);
      // No barrier at a position in (first, last].
      auto undisturbed = [&](unsigned first, unsigned last) {
        return barriersBefore[first + 1] == barriersBefore[last + 1];
      };
      // The position of the last use of `value`, all of which must be in
      // this block after `definition`.
      auto lastUse = [&](Value value,
                         unsigned definition) -> std::optional<unsigned> {
        unsigned last = definition;
        for (Operation *user : value.getUsers()) {
          auto position = positions.find(user);
          if (position == positions.end() || position->second <= definition)
            return std::nullopt;
          last = std::max(last, position->second);
        }
        return last;
      };
      struct Access {
        unsigned position;
        Operation *operation;
      };
      // In block order, by variable in order of first access.
      llvm::MapVector<StringRef, SmallVector<Access>> loads, stores;
      for (Operation &operation : block) {
        if (auto load = dyn_cast<host::VariableLoadOp>(operation))
          loads[load.getVariable()].push_back(
              {positions.lookup(&operation), &operation});
        else if (auto store = dyn_cast<host::VariableStoreOp>(operation))
          stores[store.getVariable()].push_back(
              {positions.lookup(&operation), &operation});
      }
      // Positions at which each variable's slot is written: the definition
      // of a value that lives in the variable, or else the store.
      llvm::StringMap<SmallVector<unsigned>> writes;
      for (auto &[variable, variableStores] : stores) {
        std::string slot = variableSlots.lookup(variable);
        ArrayRef<Access> variableLoads;
        if (auto found = loads.find(variable); found != loads.end())
          variableLoads = found->second;
        // The end of the previous value that lives in this variable.
        std::optional<unsigned> busyUntil;
        for (const Access &access : variableStores) {
          Value value =
              cast<host::VariableStoreOp>(access.operation).getValue();
          Operation *definition = value.getDefiningOp();
          auto defined =
              definition ? positions.find(definition) : positions.end();
          std::optional<unsigned> last =
              defined != positions.end() && value.getType().isInteger(32) &&
                      isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(
                          definition)
                  ? lastUse(value, defined->second)
                  : std::nullopt;
          bool inVariable =
              last && !aliases.contains(value) &&
              undisturbed(defined->second, *last) &&
              (!busyUntil || defined->second >= *busyUntil) &&
              llvm::none_of(variableStores,
                            [&](const Access &other) {
                              return other.operation != access.operation &&
                                     other.position > defined->second &&
                                     other.position <= *last;
                            }) &&
              llvm::none_of(variableLoads, [&](const Access &load) {
                return load.position > defined->second &&
                       load.position < access.position;
              });
          if (!inVariable) {
            writes[variable].push_back(access.position);
            continue;
          }
          aliases.try_emplace(value, slot);
          writes[variable].push_back(defined->second);
          busyUntil = *last;
        }
      }
      for (auto &[variable, variableLoads] : loads) {
        std::string slot = variableSlots.lookup(variable);
        ArrayRef<unsigned> variableWrites;
        if (auto found = writes.find(variable); found != writes.end())
          variableWrites = found->second;
        for (const Access &access : variableLoads) {
          Value value = access.operation->getResult(0);
          std::optional<unsigned> last = lastUse(value, access.position);
          // The last user may itself overwrite the variable: it reads its
          // operands first.
          if (last && undisturbed(access.position, *last) &&
              llvm::none_of(variableWrites, [&](unsigned write) {
                return write > access.position && write < *last;
              }))
            aliases.try_emplace(value, slot);
        }
      }
    }
  }

  LogicalResult planRawMemory() {
    uint64_t cursor = 4; // Keep the null pointer unmapped.
    llvm::StringMap<host::AddressOfOp> representativeAddresses;
    module.walk([&](host::AddressOfOp address) {
      representativeAddresses.try_emplace(address.getGlobal(), address);
    });
    for (host::GlobalOp global : module.getOps<host::GlobalOp>()) {
      if (global.getAddressSpace() != 0 || global.getLinkage() != "internal")
        return global.emitError(
            "raw Udon globals currently require internal address-space zero");
      Type type = global.getStorageType();
      if (global->hasAttr("vrc.udon_variable")) {
        if (failed(planUdonVariable(global)))
          return failure();
        continue;
      }
      auto bytes =
          dyn_cast_or_null<DenseI8ArrayAttr>(global.getInitialValueAttr());
      auto integer = dyn_cast<IntegerType>(type);
      bool scalar = (integer &&
                     (integer.getWidth() == 1 ||
                      (integer.getWidth() >= 8 && integer.getWidth() <= 64))) ||
                    type.isF32() || isa<host::PtrType>(type);
      if (!scalar && !bytes)
        return global.emitError() << "raw Udon global '" << global.getSymName()
                                  << "' with storage type " << type
                                  << " requires a serialized byte initializer";
      uint64_t alignment = static_cast<uint64_t>(global.getAlignment());
      cursor = llvm::alignTo(cursor, alignment);
      uint64_t scalarBytes = 4;
      if (integer)
        scalarBytes = llvm::divideCeil(integer.getWidth(), 8u);
      uint64_t objectBytes = bytes ? bytes.size() : scalarBytes;
      rawGlobalBases.try_emplace(global.getSymName(), cursor);
      host::AddressOfOp representative =
          representativeAddresses.lookup(global.getSymName());
      rawObjects.push_back(
          {global.getSymName().str(), "global",
           representative
               ? rawFallbackReason(representative.getResult(), !scalar)
               : (!scalar ? "aggregate_byte_layout"
                          : "address_observable_after_promotion"),
           cursor, objectBytes, alignment, typedHeapReason(global)});
      cursor += objectBytes;
      Attribute initial = global.getInitialValueAttr();
      SmallVector<int8_t> serialized(objectBytes, 0);
      if (bytes) {
        llvm::copy(bytes.asArrayRef(), serialized.begin());
      } else if (auto value = dyn_cast_or_null<IntegerAttr>(initial)) {
        APInt bits = value.getValue();
        if (isa<host::PtrType>(type)) {
          if (!bits.isZero())
            return global.emitError(
                "raw pointer initializer requires a null value");
        } else if (!integer || bits.getBitWidth() != integer.getWidth()) {
          return global.emitError("raw integer initializer type mismatch");
        } else {
          uint64_t raw = bits.getZExtValue();
          for (uint64_t byte = 0; byte < objectBytes; ++byte)
            serialized[byte] = static_cast<int8_t>((raw >> (byte * 8)) & 0xff);
        }
      } else if (auto value = dyn_cast_or_null<FloatAttr>(initial)) {
        if (!type.isF32() || !value.getType().isF32())
          return global.emitError(
              "raw floating initializer currently requires f32 storage");
        APInt bits = value.getValue().bitcastToAPInt();
        for (uint64_t byte = 0; byte < objectBytes; ++byte)
          serialized[byte] = static_cast<int8_t>(
              bits.extractBitsAsZExtValue(8, static_cast<unsigned>(byte * 8)));
      } else if (initial && !isa<UnitAttr>(initial)) {
        return global.emitError()
               << "raw global initializer is not serializable for @"
               << global.getSymName() << " with storage type " << type;
      }
      if (global.getRelocations() ||
          llvm::any_of(serialized, [](int8_t byte) { return byte != 0; }))
        rawGlobalInitializers.try_emplace(
            global.getSymName(),
            DenseI8ArrayAttr::get(module.getContext(), serialized));
    }
    // Every base is known now: write the words that hold an address or a
    // Unity buffer token into the serialized image.
    for (host::GlobalOp global : module.getOps<host::GlobalOp>()) {
      auto relocations = global.getRelocations();
      if (!relocations)
        continue;
      auto initializer = rawGlobalInitializers.find(global.getSymName());
      SmallVector<int8_t> serialized(initializer->second.asArrayRef());
      for (Attribute attribute : *relocations) {
        auto relocation = host::GlobalRelocation::parse(attribute);
        if (!relocation)
          return global.emitError("malformed raw global relocation");
        uint32_t word = 0;
        if (relocation->symbol) {
          auto base = rawGlobalBases.find(relocation->symbol.getValue());
          if (base == rawGlobalBases.end())
            return global.emitError("raw global relocation has no heap base");
          word = static_cast<uint32_t>(base->second) +
                 static_cast<uint32_t>(relocation->addend);
        } else {
          int64_t texture =
              relocation->assignedBuffer.getAs<IntegerAttr>("texture_id")
                  .getInt();
          int64_t capacity =
              relocation->assignedBuffer.getAs<IntegerAttr>("capacity_bytes")
                  .getInt();
          auto entry = llvm::find_if(unityBufferPool, [&](const auto &item) {
            return item.id == texture;
          });
          if (entry == unityBufferPool.end() || entry->logicalBytes != capacity)
            return global.emitError("raw global buffer relocation does not "
                                    "match the Unity buffer pool");
          word = entry->index + 1;
        }
        for (unsigned byte = 0; byte < 4; ++byte)
          serialized[relocation->offset + byte] =
              static_cast<int8_t>((word >> (byte * 8)) & 0xff);
      }
      initializer->second =
          DenseI8ArrayAttr::get(module.getContext(), serialized);
    }
    for (func::FuncOp function : module.getOps<func::FuncOp>()) {
      unsigned allocaIndex = 0;
      WalkResult result = function.walk([&](host::AllocaOp allocation) {
        auto constant =
            allocation.getByteSize().getDefiningOp<arith::ConstantOp>();
        auto bytes = constant ? dyn_cast<IntegerAttr>(constant.getValue())
                              : IntegerAttr();
        if (!bytes || bytes.getInt() <= 0 || bytes.getInt() > INT32_MAX) {
          allocation.emitError(
              "raw Udon alloca requires a positive constant byte size");
          return WalkResult::interrupt();
        }
        uint64_t alignment = static_cast<uint64_t>(allocation.getAlignment());
        cursor = llvm::alignTo(cursor, alignment);
        rawAllocaBases.try_emplace(allocation.getOperation(), cursor);
        // The placement names every alloca before it moves some of them.
        std::string name =
            (function.getSymName() + ":alloca" + std::to_string(allocaIndex++))
                .str();
        if (auto placed =
                allocation->getAttrOfType<StringAttr>("vrc.object_name"))
          name = placed.str();
        rawObjects.push_back({std::move(name), "alloca",
                              rawFallbackReason(allocation.getResult(), false),
                              cursor, static_cast<uint64_t>(bytes.getInt()),
                              alignment, typedHeapReason(allocation)});
        cursor += static_cast<uint64_t>(bytes.getInt());
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return failure();
    }
    // An operation that reads C memory through a pointer it was given, or
    // hands the raw heap out, needs the heap although no global or alloca is
    // planned.
    bool readsRawHeap = false;
    module.walk([&](Operation *operation) {
      if (isa<host::StringFromUtf16Op, host::RawMemoryArrayOp, host::MemcpyOp,
              host::MemmoveOp, host::MemsetOp>(operation))
        readsRawHeap = true;
      if (auto copy = dyn_cast<host::ByteHeapCopyOp>(operation))
        readsRawHeap |= copy.getRawSource() || copy.getRawDestination();
    });
    if (readsRawHeap && cursor == 4)
      cursor = 8;
    if (cursor > 4) {
      if (cursor > INT32_MAX)
        return module.emitError("raw Udon heap exceeds signed i32 capacity");
      rawHeapBytes = cursor;
      addSlot(rawHeapSlot, "SystemInt32Array", "null",
              externalRawHeapInitialization);
      addSlot(rawHeapLengthSlot, "SystemInt32",
              std::to_string(rawHeapWordCount()), false);
    }
    llvm::StringMap<unsigned> addressOccurrences;
    module.walk([&](host::AddressOfOp address) {
      if (rawGlobalBases.contains(address.getGlobal()))
        ++addressOccurrences[address.getGlobal()];
    });
    SmallVector<std::pair<std::string, unsigned>> orderedAddresses;
    orderedAddresses.reserve(addressOccurrences.size());
    for (const auto &entry : addressOccurrences)
      orderedAddresses.emplace_back(entry.first().str(), entry.second);
    llvm::sort(orderedAddresses, [](const auto &left, const auto &right) {
      if (left.second != right.second)
        return left.second > right.second;
      return left.first < right.first;
    });
    rawAddressCandidates = std::move(orderedAddresses);
    return success();
  }

  void planAddressCaches() {
    enum class Kind { RawAddress, ReturnAddress };
    struct Candidate {
      Kind kind;
      std::string id;
      uint64_t value;
      uint64_t score;
      Operation *call = nullptr;
    };
    SmallVector<Candidate> candidates;
    auto literalSavings = [](uint64_t value) {
      unsigned highestNibble = 0;
      for (unsigned nibble = 1; nibble < 8; ++nibble)
        if ((value >> (nibble * 4)) & 15)
          highestNibble = nibble;
      unsigned nonzeroLowerNibbles = 0;
      for (unsigned nibble = 0; nibble < highestNibble; ++nibble)
        nonzeroLowerNibbles += ((value >> (nibble * 4)) & 15) != 0;
      // emitI32Literal copies the highest nibble, then uses one 32-byte shift
      // and one 32-byte OR for each nonzero lower nibble, and one more shift
      // for trailing zero nibbles. A cached constant replaces that whole tail
      // with the same 20-byte COPY.
      bool trailingZeros = highestNibble && !(value & 15);
      return (2 * nonzeroLowerNibbles + trailingZeros) * 32;
    };
    for (const auto &[symbol, occurrences] : rawAddressCandidates)
      candidates.push_back(
          {Kind::RawAddress, symbol, rawGlobalBases.at(symbol),
           occurrences * literalSavings(rawGlobalBases.at(symbol))});

    unsigned callOrdinal = 0;
    module.walk([&](Operation *operation) {
      if (!isa<func::CallOp, host::CallOp>(operation))
        return;
      candidates.push_back({Kind::ReturnAddress, std::to_string(callOrdinal++),
                            0, 536, operation});
    });
    llvm::sort(candidates, [](const Candidate &left, const Candidate &right) {
      if (left.score != right.score)
        return left.score > right.score;
      if (left.kind != right.kind)
        return left.kind < right.kind;
      return std::tie(left.value, left.id) < std::tie(right.value, right.id);
    });
    rawAddressCacheCandidateCount = candidates.size();

    unsigned addedSlots = 0;
    for (const Candidate &candidate : candidates) {
      if (candidate.kind == Kind::ReturnAddress) {
        if (addedSlots == rawAddressCacheLimit)
          continue;
        std::string slot = "__vrc_cached_return_address_" + candidate.id;
        cachedReturnAddressSlots.try_emplace(candidate.call, std::move(slot));
        ++addedSlots;
        continue;
      }
      std::string constantKey =
          "SystemInt32\n" + std::to_string(candidate.value);
      // A small value is free only when a previous lowering decision already
      // materialized it. Caching the value can remove the literal path that
      // would otherwise have created its nibble slot, so 0..15 cannot be
      // assumed to exist merely because the generic materializer can use it.
      bool exists = immutableSlots.contains(constantKey);
      if (!exists && addedSlots == rawAddressCacheLimit)
        continue;
      std::string slot =
          immutableSlot("SystemInt32", std::to_string(candidate.value));
      if (!exists)
        ++addedSlots;
      cachedRawGlobalSlots.try_emplace(candidate.id, slot);
      cachedRawGlobalBases.emplace_back(candidate.value, std::move(slot));
    }
  }

  LogicalResult lower(func::FuncOp function) {
    auto exportId = function->getAttrOfType<IntegerAttr>("vrc.export_id");
    FunctionPlan &plan = functionPlans.at(function.getOperation());
    std::string prefix = plan.prefix;
    plan.entryAddress = address;

    if (exportId) {
      const UdonSharpMethodABI &abi = methodABIs.at(function.getOperation());
      SmallVector<NamedAttribute> exportFields;
      exportFields.push_back(
          builder.getNamedAttr("name", builder.getStringAttr(abi.eventName)));
      exportFields.push_back(builder.getNamedAttr(
          "address", builder.getI64IntegerAttr(static_cast<int64_t>(address))));
      exportFields.push_back(builder.getNamedAttr(
          "function", builder.getStringAttr(function.getSymName())));
      exportFields.push_back(builder.getNamedAttr("export_id", exportId));
      exports.push_back(DictionaryAttr::get(module.getContext(), exportFields));
    } else if (function->hasAttr("vrc.compiler_async_completion")) {
      auto event = function->getAttrOfType<StringAttr>("vrc.udon_event");
      SmallVector<NamedAttribute> exportFields;
      exportFields.push_back(builder.getNamedAttr("name", event));
      exportFields.push_back(builder.getNamedAttr(
          "address", builder.getI64IntegerAttr(static_cast<int64_t>(address))));
      exportFields.push_back(builder.getNamedAttr(
          "function", builder.getStringAttr(function.getSymName())));
      exports.push_back(DictionaryAttr::get(module.getContext(), exportFields));
    }

    llvm::DenseMap<Value, std::string> valueSlots;
    llvm::DenseMap<Value, uint64_t> globalBaseOffsets;
    llvm::DenseMap<Value, unsigned> valueColors;
    llvm::DenseMap<Value, unsigned> valueOrdinals;
    llvm::DenseMap<Value, llvm::DenseSet<Value>> interference;
    llvm::DenseMap<Value, std::string> valueUdonTypes;
    llvm::DenseMap<Value, unsigned> descriptorColors;
    llvm::DenseMap<Value, unsigned> descriptorOrdinals;
    llvm::DenseMap<Value, llvm::DenseSet<Value>> descriptorInterference;
    SmallVector<Value> colorableValues;
    SmallVector<Value> descriptors;
    auto isColorableResult = [&](Operation &operation) {
      return (!isa<arith::ConstantOp>(operation) ||
              materializedConstants.contains(&operation)) &&
             !isa<memref::GetGlobalOp, ::vrc::vrc::DispatchDescCreateOp,
                  host::FrameCreateOp, udonhl::LiteralMaterializeOp>(operation);
    };
    for (Block &block : function.getBody()) {
      if (&block != &function.getBody().front())
        for (BlockArgument argument : block.getArguments())
          colorableValues.push_back(argument);
      for (Operation &operation : block)
        if (auto descriptor =
                dyn_cast<::vrc::vrc::DispatchDescCreateOp>(operation))
          descriptors.push_back(descriptor.getResult());
        else if (isColorableResult(operation))
          llvm::append_range(colorableValues, operation.getResults());
    }
    for (auto [ordinal, value] : llvm::enumerate(colorableValues))
      valueOrdinals.try_emplace(value, ordinal);
    for (Value value : colorableValues) {
      auto type = udonType(value.getType());
      if (succeeded(type))
        valueUdonTypes.try_emplace(value, type->str());
    }
    for (auto [ordinal, descriptor] : llvm::enumerate(descriptors))
      descriptorOrdinals.try_emplace(descriptor, ordinal);

    // Values interfere within their Udon type (a value without one has the
    // empty type), dispatch descriptors among themselves.
    llvm::StringMap<unsigned> typePartitions;
    DenseMap<Value, unsigned> valuePartitions;
    for (Value value : colorableValues)
      valuePartitions.try_emplace(
          value,
          typePartitions
              .try_emplace(valueUdonTypes.lookup(value), typePartitions.size())
              .first->second);
    unsigned descriptorPartition = typePartitions.size();
    auto partitionOf = [&](Value value) -> std::optional<unsigned> {
      auto found = valuePartitions.find(value);
      if (found != valuePartitions.end())
        return found->second;
      if (descriptorOrdinals.contains(value))
        return descriptorPartition;
      return std::nullopt;
    };
    auto addPair = [&](Value left, Value right) {
      std::optional<unsigned> partition = partitionOf(left);
      if (left == right || partition != partitionOf(right))
        return;
      auto &graph = *partition == descriptorPartition ? descriptorInterference
                                                      : interference;
      graph[left].insert(right);
      graph[right].insert(left);
    };
    auto before = [&](Value left, Value right) {
      auto rank = [&](Value value) {
        auto ordinal = valueOrdinals.find(value);
        return ordinal != valueOrdinals.end()
                   ? uint64_t(ordinal->second)
                   : (uint64_t(1) << 32) + descriptorOrdinals.lookup(value);
      };
      return rank(left) < rank(right);
    };
    Liveness liveness(function);
    forEachSimultaneouslyLive(
        function, liveness, partitionOf, before, addPair,
        [&](Operation *operation, ArrayRef<Value> live) {
          // Operands dying here, and the results of values, are live here
          // already; one that is not is paired here.
          SmallVector<Value> extra;
          auto addExtra = [&](Value value, bool descriptorToo) {
            if ((valuePartitions.contains(value) ||
                 (descriptorToo && descriptorOrdinals.contains(value))) &&
                !llvm::is_contained(live, value) &&
                !llvm::is_contained(extra, value))
              extra.push_back(value);
          };
          for (Value operand : operation->getOperands())
            addExtra(operand, true);
          for (Value result : operation->getResults())
            addExtra(result, false);
          for (auto [index, value] : llvm::enumerate(extra)) {
            for (Value other : live)
              addPair(value, other);
            for (Value other : ArrayRef<Value>(extra).drop_front(index + 1))
              addPair(value, other);
          }
        });
    SmallVector<Value> coloringOrder(colorableValues);
    llvm::sort(coloringOrder, [&](Value left, Value right) {
      size_t leftDegree = interference[left].size();
      size_t rightDegree = interference[right].size();
      if (leftDegree != rightDegree)
        return leftDegree > rightDegree;
      return valueOrdinals.lookup(left) < valueOrdinals.lookup(right);
    });
    for (Value value : coloringOrder) {
      llvm::SmallSet<unsigned, 16> used;
      for (Value neighbor : interference[value]) {
        auto found = valueColors.find(neighbor);
        if (found != valueColors.end())
          used.insert(found->second);
      }
      unsigned color = 0;
      while (used.contains(color))
        ++color;
      valueColors.try_emplace(value, color);
    }
    SmallVector<Value> descriptorColoringOrder(descriptors);
    llvm::sort(descriptorColoringOrder, [&](Value left, Value right) {
      size_t leftDegree = descriptorInterference[left].size();
      size_t rightDegree = descriptorInterference[right].size();
      if (leftDegree != rightDegree)
        return leftDegree > rightDegree;
      return descriptorOrdinals.lookup(left) < descriptorOrdinals.lookup(right);
    });
    for (Value descriptor : descriptorColoringOrder) {
      llvm::SmallSet<unsigned, 16> used;
      for (Value neighbor : descriptorInterference[descriptor]) {
        auto found = descriptorColors.find(neighbor);
        if (found != descriptorColors.end())
          used.insert(found->second);
      }
      unsigned color = 0;
      while (used.contains(color))
        ++color;
      descriptorColors.try_emplace(descriptor, color);
    }
    auto coloredSlot = [&](Value value) -> std::string {
      auto type = udonType(value.getType());
      auto storageKey = slotStorageKey(value.getType());
      if (failed(type) || failed(storageKey))
        return {};
      auto shared = interproceduralValueSlots.find(value);
      std::string name = shared != interproceduralValueSlots.end()
                             ? shared->second
                             : prefix + "r_" + *storageKey + "_" +
                                   std::to_string(valueColors.lookup(value));
      addSlot(name, *type, "null", false);
      scalarRegisterSlots.try_emplace(name, type->str());
      return name;
    };
    llvm::DenseMap<Operation *, SmallVector<std::string>> frameSlots;
    llvm::DenseMap<Operation *, SmallVector<std::string>> descriptorSlots;
    llvm::DenseMap<Operation *, std::string> allocaLengthSlots;
    for (auto [index, argument] : llvm::enumerate(function.getArguments())) {
      auto type = *udonType(argument.getType());
      std::string name = plan.parameterSlots[index];
      bool publicSlot = function->hasAttr("vrc.compiler_async_completion");
      addSlot(name, type, "null", publicSlot);
      valueSlots[argument] = name;
    }
    std::string resultSlot;
    if (function.getNumResults()) {
      auto type = *udonType(function.getResultTypes().front());
      resultSlot = *plan.resultSlot;
      addSlot(resultSlot, type, "null", false);
    }
    if (plan.returnSlot)
      addSlot(*plan.returnSlot, "SystemUInt32", "0", false);
    if (exportId)
      addSlot(udonclStatusSlot(exportId.getInt()), "SystemInt32", "0", false);

    SmallVector<runtime::AwaitOp> awaits;
    function.walk([&](runtime::AwaitOp await) { awaits.push_back(await); });
    if (!awaits.empty() && !exportId)
      return function.emitError()
             << "suspending helper " << function.getSymName()
             << " must be inlined into a Udon export";
    llvm::DenseMap<Operation *, int32_t> awaitStates;
    llvm::DenseMap<Operation *, Operation *> awaitResumeJumps;
    if (!awaits.empty()) {
      addSlot(asyncResumeStateSlot, "SystemInt32", "0", true);
      addSlot(asyncCompletionStatusSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandKindSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandBufferSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandOffsetSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandSizeSlot, "SystemInt32", "0", true);
      addSlot(asyncCommandPointerSlot, "SystemInt32", "0", true);
      addSlot(asyncEventSlot, "SystemInt32", "1", true);
      std::string stateSlot = prefix + "await_state_value";
      addSlot(stateSlot, "SystemInt32", "0", false);
      for (auto [index, await] : llvm::enumerate(awaits)) {
        int32_t state = static_cast<int32_t>(index + 1);
        awaitStates.try_emplace(await.getOperation(), state);
        constexpr StringLiteral matches = "__vrc_await_state_matches";
        addSlot(matches, "SystemBoolean", "null", false);
        emitI32Literal(function.getLoc(), static_cast<uint32_t>(state),
                       stateSlot);
        emitPush(function.getLoc(), asyncResumeStateSlot);
        emitPush(function.getLoc(), stateSlot);
        emitPush(function.getLoc(), matches);
        emitExtern(function.getLoc(),
                   "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                   "SystemBoolean");
        emitPush(function.getLoc(), matches);
        Operation *next = create(
            function.getLoc(), vm::JumpIfFalseOp::getOperationName(),
            {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
        address += 8;
        emitCopy(function.getLoc(), immutableSlot("SystemInt32", "0"),
                 asyncResumeStateSlot);
        awaitResumeJumps.try_emplace(await.getOperation(),
                                     emitJump(function.getLoc(), 0));
        next->setAttr("target",
                      builder.getI64IntegerAttr(static_cast<int64_t>(address)));
      }
    }

    llvm::DenseMap<Value, std::string> variableAliases;
    planVariableAliases(function, variableAliases);

    // Allocate every SSA value before emitting code. This makes block argument
    // transfer and forward-branch relocation independent of traversal order.
    unsigned valueIndex = 0;
    for (auto [blockIndex, block] : llvm::enumerate(function.getBody())) {
      if (blockIndex)
        for (auto [argumentIndex, argument] :
             llvm::enumerate(block.getArguments())) {
          auto type = udonType(argument.getType());
          if (failed(type))
            return function.emitError("unsupported Udon block argument type");
          std::string name = coloredSlot(argument);
          valueSlots[argument] = name;
        }
      for (Operation &operation : block) {
        if (auto getGlobal = dyn_cast<memref::GetGlobalOp>(operation)) {
          auto found = globalPlans.find(getGlobal.getName());
          if (found == globalPlans.end() ||
              found->second.type != getGlobal.getType())
            return getGlobal.emitError(
                "Udon global reference does not match a defined array");
          valueSlots[getGlobal.getResult()] = found->second.slot;
          globalBaseOffsets.try_emplace(getGlobal.getResult(),
                                        found->second.base);
          continue;
        }
        if (auto alloca = dyn_cast<memref::AllocaOp>(operation)) {
          auto type = alloca.getType();
          if (type.getRank() != 1 || !type.hasStaticShape() ||
              type.getNumElements() <= 0 || type.getNumElements() > INT32_MAX ||
              (!type.getElementType().isInteger(32) &&
               !type.getElementType().isF32()) ||
              !alloca.getDynamicSizes().empty() ||
              !alloca.getSymbolOperands().empty())
            return alloca.emitError(
                "Udon local array requires a fixed non-empty i32/f32 shape");
          std::string name = coloredSlot(alloca.getResult());
          valueSlots[alloca.getResult()] = name;
          std::string length = name + "_length";
          addSlot(length, "SystemInt32", std::to_string(type.getNumElements()),
                  false);
          allocaLengthSlots[alloca.getOperation()] = std::move(length);
          continue;
        }
        if (auto allocation = dyn_cast<host::AllocaOp>(operation)) {
          auto found = rawAllocaBases.find(allocation.getOperation());
          if (found == rawAllocaBases.end())
            return allocation.emitError("raw alloca has no static heap plan");
          std::string name = coloredSlot(allocation.getResult());
          valueSlots[allocation.getResult()] = name;
          continue;
        }
        // The raw heap array is the raw heap variable itself, which every
        // raw load and store indexes.
        if (auto heap = dyn_cast<host::RawMemoryArrayOp>(operation)) {
          valueSlots[heap.getResult()] = rawHeapSlot.str();
          continue;
        }
        if (auto addressOf = dyn_cast<host::AddressOfOp>(operation)) {
          auto found = rawGlobalBases.find(addressOf.getGlobal());
          if (found == rawGlobalBases.end())
            return addressOf.emitError("raw global has no static heap plan");
          std::string name = coloredSlot(addressOf.getResult());
          valueSlots[addressOf.getResult()] = name;
          continue;
        }
        if (!operation.getNumResults())
          continue;
        if (auto alias = variableAliases.find(operation.getResult(0));
            alias != variableAliases.end()) {
          valueSlots[operation.getResult(0)] = alias->second;
          continue;
        }
        if (auto materialize =
                dyn_cast<udonhl::LiteralMaterializeOp>(operation)) {
          auto type = udonType(materialize.getResult().getType());
          if (failed(type))
            return materialize.emitError(
                "literal materialization has unsupported Udon type");
          auto allocated =
              interproceduralValueSlots.find(materialize.getResult());
          if (allocated == interproceduralValueSlots.end())
            return materialize.emitError(
                "literal materialization has no allocated writable color");
          std::string name = allocated->second;
          addSlot(name, *type, "null", false);
          scalarRegisterSlots.try_emplace(name, type->str());
          valueSlots[materialize.getResult()] = name;
          continue;
        }
        if (auto descriptor =
                dyn_cast<::vrc::vrc::DispatchDescCreateOp>(operation)) {
          SmallVector<std::string> snapshots;
          unsigned color = descriptorColors.lookup(descriptor.getResult());
          bool direct = dispatchReadsScalarsDirectly(descriptor);
          for (auto [index, scalar] :
               llvm::enumerate(descriptor.getScalars())) {
            auto type = udonType(scalar.getType());
            if (failed(type))
              return descriptor.emitError(
                  "dispatch scalar has unsupported Udon type");
            if (direct) {
              // Resolved to the scalar's own slot when the descriptor is
              // lowered.
              snapshots.emplace_back();
              continue;
            }
            std::string name = prefix + "descriptor_" + std::to_string(color) +
                               "_" + std::to_string(index) + "_" + type->str();
            addSlot(name, *type, "null", false);
            snapshots.push_back(std::move(name));
          }
          descriptorSlots.try_emplace(descriptor.getOperation(),
                                      std::move(snapshots));
          continue;
        }
        if (auto cast = dyn_cast<UnrealizedConversionCastOp>(operation)) {
          if (cast.getInputs().size() != 1 || cast.getOutputs().size() != 1)
            return cast.emitError(
                "Udon token conversion requires one input and one output");
          std::string source = valueSlots.lookup(cast.getInputs().front());
          if (source.empty())
            return cast.emitError("Udon token conversion has no source slot");
          std::string output = coloredSlot(cast.getOutputs().front());
          if (output.empty())
            return cast.emitError(
                "Udon token conversion has no colorable output slot");
          // A conversion is an SSA definition, even when both sides share the
          // same physical Udon type. Aliasing the result to the input's slot
          // shortens the result's effective live range to that of the input.
          // A later definition may then overwrite the slot before the result
          // is consumed by a multi-operand operation. Keep the result in its
          // own colored value; graph coloring can coalesce it only after the
          // combined live range is represented explicitly.
          valueSlots[cast.getOutputs().front()] = output;
          continue;
        }
        if (auto allocation = dyn_cast<::vrc::vrc::BufferAllocOp>(operation)) {
          std::string logicalId = valueSlots.lookup(allocation.getLogicalId());
          if (logicalId.empty())
            return allocation.emitError(
                "Unity buffer allocation requires a logical-id slot");
          valueSlots[allocation.getBuffer()] =
              coloredSlot(allocation.getBuffer());
          valueSlots[allocation.getStatus()] =
              coloredSlot(allocation.getStatus());
          continue;
        }
        if (auto staticBuffer =
                dyn_cast<::vrc::vrc::StaticBufferOp>(operation)) {
          addSlot("__udoncl_static_tensors", "UnityEngineTexture2DArray",
                  "null", true);
          valueSlots[staticBuffer.getBuffer()] =
              coloredSlot(staticBuffer.getBuffer());
          continue;
        }
        if (auto assignedBuffer =
                dyn_cast<::vrc::vrc::AssignedBufferOp>(operation)) {
          valueSlots[assignedBuffer.getBuffer()] =
              coloredSlot(assignedBuffer.getBuffer());
          continue;
        }
        if (auto frame = dyn_cast<host::FrameCreateOp>(operation)) {
          std::string frameName =
              prefix + "frame_" + std::to_string(frameSlots.size());
          addSlot(frameName, "SystemInt32", "0", false);
          valueSlots[frame.getFrame()] = frameName;
          SmallVector<std::string> persistent;
          for (auto [slot, attribute] : llvm::enumerate(frame.getSlotTypes())) {
            auto type = dyn_cast<TypeAttr>(attribute);
            if (!type)
              return frame.emitError(
                  "static continuation frame requires type attributes");
            auto udon = udonType(type.getValue());
            if (failed(udon) ||
                (!type.getValue().isInteger(32) && !type.getValue().isF32()))
              return frame.emitError(
                  "static continuation frame supports only i32/f32 slots");
            std::string slotName = frameName + "_slot_" + std::to_string(slot);
            addSlot(slotName, *udon, "0", false);
            asyncPersistentSlots.try_emplace(slotName, udon->str());
            persistent.push_back(std::move(slotName));
          }
          frameSlots.try_emplace(frame.getOperation(), std::move(persistent));
          continue;
        }
        if (operation.getNumResults() != 1)
          return operation.emitError(
              "initial Udon lowering supports one result "
              "per non-allocation operation");
        auto type = udonType(operation.getResult(0).getType());
        if (failed(type))
          return operation.emitError("unsupported Udon result type");
        std::string initial = "null";
        std::string kind = "v";
        std::string constantIdentity;
        if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
          kind = "c";
          llvm::raw_string_ostream identityStream(constantIdentity);
          constant.getValue().print(identityStream);
          identityStream.flush();
          if (constant.getType().isInteger(1)) {
            initial = "null";
          } else if (auto integer =
                         dyn_cast<IntegerAttr>(constant.getValue())) {
            if (constant.getType().isInteger(64)) {
              initial = "null";
            } else {
              initial = std::to_string(integer.getInt());
            }
          } else if (auto floating = dyn_cast<FloatAttr>(constant.getValue())) {
            llvm::SmallString<32> text;
            floating.getValue().toString(text);
            initial = text.str().str();
            // The Worlds SDK assembler does not accept scientific notation.
            // Reformat every finite exponent spelling as an equivalent
            // fixed-decimal literal, including small values with a negative
            // exponent.
            size_t exponent = initial.find_first_of("eE");
            if (exponent != std::string::npos) {
              text.clear();
              floating.getValue().toString(text, 50, 400);
              initial = text.str().str();
              if (initial.find('.') == std::string::npos)
                initial += ".0";
            }
          } else
            return constant.emitError("unsupported scalar constant attribute");
        }
        std::string name;
        if (kind == "c") {
          if (materializedConstants.contains(&operation) ||
              pooledConstants.contains(&operation)) {
            name = coloredSlot(operation.getResult(0));
            valueSlots[operation.getResult(0)] = name;
            continue;
          }
          Type constantType = operation.getResult(0).getType();
          if (!constantType.isInteger(1) && !constantType.isInteger(64)) {
            auto constant = cast<arith::ConstantOp>(operation);
            name =
                requestResidentLiteral(constant.getType(), constant.getValue(),
                                       initial, "source", "arith_constant");
            valueSlots[operation.getResult(0)] = name;
            continue;
          }
          std::string key = type->str() + "\n" + constantIdentity;
          // Every occurrence with this type and value materializes the same
          // immutable value. i1/i64 need runtime construction because the SDK
          // assembler cannot encode all literals directly, but writing the
          // same module-wide slot is still safe across helpers and exports.
          auto found = sharedConstantSlots.find(key);
          if (found == sharedConstantSlots.end()) {
            name = "__vrc_constant_" + std::to_string(sharedConstantIndex++);
            addSlot(name, *type, initial, false);
            sharedConstantSlots.try_emplace(key, name);
          } else {
            name = found->second;
          }
          auto constant = cast<arith::ConstantOp>(operation);
          recordResidentLiteral(constant.getType(), constant.getValue(), name,
                                "source", "arith_constant");
        } else {
          name = coloredSlot(operation.getResult(0));
        }
        valueSlots[operation.getResult(0)] = name;
      }
    }

    if ((exportId || function->hasAttr("vrc.compiler_async_completion")) &&
        needsGlobalInitialization())
      emitGlobalInitialization(function.getLoc());

    llvm::DenseMap<Block *, uint64_t> blockAddresses;
    SmallVector<std::pair<Operation *, Block *>> relocations;
    auto copies = [&](Location location, ValueRange sources,
                      Block *destination) -> LogicalResult {
      if (sources.size() != destination->getNumArguments())
        return emitError(location)
               << "branch operand count does not match destination";
      struct Move {
        std::string source;
        std::string destination;
        std::string type;
      };
      SmallVector<Move> moves;
      for (auto [source, target] :
           llvm::zip(sources, destination->getArguments())) {
        std::string sourceSlot = valueSlots.lookup(source);
        std::string targetSlot = valueSlots.lookup(target);
        if (sourceSlot.empty() || targetSlot.empty())
          return emitError(location)
                 << "branch value has no allocated Udon heap slot";
        if (sourceSlot == targetSlot)
          continue;
        auto type = udonType(target.getType());
        if (failed(type))
          return emitError(location) << "branch target has unsupported type";
        moves.push_back(
            {std::move(sourceSlot), std::move(targetSlot), type->str()});
      }
      while (!moves.empty()) {
        auto safe = llvm::find_if(moves, [&](const Move &move) {
          return llvm::none_of(moves, [&](const Move &candidate) {
            return candidate.source == move.destination;
          });
        });
        if (safe != moves.end()) {
          emitCopy(location, safe->source, safe->destination);
          moves.erase(safe);
          continue;
        }
        Move &cycle = moves.front();
        std::string scratch = cycle.type == "SystemInt32"
                                  ? "__vrc_return_address_i32"
                                  : "__vrc_parallel_copy_scratch_" + cycle.type;
        addSlot(scratch, cycle.type, cycle.type == "SystemInt32" ? "0" : "null",
                false);
        emitCopy(location, cycle.source, scratch);
        std::string captured = cycle.source;
        for (Move &move : moves)
          if (move.source == captured)
            move.source = scratch;
      }
      return success();
    };
    auto jumpTo = [&](Location location, Block *target) {
      Operation *jump = emitJump(location, 0);
      relocations.emplace_back(jump, target);
    };
    // Blocks are emitted in function order, so the jump that ends a block
    // and targets the next block is a fall-through.
    auto jumpToUnlessNext = [&](Location location, Block *current,
                                Block *target) {
      if (current->getNextNode() != target)
        jumpTo(location, target);
    };
    auto materializeRawGlobalAddress = [&](Value value,
                                           Location location) -> LogicalResult {
      auto addressOf = value.getDefiningOp<host::AddressOfOp>();
      if (!addressOf)
        return success();
      auto found = rawGlobalBases.find(addressOf.getGlobal());
      if (found == rawGlobalBases.end())
        return addressOf.emitError("raw global has no static heap plan");
      std::string result = valueSlots.lookup(value);
      if (result.empty())
        return addressOf.emitError("raw global address has no Udon slot");
      auto cached = cachedRawGlobalSlots.find(addressOf.getGlobal());
      if (cached != cachedRawGlobalSlots.end())
        emitCopy(location, cached->second, result);
      else
        emitRawAddress(location, found->second, result);
      return success();
    };
    auto rawAddressCrossesCall = [&](host::AddressOfOp addressOf,
                                     Operation *use) {
      Operation *cursor = addressOf->getNextNode();
      Operation *end = addressOf->getBlock() == use->getBlock() ? use : nullptr;
      for (; cursor && cursor != end; cursor = cursor->getNextNode())
        if (isa<func::CallOp, host::CallOp>(cursor))
          return true;
      return false;
    };
    // Raw addresses known at compile time: a raw global, a raw alloca and
    // any constant byte offset from one. A word-aligned access through such an
    // address indexes the raw heap with a literal, and an address whose every
    // use is such an access is never materialized.
    llvm::DenseMap<Value, uint64_t> staticRawAddresses;
    for (bool changed = true; changed;) {
      changed = false;
      function.walk([&](Operation *operation) {
        if (operation->getNumResults() != 1 ||
            staticRawAddresses.contains(operation->getResult(0)))
          return;
        std::optional<uint64_t> address;
        if (auto addressOf = dyn_cast<host::AddressOfOp>(operation)) {
          auto found = rawGlobalBases.find(addressOf.getGlobal());
          if (found != rawGlobalBases.end())
            address = found->second;
        } else if (auto allocation = dyn_cast<host::AllocaOp>(operation)) {
          auto found = rawAllocaBases.find(operation);
          if (found != rawAllocaBases.end())
            address = found->second;
        } else if (auto pointer = dyn_cast<host::PtrAddOp>(operation)) {
          auto base = staticRawAddresses.find(pointer.getPointer());
          llvm::APInt offset;
          if (base != staticRawAddresses.end() &&
              matchPattern(pointer.getByteOffset(), m_ConstantInt(&offset))) {
            int64_t sum =
                static_cast<int64_t>(base->second) + offset.getSExtValue();
            if (sum >= 0 && sum <= INT32_MAX)
              address = static_cast<uint64_t>(sum);
          }
        }
        if (!address)
          return;
        staticRawAddresses.try_emplace(operation->getResult(0), *address);
        changed = true;
      });
    }
    auto staticWordAccess = [&](Operation *operation,
                                Value pointer) -> std::optional<uint64_t> {
      Type type;
      uint64_t alignment = 0;
      if (auto load = dyn_cast<host::LoadOp>(operation)) {
        if (load.getPointer() != pointer)
          return std::nullopt;
        type = load.getResult().getType();
        alignment = load.getAlignment();
      } else if (auto store = dyn_cast<host::StoreOp>(operation)) {
        // The stored value itself is not an access through the address.
        if (store.getPointer() != pointer || store.getValue() == pointer)
          return std::nullopt;
        type = store.getValue().getType();
        alignment = store.getAlignment();
      } else {
        return std::nullopt;
      }
      auto address = staticRawAddresses.find(pointer);
      if (address == staticRawAddresses.end() || alignment < 4 ||
          address->second % 4 != 0)
        return std::nullopt;
      if (!type.isInteger(32) && !type.isInteger(64) && !type.isF32() &&
          !isa<host::PtrType, runtime::BufferType, runtime::EventType,
               runtime::DispatchDescType>(type))
        return std::nullopt;
      return address->second;
    };
    llvm::DenseSet<Operation *> foldedRawAddresses;
    for (const auto &entry : staticRawAddresses)
      foldedRawAddresses.insert(entry.first.getDefiningOp());
    for (bool changed = true; changed;) {
      changed = false;
      for (const auto &entry : staticRawAddresses) {
        Operation *definition = entry.first.getDefiningOp();
        if (!foldedRawAddresses.contains(definition))
          continue;
        bool folded = llvm::all_of(entry.first.getUses(), [&](OpOperand &use) {
          Operation *user = use.getOwner();
          if (staticWordAccess(user, entry.first))
            return true;
          auto pointer = dyn_cast<host::PtrAddOp>(user);
          return pointer && pointer.getPointer() == entry.first &&
                 pointer.getByteOffset() != entry.first &&
                 foldedRawAddresses.contains(user);
        });
        if (!folded) {
          foldedRawAddresses.erase(definition);
          changed = true;
        }
      }
    }
    auto typedArrayIndex = [&](Location location, Value array,
                               StringRef logicalIndex) -> std::string {
      uint64_t base = globalBaseOffsets.lookup(array);
      if (!base)
        return logicalIndex.str();
      constexpr StringLiteral baseSlot = "__vrc_typed_bank_base";
      constexpr StringLiteral resultSlot = "__vrc_typed_bank_index";
      addSlot(baseSlot, "SystemInt32", "0", false);
      addSlot(resultSlot, "SystemInt32", "0", false);
      emitI32Literal(location, base, baseSlot);
      emitPush(location, logicalIndex);
      emitPush(location, baseSlot);
      emitPush(location, resultSlot);
      emitExtern(location,
                 "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                 "SystemInt32");
      return resultSlot.str();
    };

    for (Block &block : function.getBody()) {
      blockAddresses[&block] = address;
      globalBlockAddresses[&block] = address;
      for (Operation &operation : block) {
        // address_of is a pure constant in the raw-memory model. Re-materialize
        // it at a direct use when the original value crosses an internal call,
        // because interprocedural scalar-slot reuse need not preserve that
        // shared slot.  Avoid doing this for ordinary uses: raw-address
        // construction is intentionally verbose on Udon and belongs outside
        // hot straight-line paths whenever no call can clobber the value.
        llvm::SmallPtrSet<Operation *, 4> materializedAddresses;
        for (Value operand : operation.getOperands()) {
          auto addressOf = operand.getDefiningOp<host::AddressOfOp>();
          if (addressOf && !foldedRawAddresses.contains(&operation) &&
              !staticWordAccess(&operation, operand) &&
              rawAddressCrossesCall(addressOf, &operation) &&
              materializedAddresses.insert(addressOf.getOperation()).second &&
              failed(materializeRawGlobalAddress(operand, operation.getLoc())))
            return failure();
        }
        if (isa<memref::GetGlobalOp>(operation))
          continue;
        if (auto alloca = dyn_cast<memref::AllocaOp>(operation)) {
          std::string length = allocaLengthSlots.lookup(&operation);
          std::string result = valueSlots.lookup(alloca.getResult());
          if (length.empty() || result.empty())
            return alloca.emitError(
                "Udon local array has no allocated heap slots");
          emitPush(alloca.getLoc(), length);
          emitPush(alloca.getLoc(), result);
          emitExtern(
              alloca.getLoc(),
              alloca.getType().getElementType().isF32()
                  ? "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
                  : "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array");
          continue;
        }
        if (foldedRawAddresses.contains(&operation))
          continue;
        if (auto allocation = dyn_cast<host::AllocaOp>(operation)) {
          auto found = rawAllocaBases.find(allocation.getOperation());
          if (found == rawAllocaBases.end())
            return allocation.emitError("raw alloca has no static heap plan");
          emitI32Literal(allocation.getLoc(), found->second,
                         valueSlots.lookup(allocation.getResult()));
          continue;
        }
        if (auto addressOf = dyn_cast<host::AddressOfOp>(operation)) {
          auto found = rawGlobalBases.find(addressOf.getGlobal());
          if (found == rawGlobalBases.end())
            return addressOf.emitError("raw global has no static heap plan");
          auto cached = cachedRawGlobalSlots.find(addressOf.getGlobal());
          if (cached != cachedRawGlobalSlots.end())
            emitCopy(addressOf.getLoc(), cached->second,
                     valueSlots.lookup(addressOf.getResult()));
          else
            emitRawAddress(addressOf.getLoc(), found->second,
                           valueSlots.lookup(addressOf.getResult()));
          continue;
        }
        if (auto cast = dyn_cast<UnrealizedConversionCastOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getInputs().front());
          std::string output = valueSlots.lookup(cast.getOutputs().front());
          if (source.empty() || output.empty())
            return cast.emitError("Udon token conversion has missing slots");
          emitCopy(cast.getLoc(), source, output);
          continue;
        }
        if (auto cast = dyn_cast<arith::IndexCastOp>(operation)) {
          Type inputType = cast.getOperand().getType();
          Type outputType = cast.getResult().getType();
          if (!((inputType.isInteger(32) && outputType.isIndex()) ||
                (inputType.isIndex() && outputType.isInteger(32))))
            return cast.emitError(
                "vrc-pc index casts support only i32 and index");
          std::string source = valueSlots.lookup(cast.getOperand());
          std::string output = valueSlots.lookup(cast.getResult());
          if (source.empty() || output.empty())
            return cast.emitError("index cast has missing heap slots");
          emitCopy(cast.getLoc(), source, output);
          continue;
        }
        if (auto materialize =
                dyn_cast<udonhl::LiteralMaterializeOp>(operation)) {
          auto literal = dyn_cast<TypedAttr>(materialize.getLiteral());
          auto recipe =
              literal ? getHostLiteralI32Recipe(literal.getType(), literal)
                      : std::nullopt;
          std::string result = valueSlots.lookup(materialize.getResult());
          if (!recipe || result.empty())
            return materialize.emitError(
                "literal materialization has no mechanical lowering plan");

          llvm::StringMap<std::string> seedSlots;
          for (Attribute attribute : materialize.getSeedBindings()) {
            auto binding = cast<DictionaryAttr>(attribute);
            StringRef key = binding.getAs<StringAttr>("literal_key").getValue();
            auto slot = residentLiteralSlots.find(key.str());
            if (slot == residentLiteralSlots.end())
              return materialize.emitError()
                     << "resident seed " << key << " has no Udon heap slot";
            seedSlots.try_emplace(key, slot->second);
          }
          auto seedSlot = [&](unsigned value) -> std::string {
            Type i32 = builder.getI32Type();
            HostLiteralKey key =
                getHostLiteralKey(i32, builder.getIntegerAttr(i32, value));
            auto found = seedSlots.find(key.id);
            return found == seedSlots.end() ? std::string() : found->second;
          };

          StringRef shiftExtern;
          StringRef orExtern;
          for (Attribute attribute : materialize.getRequiredExterns()) {
            StringRef name = cast<StringAttr>(attribute).getValue();
            if (name.contains("__op_LeftShift__"))
              shiftExtern = name;
            else if (name.contains("__op_LogicalOr__"))
              orExtern = name;
          }
          auto integer = cast<IntegerAttr>(literal);
          uint32_t bits = static_cast<uint32_t>(
              integer.getValue().sextOrTrunc(32).getZExtValue());
          unsigned highestNibble = 0;
          for (unsigned nibble = 1; nibble < 8; ++nibble)
            if ((bits >> (nibble * 4)) & 15)
              highestNibble = nibble;
          unsigned first = (bits >> (highestNibble * 4)) & 15;
          std::string firstSlot = seedSlot(first);
          if (firstSlot.empty())
            return materialize.emitError("literal recipe seed is unavailable");
          emitCopy(materialize.getLoc(), firstSlot, result);
          for (unsigned nibble = highestNibble; nibble-- > 0;) {
            std::string four = seedSlot(4);
            if (four.empty() || shiftExtern.empty())
              return materialize.emitError(
                  "literal recipe shift inputs are unavailable");
            emitPush(materialize.getLoc(), result);
            emitPush(materialize.getLoc(), four);
            emitPush(materialize.getLoc(), result);
            emitExtern(materialize.getLoc(), shiftExtern);
            unsigned digit = (bits >> (nibble * 4)) & 15;
            if (!digit)
              continue;
            std::string digitSlot = seedSlot(digit);
            if (digitSlot.empty() || orExtern.empty())
              return materialize.emitError(
                  "literal recipe OR inputs are unavailable");
            emitPush(materialize.getLoc(), result);
            emitPush(materialize.getLoc(), digitSlot);
            emitPush(materialize.getLoc(), result);
            emitExtern(materialize.getLoc(), orExtern);
          }
          continue;
        }
        if (auto constant = dyn_cast<arith::ConstantOp>(operation)) {
          auto pooled = pooledConstants.find(constant.getOperation());
          if (pooled != pooledConstants.end()) {
            uint64_t poolIndex = constantPoolWordBase + pooled->second.index;
            std::string index;
            if (poolIndex < 16) {
              index = immutableSlot("SystemInt32", std::to_string(poolIndex));
            } else {
              constexpr StringLiteral indexScratch =
                  "__vrc_constant_bank_index";
              addSlot(indexScratch, "SystemInt32", "0", false);
              emitI32Literal(constant.getLoc(), poolIndex, indexScratch);
              index = indexScratch.str();
            }
            emitPush(constant.getLoc(), rawHeapSlot);
            emitPush(constant.getLoc(), index);
            emitPush(constant.getLoc(),
                     valueSlots.lookup(constant.getResult()));
            emitExtern(constant.getLoc(),
                       "SystemInt32Array.__Get__SystemInt32__SystemInt32");
          } else if (materializedConstants.contains(constant.getOperation())) {
            if (auto floating = dyn_cast<FloatAttr>(constant.getValue())) {
              constexpr StringLiteral bitsSlot = "__vrc_float_constant_bits";
              addSlot(bitsSlot, "SystemInt32", "0", false);
              emitI32Literal(
                  constant.getLoc(),
                  floating.getValue().bitcastToAPInt().getZExtValue(),
                  bitsSlot);
              emitPush(constant.getLoc(), bitsSlot);
              emitPush(constant.getLoc(),
                       valueSlots.lookup(constant.getResult()));
              emitExtern(constant.getLoc(),
                         "SystemBitConverter.__Int32BitsToSingle__SystemInt32__"
                         "SystemSingle");
            } else {
              auto integer = cast<IntegerAttr>(constant.getValue());
              if (constant.getType().isInteger(64))
                emitI64Constant(constant.getLoc(), integer.getValue(),
                                valueSlots.lookup(constant.getResult()));
              else
                emitI32Literal(constant.getLoc(),
                               integer.getValue().getZExtValue(),
                               valueSlots.lookup(constant.getResult()));
            }
          } else if (constant.getType().isInteger(1) &&
                     cast<IntegerAttr>(constant.getValue()).getInt()) {
            std::string one = valueSlots.lookup(constant.getResult()) + "_one";
            addSlot(one, "SystemInt32", "1", false);
            emitPush(constant.getLoc(), one);
            emitPush(constant.getLoc(), one);
            emitPush(constant.getLoc(),
                     valueSlots.lookup(constant.getResult()));
            emitExtern(constant.getLoc(),
                       "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                       "SystemBoolean");
          } else if (constant.getType().isInteger(64)) {
            auto integer = cast<IntegerAttr>(constant.getValue());
            emitI64Constant(constant.getLoc(), integer.getValue(),
                            valueSlots.lookup(constant.getResult()));
          }
          continue;
        }
        if (auto descriptor =
                dyn_cast<::vrc::vrc::DispatchDescCreateOp>(operation)) {
          auto found = descriptorSlots.find(descriptor.getOperation());
          if (found == descriptorSlots.end() ||
              found->second.size() != descriptor.getScalars().size())
            return descriptor.emitError(
                "dispatch descriptor has no scalar snapshot slots");
          bool direct = dispatchReadsScalarsDirectly(descriptor);
          for (auto [scalar, snapshot] :
               llvm::zip(descriptor.getScalars(), found->second)) {
            std::string source = valueSlots.lookup(scalar);
            if (source.empty())
              return descriptor.emitError(
                  "dispatch scalar has no allocated Udon heap slot");
            if (direct)
              snapshot = source;
            else
              emitCopy(descriptor.getLoc(), source, snapshot);
          }
          continue;
        }
        if (auto allocation = dyn_cast<::vrc::vrc::BufferAllocOp>(operation)) {
          std::string logicalId = valueSlots.lookup(allocation.getLogicalId());
          std::string token = valueSlots.lookup(allocation.getBuffer());
          std::string status = valueSlots.lookup(allocation.getStatus());
          if (logicalId.empty() || token.empty() || status.empty())
            return allocation.emitError(
                "Unity buffer allocation has missing handle slots");
          if (auto id = allocation->getAttrOfType<IntegerAttr>(
                  "vrc.unity_buffer_id")) {
            auto entry = llvm::find_if(unityBufferPool, [&](const auto &item) {
              return item.id == id.getInt();
            });
            if (entry == unityBufferPool.end())
              return allocation.emitError(
                  "Unity buffer allocation references a missing pool id");
            emitCopy(
                allocation.getLoc(),
                immutableSlot("SystemInt32", std::to_string(entry->index + 1)),
                token);
          } else {
            emitUnityBufferToken(allocation.getLoc(), logicalId, token);
          }
          emitCopy(allocation.getLoc(), immutableSlot("SystemInt32", "0"),
                   status);
          continue;
        }
        if (auto staticBuffer =
                dyn_cast<::vrc::vrc::StaticBufferOp>(operation)) {
          std::string token = valueSlots.lookup(staticBuffer.getBuffer());
          if (token.empty())
            return staticBuffer.emitError(
                "static tensor buffer has no allocated token slot");
          // Physical buffer tokens cross the C runtime as plain i32 values.
          // Keep immutable artifact resources disjoint from the positive
          // RenderTexture-pool ids so their origin survives that round trip.
          // Resource zero therefore becomes -1, resource one becomes -2, and
          // so on. selectUnityReadableBuffer decodes the tagged value when a
          // dispatch can no longer recover the defining StaticBufferOp.
          uint32_t tagged = static_cast<uint32_t>(
              -static_cast<int64_t>(staticBuffer.getResourceId()) - 1);
          emitI32Literal(staticBuffer.getLoc(), tagged, token);
          continue;
        }
        if (auto assignedBuffer =
                dyn_cast<::vrc::vrc::AssignedBufferOp>(operation)) {
          std::string token = valueSlots.lookup(assignedBuffer.getBuffer());
          auto heapSlot =
              assignedBuffer->getAttrOfType<StringAttr>("vrc.unity_heap_slot");
          if (token.empty())
            return assignedBuffer.emitError(
                "assigned buffer has no allocated token slot");
          auto entry = llvm::find_if(unityBufferPool, [&](const auto &item) {
            return item.id == assignedBuffer.getTextureId() && heapSlot &&
                   StringRef(item.heapSlot) == heapSlot.getValue();
          });
          if (entry == unityBufferPool.end() ||
              entry->logicalBytes != assignedBuffer.getCapacityBytes())
            return assignedBuffer.emitError(
                "assigned buffer does not match the Unity buffer pool");
          emitCopy(
              assignedBuffer.getLoc(),
              immutableSlot("SystemInt32", std::to_string(entry->index + 1)),
              token);
          continue;
        }
        if (auto release = dyn_cast<::vrc::vrc::BufferReleaseOp>(operation)) {
          // Unity buffers belong to the fixed physical pool. The C runtime
          // has already released its logical cl_mem reference, so retain the
          // RenderTexture backing. Explicitly materialize success because an
          // SSA result may reuse a non-zero slot left by an earlier value.
          std::string status = valueSlots.lookup(release.getStatus());
          if (status.empty())
            return release.emitError(
                "Unity buffer release has no allocated status slot");
          emitCopy(release.getLoc(), immutableSlot("SystemInt32", "0"), status);
          continue;
        }
        if (auto transfer = dyn_cast<runtime::BufferUploadOp>(operation)) {
          std::string buffer = valueSlots.lookup(transfer.getDestination());
          std::string offset =
              valueSlots.lookup(transfer.getDestinationOffset());
          std::string size = valueSlots.lookup(transfer.getByteSize());
          std::string pointer = valueSlots.lookup(transfer.getHostPointer());
          std::string event = valueSlots.lookup(transfer.getEvent());
          if (buffer.empty() || offset.empty() || size.empty() ||
              pointer.empty() || event.empty())
            return transfer.emitError(
                "Unity buffer upload has missing command slots");
          std::string kind = prefix + "upload_command";
          addSlot(kind, "SystemInt32", "1", false);
          // With a transfer material a small word-aligned upload is written
          // in place by a word-fill Blit whose pattern is the whole upload:
          // it completes at issue and neither publishes a binding command
          // nor reads back the surface. Anything else keeps the command.
          Operation *patched = nullptr;
          auto materialSlot = transfer->getAttrOfType<StringAttr>(
              "vrc.unity_copy_material_slot");
          if (materialSlot && !materialSlot.getValue().empty()) {
            SmallVector<Operation *> command = emitWordPatchGuard(
                transfer.getLoc(), buffer, offset, size, pointer);
            std::string destination = selectUnityBuffer(
                transfer.getLoc(), buffer,
                prefix + "upload_patch_" + std::to_string(valueIndex++));
            if (destination.empty())
              return transfer.emitError(
                  "Unity upload patch has no physical buffer pool");
            addSlot(materialSlot.getValue(), "UnityEngineMaterial", "null",
                    true);
            emitWordFillBlit(transfer.getLoc(), materialSlot.getValue(),
                             destination, offset, size, pointer, size);
            emitIssuedDeviceWork(transfer);
            addSlot("__udoncl_completed_event", "SystemInt32", "0", false);
            emitCopy(transfer.getLoc(), "__udoncl_completed_event", event);
            patched = emitJump(transfer.getLoc(), 0);
            for (Operation *jump : command)
              jump->setAttr("target", builder.getI64IntegerAttr(
                                          static_cast<int64_t>(address)));
          }
          emitGuardedTransferCommand(transfer.getLoc(), kind, buffer, offset,
                                     size, pointer, event);
          if (patched)
            patched->setAttr("target", builder.getI64IntegerAttr(
                                           static_cast<int64_t>(address)));
          continue;
        }
        if (auto transfer = dyn_cast<runtime::BufferReadbackOp>(operation)) {
          std::string buffer = valueSlots.lookup(transfer.getSource());
          std::string offset = valueSlots.lookup(transfer.getSourceOffset());
          std::string size = valueSlots.lookup(transfer.getByteSize());
          std::string pointer = valueSlots.lookup(transfer.getHostPointer());
          std::string event = valueSlots.lookup(transfer.getEvent());
          if (buffer.empty() || offset.empty() || size.empty() ||
              pointer.empty() || event.empty())
            return transfer.emitError(
                "Unity buffer readback has missing command slots");
          std::string kind = prefix + "readback_command";
          addSlot(kind, "SystemInt32", "2", false);
          emitGuardedTransferCommand(transfer.getLoc(), kind, buffer, offset,
                                     size, pointer, event);
          continue;
        }
        if (auto await = dyn_cast<runtime::AwaitOp>(operation)) {
          auto state = awaitStates.find(await.getOperation());
          auto resumeJump = awaitResumeJumps.find(await.getOperation());
          std::string status = valueSlots.lookup(await.getStatus());
          if (state == awaitStates.end() ||
              resumeJump == awaitResumeJumps.end() || status.empty())
            return await.emitError("await has no static resume state");
          std::string stateSlot = prefix + "await_state_value";
          emitI32Literal(await.getLoc(), static_cast<uint32_t>(state->second),
                         stateSlot);
          emitCopy(await.getLoc(), stateSlot, asyncResumeStateSlot);
          emitJump(await.getLoc(), 0xfffffffcLL);
          resumeJump->second->setAttr(
              "target",
              builder.getI64IntegerAttr(static_cast<int64_t>(address)));
          emitCopy(await.getLoc(), asyncCompletionStatusSlot, status);
          continue;
        }
        if (auto status = dyn_cast<runtime::EventStatusOp>(operation)) {
          std::string result = valueSlots.lookup(status.getStatus());
          if (result.empty())
            return status.emitError("event status has no result slot");
          emitCopy(status.getLoc(), asyncCompletionStatusSlot, result);
          continue;
        }
        if (auto frame = dyn_cast<host::FrameCreateOp>(operation)) {
          std::string execution = valueSlots.lookup(frame.getExecutionId());
          std::string handle = valueSlots.lookup(frame.getFrame());
          if (execution.empty() || handle.empty())
            return frame.emitError(
                "continuation frame has no allocated execution-id slots");
          emitCopy(frame.getLoc(), execution, handle);
          continue;
        }
        if (auto store = dyn_cast<host::FrameStoreOp>(operation)) {
          auto frame = store.getFrame().getDefiningOp<host::FrameCreateOp>();
          auto found =
              frame ? frameSlots.find(frame.getOperation()) : frameSlots.end();
          std::string value = valueSlots.lookup(store.getValue());
          if (found == frameSlots.end() || store.getSlot() < 0 ||
              static_cast<size_t>(store.getSlot()) >= found->second.size() ||
              value.empty())
            return store.emitError(
                "continuation store requires a direct static frame slot");
          emitCopy(store.getLoc(), value, found->second[store.getSlot()]);
          continue;
        }
        if (auto load = dyn_cast<host::FrameLoadOp>(operation)) {
          auto frame = load.getFrame().getDefiningOp<host::FrameCreateOp>();
          auto found =
              frame ? frameSlots.find(frame.getOperation()) : frameSlots.end();
          std::string result = valueSlots.lookup(load.getValue());
          if (found == frameSlots.end() || load.getSlot() < 0 ||
              static_cast<size_t>(load.getSlot()) >= found->second.size() ||
              result.empty())
            return load.emitError(
                "continuation load requires a direct static frame slot");
          emitCopy(load.getLoc(), found->second[load.getSlot()], result);
          continue;
        }
        if (auto dispatch = dyn_cast<host::ResumeDispatchOp>(operation)) {
          std::string state = valueSlots.lookup(dispatch.getState());
          if (state.empty())
            return dispatch.emitError(
                "continuation resume state has no allocated Udon heap slot");
          for (auto [index, destination] :
               llvm::enumerate(dispatch.getDestinations())) {
            int32_t resumeState = dispatch.getRegisteredStates()[index];
            std::string constant =
                prefix + "resume_" + std::to_string(resumeState);
            std::string matches =
                prefix + "resume_match_" + std::to_string(index);
            addSlot(constant, "SystemInt32", std::to_string(resumeState),
                    false);
            addSlot(matches, "SystemBoolean", "null", false);
            emitPush(dispatch.getLoc(), state);
            emitPush(dispatch.getLoc(), constant);
            emitPush(dispatch.getLoc(), matches);
            emitExtern(dispatch.getLoc(),
                       "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                       "SystemBoolean");
            emitPush(dispatch.getLoc(), matches);
            Operation *next = create(
                dispatch.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            jumpTo(dispatch.getLoc(), destination);
            next->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          }
          emitJump(dispatch.getLoc(), 0xfffffffcLL);
          continue;
        }
        if (auto suspend = dyn_cast<host::SuspendOp>(operation)) {
          host::ResumeDispatchOp owner;
          function.walk([&](host::ResumeDispatchOp candidate) {
            if (llvm::is_contained(candidate.getRegisteredStates(),
                                   suspend.getResumeState()))
              owner = candidate;
          });
          std::string state =
              owner ? valueSlots.lookup(owner.getState()) : std::string();
          if (state.empty())
            return suspend.emitError(
                "suspend has no static resume-state heap slot");
          std::string constant =
              prefix + "resume_" + std::to_string(suspend.getResumeState());
          addSlot(constant, "SystemInt32",
                  std::to_string(suspend.getResumeState()), false);
          emitCopy(suspend.getLoc(), constant, state);
          emitJump(suspend.getLoc(), 0xfffffffcLL);
          continue;
        }
        if (auto dispatch = dyn_cast<::vrc::vrc::DispatchOp>(operation)) {
          if (dispatch->hasAttr("vrc.opencl_in_place"))
            return dispatch.emitError(
                "in-place OpenCL dispatch was not staged");
          auto descriptor =
              dispatch.getDesc()
                  .getDefiningOp<::vrc::vrc::DispatchDescCreateOp>();
          auto materialSlot = dispatch->getAttrOfType<StringAttr>(
              "vrc.unity_dispatch_material_slot");
          auto outputIndex = dispatch->getAttrOfType<IntegerAttr>(
              "vrc.unity_output_resource_index");
          auto resourceHeapSlots = dispatch->getAttrOfType<ArrayAttr>(
              "vrc.unity_resource_heap_slots");
          int64_t output = outputIndex ? outputIndex.getInt() : 0;
          std::string destinationToken =
              output >= 0 && size_t(output) < dispatch.getResources().size()
                  ? valueSlots.lookup(dispatch.getResources()[output])
                  : std::string();
          std::string event = valueSlots.lookup(dispatch.getEvent());
          if (!descriptor || !materialSlot || materialSlot.getValue().empty() ||
              destinationToken.empty() || event.empty())
            return dispatch.emitError(
                "Unity dispatch requires a bound output, a copied scalar "
                "descriptor, an event and a kernel material slot");
          llvm::StringMap<std::string> loadedMutableBuffers;
          auto loadBoundMutableBuffer = [&](StringRef heapSlot,
                                            StringRef loadPrefix) {
            auto existing = loadedMutableBuffers.find(heapSlot);
            if (existing != loadedMutableBuffers.end())
              return existing->second;
            std::string loaded = loadUnityBufferFromHeapSlot(
                dispatch.getLoc(), heapSlot, loadPrefix);
            if (!loaded.empty())
              loadedMutableBuffers.try_emplace(heapSlot, loaded);
            return loaded;
          };
          auto physicalBuffer = [&](size_t index, StringRef token,
                                    StringRef dynamicPrefix) {
            if (resourceHeapSlots && index < resourceHeapSlots.size())
              if (auto slot = dyn_cast<StringAttr>(resourceHeapSlots[index]);
                  slot && !slot.getValue().empty())
                return loadBoundMutableBuffer(slot.getValue(), dynamicPrefix);
            return selectUnityBuffer(dispatch.getLoc(), token, dynamicPrefix);
          };
          llvm::DenseMap<size_t, Value> explicitStaticResourceIndices;
          auto exposureVersion = module->getAttrOfType<IntegerAttr>(
              "vrc.host_backend_literal_use_version");
          auto staticPositions = dispatch.getStaticResourcePositionsAttr();
          bool hasExplicitStaticIndices =
              !dispatch.getStaticResourceIndices().empty() || staticPositions;
          if (hasExplicitStaticIndices) {
            if (!exposureVersion || exposureVersion.getInt() != 1)
              return dispatch.emitError(
                  "explicit static-resource indices require Host backend "
                  "literal exposure version 1");
            if (!staticPositions ||
                staticPositions.size() !=
                    dispatch.getStaticResourceIndices().size())
              return dispatch.emitError(
                  "incomplete static-resource index coverage");
            for (auto [segmentIndex, position] :
                 llvm::enumerate(staticPositions.asArrayRef())) {
              if (position < 0 ||
                  size_t(position) >= dispatch.getResources().size())
                return dispatch.emitError(
                    "static-resource index position is out of range");
              size_t resourceIndex = static_cast<size_t>(position);
              auto expected = staticResourceId(dispatch, resourceIndex);
              if (!expected)
                return dispatch.emitError(
                    "static-resource index references a non-static resource");
              Value value = dispatch.getStaticResourceIndices()[segmentIndex];
              IntegerAttr literal;
              if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
                auto role = constant->getAttrOfType<StringAttr>(
                    "vrc.host_literal_role");
                auto generatedVersion = constant->getAttrOfType<IntegerAttr>(
                    "vrc.host_literal_generated_version");
                if (!value.getType().isInteger(32) || !role ||
                    role.getValue() != "static_resource_index" ||
                    !generatedVersion || generatedVersion.getInt() != 1 ||
                    !value.hasOneUse() ||
                    *value.user_begin() != dispatch.getOperation())
                  return dispatch.emitError(
                      "static-resource index is not a generated Host backend "
                      "literal");
                literal = dyn_cast<IntegerAttr>(constant.getValue());
              } else if (auto materialize = value.getDefiningOp<
                                            udonhl::LiteralMaterializeOp>()) {
                if (!value.getType().isInteger(32) ||
                    materialize.getGeneratedVersion() != 1)
                  return dispatch.emitError(
                      "static-resource index has an invalid materialization "
                      "schema");
                literal = dyn_cast<IntegerAttr>(materialize.getLiteral());
              } else {
                return dispatch.emitError(
                    "static-resource index is not a generated Host backend "
                    "literal");
              }
              if (!literal || literal.getInt() != *expected)
                return dispatch.emitError(
                    "static-resource index literal disagrees with resource "
                    "identity");
              auto compatibility =
                  compatibilityStaticResourceId(dispatch, resourceIndex);
              auto traced = tracedStaticResourceId(
                  dispatch.getResources()[resourceIndex]);
              if (compatibility && traced && *compatibility != *traced)
                return dispatch.emitError(
                    "static-resource compatibility identity disagrees with "
                    "resource provenance");
              if (!explicitStaticResourceIndices
                       .try_emplace(resourceIndex, value)
                       .second)
                return dispatch.emitError(
                    "duplicate static-resource index position");
            }
          } else if (exposureVersion && exposureVersion.getInt() != 1) {
            return dispatch.emitError(
                "unsupported Host backend literal exposure version");
          }
          if (exposureVersion && exposureVersion.getInt() == 1)
            for (auto [resourceIndex, resource] :
                 llvm::enumerate(dispatch.getResources()))
              if (staticResourceId(dispatch, resourceIndex) &&
                  !explicitStaticResourceIndices.contains(resourceIndex))
                return dispatch.emitError(
                    "incomplete static-resource index coverage");
          if (output >= 0 && size_t(output) < dispatch.getResources().size() &&
              staticResourceId(dispatch, static_cast<size_t>(output)))
            return dispatch.emitError(
                "immutable static tensor cannot be a dispatch output");
          SmallVector<Operation *> runtimeAliasExitJumps;
          auto runtimeValidation = module->getAttrOfType<BoolAttr>(
              "vrc.runtime_validation.read_write_alias");
          if (runtimeValidation && runtimeValidation.getValue()) {
            for (auto [resourceIndex, accessValue] :
                 llvm::enumerate(dispatch.getResourceAccesses())) {
              auto access = dyn_cast<StringAttr>(accessValue);
              if (!access || access.getValue() != "read")
                continue;
              Value resource = dispatch.getResources()[resourceIndex];
              if (staticResourceId(dispatch, resourceIndex))
                continue;
              std::string sourceToken = valueSlots.lookup(resource);
              if (sourceToken.empty())
                return dispatch.emitError(
                    "runtime alias validation requires a resource token");
              std::string matches = prefix + "dispatch_alias_match_" +
                                    std::to_string(valueIndex++);
              addSlot(matches, "SystemBoolean", "null", false);
              emitPush(dispatch.getLoc(), sourceToken);
              emitPush(dispatch.getLoc(), destinationToken);
              emitPush(dispatch.getLoc(), matches);
              emitExtern(dispatch.getLoc(),
                         "SystemInt32.__op_Equality__SystemInt32_"
                         "SystemInt32__SystemBoolean");
              emitPush(dispatch.getLoc(), matches);
              Operation *next = create(
                  dispatch.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                  {builder.getNamedAttr("target",
                                        builder.getI64IntegerAttr(0))});
              address += 8;
              emitCopy(dispatch.getLoc(), immutableSlot("SystemInt32", "-59"),
                       event);
              runtimeAliasExitJumps.push_back(emitJump(dispatch.getLoc(), 0));
              next->setAttr("target", builder.getI64IntegerAttr(
                                          static_cast<int64_t>(address)));
            }
          }
          addSlot(materialSlot.getValue(), "UnityEngineMaterial", "null", true);
          auto snapshots = descriptorSlots.find(descriptor.getOperation());
          if (snapshots == descriptorSlots.end())
            return dispatch.emitError(
                "Unity dispatch descriptor has no scalar snapshots");
          Location location = dispatch.getLoc();
          StringRef material = materialSlot.getValue();
          const DispatchMaterialPlan *plan = nullptr;
          if (auto found = materialPlans.find(material);
              found != materialPlans.end())
            plan = &found->second;
          auto modeOf = [&](size_t argumentIndex) {
            return plan && argumentIndex < plan->arguments.size()
                       ? plan->arguments[argumentIndex]
                       : MaterialBindMode::Always;
          };
          MaterialBindMode targetMode =
              plan ? plan->target : MaterialBindMode::Always;
          std::string kernelPrefix =
              prefix + "dispatch_" + std::to_string(dispatch.getKernelId());

          // The kernel arguments bound to material properties, with the slot
          // holding each value: a buffer token or a scalar.
          struct ArgumentBinding {
            size_t argumentIndex;
            StringRef kind;
            size_t resourceIndex;
            std::string value;
          };
          SmallVector<ArgumentBinding> arguments;
          {
            unsigned scalarIndex = 0, bufferIndex = 0;
            for (auto [argumentIndex, kindValue] :
                 llvm::enumerate(dispatch.getArgumentKinds())) {
              auto kind = dyn_cast<StringAttr>(kindValue);
              if (!kind)
                return dispatch.emitError("invalid dispatch argument kind");
              if (kind.getValue() == "buffer") {
                if (bufferIndex >= dispatch.getResources().size())
                  return dispatch.emitError(
                      "dispatch buffer descriptor is incomplete");
                size_t resourceIndex = bufferIndex++;
                std::string token =
                    valueSlots.lookup(dispatch.getResources()[resourceIndex]);
                if (token.empty())
                  return dispatch.emitError(
                      "dispatch buffer has no allocated Udon heap slot");
                if (resourceIndex == size_t(output))
                  continue;
                arguments.push_back(
                    {argumentIndex, kind.getValue(), resourceIndex, token});
                continue;
              }
              if (scalarIndex >= snapshots->second.size())
                return dispatch.emitError("dispatch descriptor is incomplete");
              std::string scalar = snapshots->second[scalarIndex++];
              if (scalar.empty())
                return dispatch.emitError(
                    "dispatch scalar has no allocated Udon heap slot");
              arguments.push_back({argumentIndex, kind.getValue(), 0, scalar});
            }
          }

          // Sets the material property of one argument.
          auto bindArgument =
              [&](const ArgumentBinding &argument) -> LogicalResult {
            size_t argumentIndex = argument.argumentIndex;
            std::string inputPrefix =
                kernelPrefix + "_input_" + std::to_string(argumentIndex);
            if (argument.kind == "buffer") {
              size_t resourceIndex = argument.resourceIndex;
              std::string texture;
              if (auto id = staticResourceId(dispatch, resourceIndex)) {
                std::string loaded =
                    kernelPrefix + "_static_" + std::to_string(argumentIndex);
                addSlot(loaded, "UnityEngineTexture2D", "null", false);
                emitPush(location, "__udoncl_static_tensors");
                auto explicitIndex =
                    explicitStaticResourceIndices.find(resourceIndex);
                if (explicitIndex != explicitStaticResourceIndices.end()) {
                  std::string indexSlot =
                      valueSlots.lookup(explicitIndex->second);
                  if (indexSlot.empty())
                    return dispatch.emitError(
                        "static-resource index operand has no allocated Udon "
                        "heap slot");
                  emitPush(location, indexSlot);
                } else {
                  emitPush(location,
                           immutableSlot("SystemInt32", std::to_string(*id)));
                }
                emitPush(location, loaded);
                emitExtern(location,
                           "UnityEngineTexture2DArray.__Get__SystemInt32__"
                           "UnityEngineTexture2D");
                texture = loaded;
              } else if (StringRef slot =
                             resourceHeapSlot(dispatch, resourceIndex);
                         !slot.empty()) {
                texture = loadBoundMutableBuffer(slot, inputPrefix);
              } else {
                texture = selectUnityReadableBuffer(location, argument.value,
                                                    inputPrefix);
              }
              if (texture.empty())
                return dispatch.emitError(
                    "Unity dispatch has no physical pool");
              std::string propertySlot =
                  "__udoncl_material_input_" + std::to_string(argumentIndex);
              addSlot(propertySlot, "SystemString",
                      argumentIndex == 0
                          ? "\"_VRC_Input\""
                          : "\"_VRC_Input" + std::to_string(argumentIndex) +
                                "\"",
                      false);
              emitPush(location, material);
              emitPush(location, propertySlot);
              emitPush(location, texture);
              emitExtern(location,
                         "UnityEngineMaterial.__SetTexture__SystemString_"
                         "UnityEngineTexture__SystemVoid");
              return success();
            }
            std::string propertySlot =
                "__udoncl_material_arg_" + std::to_string(argumentIndex);
            addSlot(propertySlot, "SystemString",
                    "\"_VRC_Arg" + std::to_string(argumentIndex) + "\"", false);
            emitPush(location, material);
            emitPush(location, propertySlot);
            emitPush(location, argument.value);
            emitExtern(location,
                       argument.kind == "f32"
                           ? "UnityEngineMaterial.__SetFloat__SystemString_"
                             "SystemSingle__SystemVoid"
                           : "UnityEngineMaterial.__SetInteger__SystemString_"
                             "SystemInt32__SystemVoid");
            return success();
          };

          // The render target: resolved by this dispatch, or kept by the
          // material in its target slot.
          auto resolveTarget = [&]() {
            return physicalBuffer(static_cast<size_t>(output), destinationToken,
                                  kernelPrefix + "_output");
          };
          std::string destination, targetToken;
          if (targetMode == MaterialBindMode::Always) {
            destination = resolveTarget();
            if (destination.empty())
              return dispatch.emitError("Unity dispatch has no physical pool");
          } else {
            destination = materialStateSlot(material, "target");
            addSlot(destination, "UnityEngineRenderTexture", "null", false);
            if (targetMode == MaterialBindMode::Cached) {
              targetToken = materialStateSlot(material, "target_token");
              addSlot(targetToken, "SystemInt32", "0", false);
            }
          }
          auto storeTarget = [&]() -> LogicalResult {
            std::string resolved = resolveTarget();
            if (resolved.empty())
              return dispatch.emitError("Unity dispatch has no physical pool");
            emitCopy(location, resolved, destination);
            return success();
          };
          auto cacheSlot = [&](size_t argumentIndex) {
            std::string cache = materialStateSlot(
                material, "arg_" + std::to_string(argumentIndex));
            addSlot(cache, "SystemInt32", "0", false);
            return cache;
          };
          // Runs `update` and remembers `value` in `cache` only when the
          // material holds a different value.
          auto updateIfChanged =
              [&](StringRef value, StringRef cache,
                  llvm::function_ref<LogicalResult()> update) -> LogicalResult {
            constexpr StringLiteral changed = "__udoncl_material_value_changed";
            addSlot(changed, "SystemBoolean", "null", false);
            emitPush(location, value);
            emitPush(location, cache);
            emitPush(location, changed);
            emitExtern(location, "SystemInt32.__op_Inequality__SystemInt32_"
                                 "SystemInt32__SystemBoolean");
            emitPush(location, changed);
            Operation *unchanged = create(
                location, vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            if (failed(update()))
              return failure();
            emitCopy(location, value, cache);
            unchanged->setAttr("target", builder.getI64IntegerAttr(
                                             static_cast<int64_t>(address)));
            return success();
          };

          if (plan) {
            // The material keeps its properties between Blits. The first
            // dispatch through it binds everything the plan keeps; every
            // later one only rebinds the remembered values that changed.
            std::string bound = boundMaterialSlot(material);
            addSlot(bound, "SystemBoolean", "null", false);
            emitPush(location, bound);
            Operation *first = create(
                location, vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            // Heap-slot loads are not shared across the two paths.
            loadedMutableBuffers.clear();
            for (const ArgumentBinding &argument : arguments)
              if (modeOf(argument.argumentIndex) == MaterialBindMode::Cached &&
                  failed(updateIfChanged(
                      argument.value, cacheSlot(argument.argumentIndex),
                      [&] { return bindArgument(argument); })))
                return failure();
            if (targetMode == MaterialBindMode::Cached &&
                failed(updateIfChanged(destinationToken, targetToken,
                                       storeTarget)))
              return failure();
            Operation *join = emitJump(location, 0);
            first->setAttr("target", builder.getI64IntegerAttr(
                                         static_cast<int64_t>(address)));
            loadedMutableBuffers.clear();
            if (targetMode != MaterialBindMode::Always) {
              if (failed(storeTarget()))
                return failure();
              if (targetMode == MaterialBindMode::Cached)
                emitCopy(location, destinationToken, targetToken);
            }
            for (const ArgumentBinding &argument : arguments) {
              MaterialBindMode mode = modeOf(argument.argumentIndex);
              if (mode == MaterialBindMode::Always)
                continue;
              if (failed(bindArgument(argument)))
                return failure();
              if (mode == MaterialBindMode::Cached)
                emitCopy(location, argument.value,
                         cacheSlot(argument.argumentIndex));
            }
            std::string one = immutableSlot("SystemInt32", "1");
            emitPush(location, one);
            emitPush(location, one);
            emitPush(location, bound);
            emitExtern(location,
                       "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                       "SystemBoolean");
            join->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
            loadedMutableBuffers.clear();
          }
          for (const ArgumentBinding &argument : arguments)
            if (modeOf(argument.argumentIndex) == MaterialBindMode::Always &&
                failed(bindArgument(argument)))
              return failure();
          addSlot("__udoncl_null_texture", "UnityEngineTexture", "null", false);
          emitPush(dispatch.getLoc(), "__udoncl_null_texture");
          emitPush(dispatch.getLoc(), destination);
          emitPush(dispatch.getLoc(), materialSlot.getValue());
          emitExtern(
              dispatch.getLoc(),
              "VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_"
              "UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid");
          emitIssuedDeviceWork(dispatch);
          if (auto site = dispatch->getAttrOfType<IntegerAttr>(
                  "vrc.unity_dispatch_capture_site"))
            emitDispatchCapture(location, destination, site.getInt());
          addSlot("__udoncl_completed_event", "SystemInt32", "0", false);
          emitCopy(dispatch.getLoc(), "__udoncl_completed_event", event);
          for (Operation *jump : runtimeAliasExitJumps)
            jump->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          continue;
        }
        if (auto copy = dyn_cast<::vrc::vrc::BufferCopyOp>(operation)) {
          auto materialSlot =
              copy->getAttrOfType<StringAttr>("vrc.unity_copy_material_slot");
          auto sourceHeapSlot = copy->getAttrOfType<StringAttr>(
              "vrc.unity_copy_source_heap_slot");
          auto destinationHeapSlot = copy->getAttrOfType<StringAttr>(
              "vrc.unity_copy_destination_heap_slot");
          std::string sourceToken = valueSlots.lookup(copy.getSource());
          std::string destinationToken =
              valueSlots.lookup(copy.getDestination());
          bool hasSourceHeapSlot =
              sourceHeapSlot && !sourceHeapSlot.getValue().empty();
          bool hasDestinationHeapSlot =
              destinationHeapSlot && !destinationHeapSlot.getValue().empty();
          // A word-range copy rewrites only the destination words through
          // the transfer material; its buffers may be bound at run time.
          bool wordRange = copy->hasAttr("vrc.unity_copy_word_range");
          if (!materialSlot || materialSlot.getValue().empty() ||
              (!wordRange && hasSourceHeapSlot != hasDestinationHeapSlot) ||
              (!hasSourceHeapSlot && sourceToken.empty()) ||
              (!hasDestinationHeapSlot && destinationToken.empty()))
            return copy.emitError(
                "Unity buffer copy requires distinct bound buffers and a copy "
                "material slot");
          std::string sourcePrefix =
              prefix + "copy_source_" + std::to_string(valueIndex++);
          std::string destinationPrefix =
              prefix + "copy_destination_" + std::to_string(valueIndex++);
          std::string source =
              hasSourceHeapSlot
                  ? loadUnityBufferFromHeapSlot(
                        copy.getLoc(), sourceHeapSlot.getValue(), sourcePrefix)
                  : selectUnityReadableBuffer(copy.getLoc(), sourceToken,
                                              sourcePrefix);
          std::string destination =
              hasDestinationHeapSlot
                  ? loadUnityBufferFromHeapSlot(copy.getLoc(),
                                                destinationHeapSlot.getValue(),
                                                destinationPrefix)
                  : selectUnityBuffer(copy.getLoc(), destinationToken,
                                      destinationPrefix);
          if (source.empty() || destination.empty())
            return copy.emitError("Unity copy has no physical buffer pool");
          addSlot(materialSlot.getValue(), "UnityEngineMaterial", "null", true);
          if (wordRange) {
            std::string sourceOffset =
                valueSlots.lookup(copy.getSourceOffset());
            std::string destinationOffset =
                valueSlots.lookup(copy.getDestinationOffset());
            std::string size = valueSlots.lookup(copy.getByteSize());
            if (sourceOffset.empty() || destinationOffset.empty() ||
                size.empty())
              return copy.emitError(
                  "Unity buffer range copy has missing operand slots");
            emitWordRangeCopyBlit(copy.getLoc(), materialSlot.getValue(),
                                  source, destination, sourceOffset,
                                  destinationOffset, size);
          } else {
            emitTransferBlit(copy.getLoc(), source, destination,
                             materialSlot.getValue());
          }
          emitIssuedDeviceWork(copy);
          std::string event = valueSlots.lookup(copy.getEvent());
          if (event.empty())
            return copy.emitError("Unity buffer copy has no event slot");
          addSlot("__udoncl_completed_event", "SystemInt32", "0", false);
          emitCopy(copy.getLoc(), "__udoncl_completed_event", event);
          continue;
        }
        if (auto fill = dyn_cast<::vrc::vrc::BufferFillOp>(operation)) {
          auto materialSlot =
              fill->getAttrOfType<StringAttr>("vrc.unity_copy_material_slot");
          auto destinationHeapSlot = fill->getAttrOfType<StringAttr>(
              "vrc.unity_fill_destination_heap_slot");
          std::string token = valueSlots.lookup(fill.getDestination());
          std::string offset = valueSlots.lookup(fill.getDestinationOffset());
          std::string size = valueSlots.lookup(fill.getByteSize());
          std::string pointer = valueSlots.lookup(fill.getHostPointer());
          std::string pattern = valueSlots.lookup(fill.getPatternSize());
          std::string event = valueSlots.lookup(fill.getEvent());
          if (!materialSlot || materialSlot.getValue().empty() ||
              offset.empty() || size.empty() || pointer.empty() ||
              pattern.empty() || event.empty() ||
              (token.empty() && !destinationHeapSlot))
            return fill.emitError(
                "Unity buffer fill requires a transfer material slot, a bound "
                "destination and operand slots");
          std::string fillPrefix =
              prefix + "fill_destination_" + std::to_string(valueIndex++);
          std::string destination =
              destinationHeapSlot && !destinationHeapSlot.getValue().empty()
                  ? loadUnityBufferFromHeapSlot(fill.getLoc(),
                                                destinationHeapSlot.getValue(),
                                                fillPrefix)
                  : selectUnityBuffer(fill.getLoc(), token, fillPrefix);
          if (destination.empty())
            return fill.emitError("Unity fill has no physical buffer pool");
          addSlot(materialSlot.getValue(), "UnityEngineMaterial", "null", true);
          std::optional<int64_t> patternBytes;
          if (auto constant =
                  fill.getPatternSize().getDefiningOp<arith::ConstantIntOp>())
            patternBytes = constant.value();
          else if (auto literal =
                       fill.getPatternSize()
                           .getDefiningOp<udonhl::LiteralMaterializeOp>())
            if (auto integer = dyn_cast<IntegerAttr>(literal.getLiteral()))
              patternBytes = integer.getInt();
          if (patternBytes && (*patternBytes < 4 || *patternBytes % 4 ||
                               *patternBytes > kTransferPatchBytes))
            return fill.emitError("Unity fill pattern must be 1 to ")
                   << kTransferPatternWords << " words";
          emitWordFillBlit(fill.getLoc(), materialSlot.getValue(), destination,
                           offset, size, pointer, pattern,
                           patternBytes ? std::optional<int>(*patternBytes / 4)
                                        : std::nullopt);
          emitIssuedDeviceWork(fill);
          addSlot("__udoncl_completed_event", "SystemInt32", "0", false);
          emitCopy(fill.getLoc(), "__udoncl_completed_event", event);
          continue;
        }
        if (auto call = dyn_cast<host::ExternCallOp>(operation)) {
          SmallVector<Value> pushed(call.getArgs());
          llvm::append_range(pushed, call.getResults());
          for (Value value : pushed) {
            std::string slot = valueSlots.lookup(value);
            if (slot.empty())
              return call.emitError("extern call has a value without an "
                                    "allocated Udon heap slot");
            emitPush(call.getLoc(), slot);
          }
          emitExtern(call.getLoc(), call.getSignature());
          continue;
        }
        if (auto length = dyn_cast<host::StringLengthOp>(operation)) {
          emitPush(length.getLoc(), valueSlots.lookup(length.getString()));
          emitPush(length.getLoc(), valueSlots.lookup(length.getResult()));
          emitExtern(length.getLoc(), "SystemString.__get_Length__SystemInt32");
          continue;
        }
        if (auto codeUnit = dyn_cast<host::StringCodeUnitOp>(operation)) {
          std::string chars =
              prefix + "string_chars_" + std::to_string(valueIndex++);
          std::string character =
              prefix + "string_char_" + std::to_string(valueIndex++);
          addSlot(chars, "SystemCharArray", "null", false);
          addSlot(character, "SystemChar", "null", false);
          emitPush(codeUnit.getLoc(), valueSlots.lookup(codeUnit.getString()));
          emitPush(codeUnit.getLoc(), valueSlots.lookup(codeUnit.getIndex()));
          emitPush(codeUnit.getLoc(), immutableSlot("SystemInt32", "1"));
          emitPush(codeUnit.getLoc(), chars);
          emitExtern(codeUnit.getLoc(),
                     "SystemString.__ToCharArray__SystemInt32_SystemInt32__"
                     "SystemCharArray");
          emitPush(codeUnit.getLoc(), chars);
          emitPush(codeUnit.getLoc(), immutableSlot("SystemInt32", "0"));
          emitPush(codeUnit.getLoc(), character);
          emitExtern(codeUnit.getLoc(),
                     "SystemCharArray.__Get__SystemInt32__SystemChar");
          emitPush(codeUnit.getLoc(), character);
          emitPush(codeUnit.getLoc(), valueSlots.lookup(codeUnit.getResult()));
          emitExtern(codeUnit.getLoc(),
                     "SystemConvert.__ToInt32__SystemChar__SystemInt32");
          continue;
        }
        if (auto string = dyn_cast<host::StringFromUtf16Op>(operation)) {
          std::string units = valueSlots.lookup(string.getUnits());
          std::string count = valueSlots.lookup(string.getCount());
          std::string result = valueSlots.lookup(string.getResult());
          if (units.empty() || count.empty() || result.empty())
            return string.emitError(
                "string_from_utf16 operand has no Udon heap slot");
          emitStringFromUtf16(string.getLoc(), units, count, result);
          continue;
        }
        if (isa<host::RawMemoryArrayOp>(operation))
          continue;
        if (auto word = dyn_cast<host::RawWordIndexOp>(operation)) {
          std::string pointer = valueSlots.lookup(word.getPointer());
          std::string result = valueSlots.lookup(word.getResult());
          if (pointer.empty() || result.empty())
            return word.emitError("raw_word_index operand has no Udon heap "
                                  "slot");
          emitRawWordIndex(word.getLoc(), pointer, result);
          continue;
        }
        if (auto length = dyn_cast<host::Int32ArrayLengthOp>(operation)) {
          emitPush(length.getLoc(), valueSlots.lookup(length.getArray()));
          emitPush(length.getLoc(), valueSlots.lookup(length.getResult()));
          emitExtern(length.getLoc(),
                     "SystemInt32Array.__get_Length__SystemInt32");
          continue;
        }
        if (auto get = dyn_cast<host::Int32ArrayGetOp>(operation)) {
          emitPush(get.getLoc(), valueSlots.lookup(get.getArray()));
          emitPush(get.getLoc(), valueSlots.lookup(get.getIndex()));
          emitPush(get.getLoc(), valueSlots.lookup(get.getResult()));
          emitExtern(get.getLoc(),
                     "SystemInt32Array.__Get__SystemInt32__SystemInt32");
          continue;
        }
        // The Host has no double storage: a double exists only as the
        // SystemDouble transient between the two externs of a conversion.
        if (isa<host::FloatToDoubleBitsOp, host::DoubleBitsToFloatOp>(
                operation)) {
          bool widen = isa<host::FloatToDoubleBitsOp>(operation);
          Location location = operation.getLoc();
          addSlot(doubleTransientSlot, "SystemDouble", "null", false);
          emitPush(location, valueSlots.lookup(operation.getOperand(0)));
          emitPush(location, doubleTransientSlot);
          emitExtern(location, widen
                                   ? "SystemConvert.__ToDouble__SystemSingle__"
                                     "SystemDouble"
                                   : "SystemBitConverter.__Int64BitsToDouble__"
                                     "SystemInt64__SystemDouble");
          emitPush(location, doubleTransientSlot);
          emitPush(location, valueSlots.lookup(operation.getResult(0)));
          emitExtern(location, widen
                                   ? "SystemBitConverter.__DoubleToInt64Bits__"
                                     "SystemDouble__SystemInt64"
                                   : "SystemConvert.__ToSingle__SystemDouble__"
                                     "SystemSingle");
          continue;
        }
        if (auto get = dyn_cast<host::VaStackGetOp>(operation)) {
          emitPush(get.getLoc(), vaStackSlot);
          emitPush(get.getLoc(), valueSlots.lookup(get.getIndex()));
          emitPush(get.getLoc(), valueSlots.lookup(get.getResult()));
          emitExtern(get.getLoc(),
                     "SystemInt32Array.__Get__SystemInt32__SystemInt32");
          continue;
        }
        if (auto load = dyn_cast<host::ByteHeapLoadOp>(operation)) {
          emitByteHeapLoad(load.getLoc(), valueSlots.lookup(load.getAddress()),
                           valueSlots.lookup(load.getResult()),
                           load.getResult().getType().isInteger(1));
          continue;
        }
        if (auto store = dyn_cast<host::ByteHeapStoreOp>(operation)) {
          emitByteHeapStore(store.getLoc(),
                            valueSlots.lookup(store.getAddress()),
                            valueSlots.lookup(store.getValue()),
                            store.getValue().getType().isInteger(1));
          continue;
        }
        if (auto copy = dyn_cast<host::ByteHeapCopyOp>(operation)) {
          std::string destination = valueSlots.lookup(copy.getDestination());
          std::string source = valueSlots.lookup(copy.getSource());
          std::string byteSize = valueSlots.lookup(copy.getByteSize());
          if (destination.empty() || source.empty() || byteSize.empty())
            return copy.emitError("Byte heap copy operand has no Udon slot");
          emitBlockCopy(
              copy.getLoc(), copy.getRawSource() ? rawHeapSlot : byteHeapSlot,
              source, copy.getRawDestination() ? rawHeapSlot : byteHeapSlot,
              destination, byteSize);
          continue;
        }
        if (auto fill = dyn_cast<host::ByteHeapFillOp>(operation)) {
          std::string destination = valueSlots.lookup(fill.getDestination());
          std::string byteValue = valueSlots.lookup(fill.getByteValue());
          std::string byteSize = valueSlots.lookup(fill.getByteSize());
          if (destination.empty() || byteValue.empty() || byteSize.empty())
            return fill.emitError("Byte heap fill operand has no Udon slot");
          emitMemset(fill.getLoc(), /*byteHeap=*/true, destination, byteValue,
                     byteSize, isZeroByte(fill.getByteValue()),
                     constantByteCount(fill.getByteSize()),
                     staticByteHeapAddress(fill.getDestination()));
          continue;
        }
        // An element of the Int32 or Single heap is one Get or Set: the
        // placement computed its index. The UInt16 heap converts.
        if (auto load = dyn_cast<host::TypedHeapLoadOp>(operation);
            load && load.getHeap() == "UInt16") {
          emitUInt16HeapLoad(load.getLoc(), valueSlots.lookup(load.getIndex()),
                             valueSlots.lookup(load.getResult()));
          continue;
        }
        if (auto store = dyn_cast<host::TypedHeapStoreOp>(operation);
            store && store.getHeap() == "UInt16") {
          emitUInt16HeapStore(store.getLoc(),
                              valueSlots.lookup(store.getIndex()),
                              valueSlots.lookup(store.getValue()));
          continue;
        }
        if (auto load = dyn_cast<host::TypedHeapLoadOp>(operation)) {
          bool single = load.getHeap() == "Single";
          emitPush(load.getLoc(), typedHeapSlot(load.getHeap()));
          emitPush(load.getLoc(), valueSlots.lookup(load.getIndex()));
          emitPush(load.getLoc(), valueSlots.lookup(load.getResult()));
          emitExtern(load.getLoc(),
                     single ? "SystemSingleArray.__Get__SystemInt32__"
                              "SystemSingle"
                            : "SystemInt32Array.__Get__SystemInt32__"
                              "SystemInt32");
          continue;
        }
        if (auto store = dyn_cast<host::TypedHeapStoreOp>(operation)) {
          bool single = store.getHeap() == "Single";
          emitPush(store.getLoc(), typedHeapSlot(store.getHeap()));
          emitPush(store.getLoc(), valueSlots.lookup(store.getIndex()));
          emitPush(store.getLoc(), valueSlots.lookup(store.getValue()));
          emitExtern(store.getLoc(),
                     single ? "SystemSingleArray.__Set__SystemInt32_"
                              "SystemSingle__SystemVoid"
                            : "SystemInt32Array.__Set__SystemInt32_"
                              "SystemInt32__SystemVoid");
          continue;
        }
        if (auto copy = dyn_cast<host::TypedHeapCopyOp>(operation)) {
          StringRef heap = typedHeapSlot(copy.getHeap());
          emitPush(copy.getLoc(), heap);
          emitPush(copy.getLoc(), valueSlots.lookup(copy.getSource()));
          emitPush(copy.getLoc(), heap);
          emitPush(copy.getLoc(), valueSlots.lookup(copy.getDestination()));
          emitPush(copy.getLoc(), valueSlots.lookup(copy.getCount()));
          emitExtern(copy.getLoc(),
                     "SystemArray.__Copy__SystemArray_SystemInt32_SystemArray_"
                     "SystemInt32_SystemInt32__SystemVoid");
          continue;
        }
        if (auto clear = dyn_cast<host::TypedHeapClearOp>(operation)) {
          emitArrayClear(clear.getLoc(), typedHeapSlot(clear.getHeap()),
                         valueSlots.lookup(clear.getIndex()),
                         valueSlots.lookup(clear.getCount()));
          continue;
        }
        if (auto set = dyn_cast<host::VaStackSetOp>(operation)) {
          emitPush(set.getLoc(), vaStackSlot);
          emitPush(set.getLoc(), valueSlots.lookup(set.getIndex()));
          emitPush(set.getLoc(), valueSlots.lookup(set.getValue()));
          emitExtern(set.getLoc(),
                     "SystemInt32Array.__Set__SystemInt32_SystemInt32__"
                     "SystemVoid");
          continue;
        }
        if (auto set = dyn_cast<host::Int32ArraySetOp>(operation)) {
          emitPush(set.getLoc(), valueSlots.lookup(set.getArray()));
          emitPush(set.getLoc(), valueSlots.lookup(set.getIndex()));
          emitPush(set.getLoc(), valueSlots.lookup(set.getValue()));
          emitExtern(set.getLoc(),
                     "SystemInt32Array.__Set__SystemInt32_SystemInt32__"
                     "SystemVoid");
          continue;
        }
        if (auto pointer = dyn_cast<host::PtrAddOp>(operation)) {
          std::string base = valueSlots.lookup(pointer.getPointer());
          std::string offset = valueSlots.lookup(pointer.getByteOffset());
          std::string result = valueSlots.lookup(pointer.getResult());
          if (base.empty() || offset.empty() || result.empty())
            return pointer.emitError("pointer addition has missing heap slots");
          emitPush(pointer.getLoc(), base);
          emitPush(pointer.getLoc(), offset);
          emitPush(pointer.getLoc(), result);
          emitExtern(pointer.getLoc(),
                     "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                     "SystemInt32");
          continue;
        }
        if (auto cast = dyn_cast<host::PtrToIntOp>(operation)) {
          emitCopy(cast.getLoc(), valueSlots.lookup(cast.getPointer()),
                   valueSlots.lookup(cast.getResult()));
          continue;
        }
        if (auto cast = dyn_cast<host::IntToPtrOp>(operation)) {
          emitCopy(cast.getLoc(), valueSlots.lookup(cast.getAddress()),
                   valueSlots.lookup(cast.getResult()));
          continue;
        }
        if (auto load = dyn_cast<host::VariableLoadOp>(operation)) {
          std::string variable = variableSlots.lookup(load.getVariable());
          std::string result = valueSlots.lookup(load.getResult());
          if (variable.empty() || result.empty())
            return load.emitError("Udon variable load has no heap slot");
          if (result != variable)
            emitCopy(load.getLoc(), variable, result);
          continue;
        }
        if (auto store = dyn_cast<host::VariableStoreOp>(operation)) {
          std::string variable = variableSlots.lookup(store.getVariable());
          std::string value = valueSlots.lookup(store.getValue());
          if (variable.empty() || value.empty())
            return store.emitError("Udon variable store has no heap slot");
          if (value != variable)
            emitCopy(store.getLoc(), value, variable);
          continue;
        }
        if (auto load = dyn_cast<host::LoadOp>(operation)) {
          std::string pointer = valueSlots.lookup(load.getPointer());
          std::string result = valueSlots.lookup(load.getResult());
          if (pointer.empty() || result.empty() ||
              failed(
                  emitRawLoad(load.getLoc(), pointer, result,
                              load.getResult().getType(), load.getAlignment(),
                              staticWordAccess(&operation, load.getPointer()))))
            return load.emitError("unsupported raw Udon load");
          continue;
        }
        if (auto store = dyn_cast<host::StoreOp>(operation)) {
          std::string pointer = valueSlots.lookup(store.getPointer());
          std::string value = valueSlots.lookup(store.getValue());
          if (pointer.empty() || value.empty())
            return store.emitError("raw store operand has no Udon heap slot");
          if (failed(emitRawStore(
                  store.getLoc(), pointer, value, store.getValue().getType(),
                  store.getAlignment(),
                  staticWordAccess(&operation, store.getPointer()))))
            return store.emitError("unsupported raw Udon store");
          continue;
        }
        if (isa<host::MemcpyOp, host::MemmoveOp>(operation)) {
          std::string destination = valueSlots.lookup(operation.getOperand(0));
          std::string source = valueSlots.lookup(operation.getOperand(1));
          std::string byteSize = valueSlots.lookup(operation.getOperand(2));
          if (destination.empty() || source.empty() || byteSize.empty())
            return operation.emitError(
                "memory copy operand has no Udon heap slot");
          // Raw pointers are byte offsets of the raw heap, and BlockCopy
          // copies with memmove semantics within one array.
          emitBlockCopy(operation.getLoc(), rawHeapSlot, source, rawHeapSlot,
                        destination, byteSize);
          continue;
        }
        if (auto memset = dyn_cast<host::MemsetOp>(operation)) {
          std::string destination = valueSlots.lookup(memset.getDestination());
          std::string byteValue = valueSlots.lookup(memset.getByteValue());
          std::string byteSize = valueSlots.lookup(memset.getByteSize());
          if (destination.empty() || byteValue.empty() || byteSize.empty())
            return memset.emitError("memset operand has no Udon heap slot");
          std::optional<uint64_t> staticDestination;
          if (auto found = staticRawAddresses.find(memset.getDestination());
              found != staticRawAddresses.end())
            staticDestination = found->second;
          emitMemset(memset.getLoc(), /*byteHeap=*/false, destination,
                     byteValue, byteSize, isZeroByte(memset.getByteValue()),
                     constantByteCount(memset.getByteSize()),
                     staticDestination);
          continue;
        }
        if (isa<host::AsyncResumePointOp>(operation))
          continue;
        if (auto bind = dyn_cast<host::AsyncBindEventOp>(operation)) {
          addSlot(asyncPendingObjectSlot, "SystemInt32", "0", true);
          emitI32Literal(bind.getLoc(), bind.getObjectId(),
                         asyncPendingObjectSlot);
          // A cooperative checkpoint depends on no Device or transfer
          // result. Telling the binding so lets it resume the Host while a
          // published readback is still in flight; every other suspension
          // waits for the outstanding transfer.
          if (bind->hasAttr("vrc.cooperative_checkpoint")) {
            addSlot(asyncPendingYieldSlot, "SystemInt32", "0", true);
            emitCopy(bind.getLoc(), immutableSlot("SystemInt32", "1"),
                     asyncPendingYieldSlot);
          }
          continue;
        }
        if (auto enter = dyn_cast<host::AsyncEnterOp>(operation)) {
          auto target = llvm::find_if(
              asyncResumeTargets, [&](const AsyncResumeTarget &candidate) {
                return candidate.frameId == enter.getFrameId() &&
                       candidate.resumePc == enter.getResumePc();
              });
          if (target == asyncResumeTargets.end())
            return enter.emitError("static async route has no resume target");
          auto calleePlan = functionPlans.find(target->function.getOperation());
          if (calleePlan == functionPlans.end())
            return enter.emitError("async route target has no function plan");
          if (calleePlan->second.returnSlot) {
            emitReturnAddress(enter.getLoc(), *calleePlan->second.returnSlot);
          }
          Operation *jump = emitJump(enter.getLoc(), 0);
          asyncResumeRelocations.emplace_back(jump, target->block);
          continue;
        }
        if (auto resume = dyn_cast<host::AsyncResumeOp>(operation)) {
          std::string frame = valueSlots.lookup(resume.getFrameId());
          std::string pc = valueSlots.lookup(resume.getResumePc());
          if (frame.empty() || pc.empty())
            return resume.emitError(
                "async resume operands have no allocated Udon heap slots");
          SmallVector<Operation *> done;
          constexpr StringLiteral frameConstant =
              "__udoncl_async_route_frame_constant";
          constexpr StringLiteral pcConstant =
              "__udoncl_async_route_pc_constant";
          addSlot(frameConstant, "SystemInt32", "0", false);
          addSlot(pcConstant, "SystemInt32", "0", false);
          for (auto [routeIndex, target] :
               llvm::enumerate(asyncResumeTargets)) {
            auto calleePlan =
                functionPlans.find(target.function.getOperation());
            if (calleePlan == functionPlans.end())
              return resume.emitError(
                  "async resume target has no physical function plan");
            bool resumesRoot = !calleePlan->second.returnSlot.has_value();
            emitI32Literal(resume.getLoc(), target.frameId, frameConstant);
            emitI32Literal(resume.getLoc(), target.resumePc, pcConstant);
            std::string matchPrefix = prefix + "async_route_" +
                                      std::to_string(callReturnIndex) + "_" +
                                      std::to_string(routeIndex);
            std::string frameMatches = matchPrefix + "_frame";
            std::string pcMatches = matchPrefix + "_pc";
            addSlot(frameMatches, "SystemBoolean", "null", false);
            addSlot(pcMatches, "SystemBoolean", "null", false);
            emitPush(resume.getLoc(), frame);
            emitPush(resume.getLoc(), frameConstant);
            emitPush(resume.getLoc(), frameMatches);
            emitExtern(resume.getLoc(),
                       "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                       "SystemBoolean");
            emitPush(resume.getLoc(), frameMatches);
            Operation *nextFrame = create(
                resume.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            emitPush(resume.getLoc(), pc);
            emitPush(resume.getLoc(), pcConstant);
            emitPush(resume.getLoc(), pcMatches);
            emitExtern(resume.getLoc(),
                       "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                       "SystemBoolean");
            emitPush(resume.getLoc(), pcMatches);
            Operation *nextPc = create(
                resume.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            if (resumesRoot) {
              Operation *routeJump = emitJump(resume.getLoc(), 0);
              asyncResumeRelocations.emplace_back(routeJump, target.block);
            } else {
              emitReturnAddress(resume.getLoc(),
                                *calleePlan->second.returnSlot);
              Operation *routeJump = emitJump(resume.getLoc(), 0);
              asyncResumeRelocations.emplace_back(routeJump, target.block);
              done.push_back(emitJump(resume.getLoc(), 0));
            }
            auto nextAddress =
                builder.getI64IntegerAttr(static_cast<int64_t>(address));
            nextFrame->setAttr("target", nextAddress);
            nextPc->setAttr("target", nextAddress);
          }
          for (Operation *jump : done)
            jump->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          continue;
        }
        if (auto call = dyn_cast<host::CallOp>(operation)) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto calleePlan = callee ? functionPlans.find(callee.getOperation())
                                   : functionPlans.end();
          if (!callee || calleePlan == functionPlans.end() ||
              !calleePlan->second.returnSlot)
            return call.emitError(
                "normal Udon call requires a defined internal callee");
          if (call.getNumOperands() != calleePlan->second.parameterSlots.size())
            return call.emitError("callee argument slot count mismatch");
          for (auto [operand, destination] : llvm::zip(
                   call.getOperands(), calleePlan->second.parameterSlots)) {
            std::string source = valueSlots.lookup(operand);
            if (source.empty())
              return call.emitError("call operand has no Udon heap slot");
            emitCopy(call.getLoc(), source, destination);
          }
          emitReturnAddress(call.getLoc(), *calleePlan->second.returnSlot,
                            call.getOperation());
          Operation *jump = emitJump(call.getLoc(), 0);
          callRelocations.emplace_back(jump, callee);
          if (call.getNumResults()) {
            if (call.getNumResults() != 1 || !calleePlan->second.resultSlot)
              return call.emitError(
                  "normal Udon call supports at most one matching result");
            std::string destination = valueSlots.lookup(call.getResult(0));
            if (destination.empty())
              return call.emitError("call result has no Udon heap slot");
            emitCopy(call.getLoc(), *calleePlan->second.resultSlot,
                     destination);
          }
          continue;
        }
        if (auto call = dyn_cast<func::CallOp>(operation)) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto calleePlan = callee ? functionPlans.find(callee.getOperation())
                                   : functionPlans.end();
          if (!callee || calleePlan == functionPlans.end() ||
              !calleePlan->second.returnSlot)
            return call.emitError(
                "normal Udon call requires a defined internal callee");
          if (call.getNumOperands() != calleePlan->second.parameterSlots.size())
            return call.emitError("callee argument slot count mismatch");
          for (auto [operand, destination] : llvm::zip(
                   call.getOperands(), calleePlan->second.parameterSlots)) {
            std::string source = valueSlots.lookup(operand);
            if (source.empty())
              return call.emitError("call operand has no Udon heap slot");
            emitCopy(call.getLoc(), source, destination);
          }
          emitReturnAddress(call.getLoc(), *calleePlan->second.returnSlot,
                            call.getOperation());
          Operation *jump = emitJump(call.getLoc(), 0);
          callRelocations.emplace_back(jump, callee);
          if (call.getNumResults()) {
            if (call.getNumResults() != 1 || !calleePlan->second.resultSlot)
              return call.emitError(
                  "normal Udon call supports at most one matching result");
            std::string destination = valueSlots.lookup(call.getResult(0));
            if (destination.empty())
              return call.emitError("call result has no Udon heap slot");
            emitCopy(call.getLoc(), *calleePlan->second.resultSlot,
                     destination);
          }
          continue;
        }
        if (auto returned = dyn_cast<func::ReturnOp>(operation)) {
          if (returned.getNumOperands()) {
            auto found = valueSlots.find(returned.getOperand(0));
            if (found == valueSlots.end())
              return returned.emitError(
                  "return value has no allocated Udon heap slot");
            emitCopy(returned.getLoc(), found->second, resultSlot);
          }
          if (plan.returnSlot) {
            create(returned.getLoc(), vm::JumpIndirectOp::getOperationName(),
                   {builder.getNamedAttr(
                       "slot", builder.getStringAttr(*plan.returnSlot))});
            address += 8;
          } else {
            emitJump(returned.getLoc(), 0xfffffffcLL);
          }
          continue;
        }
        if (auto branch = dyn_cast<cf::BranchOp>(operation)) {
          if (failed(copies(branch.getLoc(), branch.getDestOperands(),
                            branch.getDest())))
            return failure();
          jumpToUnlessNext(branch.getLoc(), &block, branch.getDest());
          continue;
        }
        if (auto branch = dyn_cast<cf::CondBranchOp>(operation)) {
          std::string condition = valueSlots.lookup(branch.getCondition());
          if (condition.empty())
            return branch.emitError(
                "condition has no allocated Udon heap slot");
          emitPush(branch.getLoc(), condition);
          Operation *falseJump = create(
              branch.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          if (branch.getFalseDestOperands().empty()) {
            // Without block-argument copies the false edge needs no
            // trampoline: the conditional jump targets the successor itself
            // and the true edge may fall through.
            relocations.emplace_back(falseJump, branch.getFalseDest());
            if (failed(copies(branch.getLoc(), branch.getTrueDestOperands(),
                              branch.getTrueDest())))
              return failure();
            jumpToUnlessNext(branch.getLoc(), &block, branch.getTrueDest());
            continue;
          }
          if (failed(copies(branch.getLoc(), branch.getTrueDestOperands(),
                            branch.getTrueDest())))
            return failure();
          jumpTo(branch.getLoc(), branch.getTrueDest());
          falseJump->setAttr("target", builder.getI64IntegerAttr(
                                           static_cast<int64_t>(address)));
          if (failed(copies(branch.getLoc(), branch.getFalseDestOperands(),
                            branch.getFalseDest())))
            return failure();
          jumpToUnlessNext(branch.getLoc(), &block, branch.getFalseDest());
          continue;
        }
        if (auto branch = dyn_cast<cf::SwitchOp>(operation)) {
          if (!branch.getFlag().getType().isInteger(32))
            return branch.emitError(
                "Udon switch lowering currently requires an i32 flag");
          std::string flag = valueSlots.lookup(branch.getFlag());
          if (flag.empty())
            return branch.emitError("switch flag has no Udon heap slot");
          auto caseValues = branch.getCaseValues();
          if (caseValues) {
            constexpr StringLiteral caseScratch = "__vrc_switch_case_constant";
            constexpr StringLiteral condition = "__vrc_switch_condition";
            addSlot(condition, "SystemBoolean", "null", false);
            // A case value is a literal slot; only the minimum SystemInt32,
            // which the assembler cannot spell, is built at the comparison.
            auto caseLiteral = [&](const llvm::APInt &value) -> std::string {
              if (!value.isMinSignedValue())
                return immutableSlot("SystemInt32",
                                     std::to_string(value.getSExtValue()));
              addSlot(caseScratch, "SystemInt32", "0", false);
              emitI32Literal(branch.getLoc(), value.getZExtValue(),
                             caseScratch);
              return caseScratch.str();
            };
            struct SwitchCase {
              llvm::APInt value;
              unsigned originalIndex;
            };
            SmallVector<SwitchCase> cases;
            for (auto [caseIndex, caseValue] :
                 llvm::enumerate(caseValues->getValues<llvm::APInt>()))
              cases.push_back({caseValue, static_cast<unsigned>(caseIndex)});
            llvm::sort(cases,
                       [](const SwitchCase &left, const SwitchCase &right) {
                         return left.value.slt(right.value);
                       });
            for (auto [left, right] : llvm::zip(cases, llvm::drop_begin(cases)))
              if (left.value == right.value)
                return branch.emitError("switch case values must be unique");

            auto emitEquality =
                [&](const SwitchCase &switchCase,
                    SmallVectorImpl<Operation *> &defaults) -> LogicalResult {
              std::string caseConstant = caseLiteral(switchCase.value);
              emitPush(branch.getLoc(), flag);
              emitPush(branch.getLoc(), caseConstant);
              emitPush(branch.getLoc(), condition);
              emitExtern(branch.getLoc(),
                         "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                         "SystemBoolean");
              emitPush(branch.getLoc(), condition);
              Operation *nextCase =
                  create(branch.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                         {builder.getNamedAttr("target",
                                               builder.getI64IntegerAttr(0))});
              address += 8;
              defaults.push_back(nextCase);
              if (failed(copies(
                      branch.getLoc(),
                      branch.getCaseOperands(switchCase.originalIndex),
                      branch.getCaseDestinations()[switchCase.originalIndex])))
                return failure();
              jumpTo(branch.getLoc(),
                     branch.getCaseDestinations()[switchCase.originalIndex]);
              return success();
            };

            SmallVector<Operation *> defaultJumps;
            if (cases.size() < 5) {
              for (const SwitchCase &switchCase : cases) {
                if (failed(emitEquality(switchCase, defaultJumps)))
                  return failure();
                defaultJumps.back()->setAttr(
                    "target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
                defaultJumps.pop_back();
              }
            } else {
              auto emitTree = [&](auto &&self, unsigned begin,
                                  unsigned end) -> LogicalResult {
                if (end - begin == 1)
                  return emitEquality(cases[begin], defaultJumps);
                unsigned middle = begin + (end - begin) / 2;
                std::string caseConstant = caseLiteral(cases[middle].value);
                emitPush(branch.getLoc(), flag);
                emitPush(branch.getLoc(), caseConstant);
                emitPush(branch.getLoc(), condition);
                emitExtern(
                    branch.getLoc(),
                    "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                    "SystemBoolean");
                emitPush(branch.getLoc(), condition);
                Operation *rightTree = create(
                    branch.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                    {builder.getNamedAttr("target",
                                          builder.getI64IntegerAttr(0))});
                address += 8;
                if (failed(self(self, begin, middle)))
                  return failure();
                rightTree->setAttr(
                    "target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
                return self(self, middle, end);
              };
              if (failed(emitTree(emitTree, 0, cases.size())))
                return failure();
              for (Operation *defaultJump : defaultJumps)
                defaultJump->setAttr(
                    "target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
            }
          }
          if (failed(copies(branch.getLoc(), branch.getDefaultOperands(),
                            branch.getDefaultDestination())))
            return failure();
          jumpTo(branch.getLoc(), branch.getDefaultDestination());
          continue;
        }
        if (auto load = dyn_cast<memref::LoadOp>(operation)) {
          if (load.getIndices().size() != 1)
            return load.emitError(
                "typed Udon array lowering requires one index");
          auto type = dyn_cast<MemRefType>(load.getMemRefType());
          StringRef signature = type ? arrayLoadExtern(type) : StringRef();
          std::string array = valueSlots.lookup(load.getMemRef());
          std::string index = valueSlots.lookup(load.getIndices().front());
          std::string result = valueSlots.lookup(load.getResult());
          if (signature.empty() || array.empty() || index.empty() ||
              result.empty())
            return load.emitError(
                "unsupported typed Udon array load or missing heap slot");
          index = typedArrayIndex(load.getLoc(), load.getMemRef(), index);
          emitPush(load.getLoc(), array);
          emitPush(load.getLoc(), index);
          emitPush(load.getLoc(), result);
          emitExtern(load.getLoc(), signature);
          continue;
        }
        if (auto store = dyn_cast<memref::StoreOp>(operation)) {
          if (store.getIndices().size() != 1)
            return store.emitError(
                "typed Udon array lowering requires one index");
          auto type = dyn_cast<MemRefType>(store.getMemRefType());
          StringRef signature = type ? arrayStoreExtern(type) : StringRef();
          std::string array = valueSlots.lookup(store.getMemRef());
          std::string index = valueSlots.lookup(store.getIndices().front());
          std::string value = valueSlots.lookup(store.getValueToStore());
          if (signature.empty() || array.empty() || index.empty() ||
              value.empty())
            return store.emitError(
                "unsupported typed Udon array store or missing heap slot");
          index = typedArrayIndex(store.getLoc(), store.getMemRef(), index);
          emitPush(store.getLoc(), array);
          emitPush(store.getLoc(), index);
          emitPush(store.getLoc(), value);
          emitExtern(store.getLoc(), signature);
          continue;
        }
        if (auto cast = dyn_cast<arith::ExtSIOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty())
            return cast.emitError("integer extension has missing heap slots");
          if (cast.getIn().getType().isInteger(8) &&
              cast.getOut().getType().isInteger(32)) {
            std::string threshold = immutableSlot("SystemInt32", "128");
            std::string modulus = immutableSlot("SystemInt32", "256");
            constexpr StringLiteral negative = "__vrc_i8_sign_extend_negative";
            constexpr StringLiteral isNegative =
                "__vrc_i8_sign_extend_is_negative";
            addSlot(negative, "SystemInt32", "0", false);
            addSlot(isNegative, "SystemBoolean", "null", false);
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), threshold);
            emitPush(cast.getLoc(), isNegative);
            emitExtern(cast.getLoc(),
                       "SystemInt32.__op_GreaterThanOrEqual__SystemInt32_"
                       "SystemInt32__SystemBoolean");
            emitPush(cast.getLoc(), isNegative);
            Operation *positive = create(
                cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), modulus);
            emitPush(cast.getLoc(), negative);
            emitExtern(cast.getLoc(),
                       "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
                       "SystemInt32");
            emitCopy(cast.getLoc(), negative, result);
            Operation *done = emitJump(cast.getLoc(), 0);
            positive->setAttr("target", builder.getI64IntegerAttr(
                                            static_cast<int64_t>(address)));
            emitCopy(cast.getLoc(), source, result);
            done->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          } else if (cast.getIn().getType().isInteger(32) &&
                     cast.getOut().getType().isInteger(64)) {
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), result);
            emitExtern(cast.getLoc(),
                       "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
          } else if (cast.getIn().getType().isInteger(1) &&
                     cast.getOut().getType().isInteger(32)) {
            // The sign bit of an i1 is its only bit: true is -1.
            std::string zero = immutableSlot("SystemInt32", "0");
            std::string allOnes = immutableSlot("SystemInt32", "-1");
            emitPush(cast.getLoc(), source);
            Operation *useZero = create(
                cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            emitCopy(cast.getLoc(), allOnes, result);
            Operation *done = emitJump(cast.getLoc(), 0);
            useZero->setAttr("target", builder.getI64IntegerAttr(
                                           static_cast<int64_t>(address)));
            emitCopy(cast.getLoc(), zero, result);
            done->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          } else {
            return cast.emitError("unsupported signed integer extension");
          }
          continue;
        }
        if (auto cast = dyn_cast<arith::ExtUIOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty() ||
              (!cast.getOut().getType().isInteger(32) &&
               !(cast.getIn().getType().isInteger(32) &&
                 cast.getOut().getType().isInteger(64))))
            return cast.emitError(
                       "unsupported unsigned integer extension from ")
                   << cast.getIn().getType() << " to "
                   << cast.getOut().getType() << " in @"
                   << cast->getParentOfType<func::FuncOp>().getSymName();
          if (cast.getIn().getType().isInteger(8) ||
              cast.getIn().getType().isInteger(16)) {
            // Raw i8/i16 loads are represented by non-negative SystemInt32
            // values in the Udon heap, so zero extension is an exact copy.
            emitCopy(cast.getLoc(), source, result);
            continue;
          }
          if (cast.getIn().getType().isInteger(32) &&
              cast.getOut().getType().isInteger(64)) {
            constexpr StringLiteral isNegative =
                "__vrc_i32_zero_extend_is_negative";
            constexpr StringLiteral adjusted = "__vrc_i32_zero_extend_adjusted";
            constexpr StringLiteral modulus = "__vrc_i32_unsigned_modulus";
            addSlot(isNegative, "SystemBoolean", "null", false);
            addSlot(adjusted, "SystemInt64", "0", false);
            addSlot(modulus, "SystemInt64", "null", false);
            std::string zero = immutableSlot("SystemInt32", "0");
            emitI64Constant(cast.getLoc(), llvm::APInt::getOneBitSet(64, 32),
                            modulus);
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), result);
            emitExtern(cast.getLoc(),
                       "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), zero);
            emitPush(cast.getLoc(), isNegative);
            emitExtern(cast.getLoc(),
                       "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                       "SystemBoolean");
            emitPush(cast.getLoc(), isNegative);
            Operation *done = create(
                cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
                {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
            address += 8;
            emitPush(cast.getLoc(), result);
            emitPush(cast.getLoc(), modulus);
            emitPush(cast.getLoc(), adjusted);
            emitExtern(cast.getLoc(),
                       "SystemInt64.__op_Addition__SystemInt64_SystemInt64__"
                       "SystemInt64");
            emitCopy(cast.getLoc(), adjusted, result);
            done->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
            continue;
          }
          if (!cast.getIn().getType().isInteger(1))
            return cast.emitError(
                       "unsupported unsigned integer extension from ")
                   << cast.getIn().getType() << " to "
                   << cast.getOut().getType() << " in @"
                   << cast->getParentOfType<func::FuncOp>().getSymName();
          std::string zero = immutableSlot("SystemInt32", "0");
          std::string one = immutableSlot("SystemInt32", "1");
          emitPush(cast.getLoc(), source);
          Operation *useZero = create(
              cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(cast.getLoc(), one, result);
          Operation *done = emitJump(cast.getLoc(), 0);
          useZero->setAttr("target", builder.getI64IntegerAttr(
                                         static_cast<int64_t>(address)));
          emitCopy(cast.getLoc(), zero, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto cast = dyn_cast<arith::TruncIOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty())
            return cast.emitError("unsupported integer truncation");
          if (cast.getIn().getType().isInteger(64) &&
              cast.getOut().getType().isInteger(32)) {
            // Truncation keeps the low word of any value, but
            // SystemConvert.ToInt32 throws outside the i32 range. Two shifts
            // first reduce the value to its sign-extended low word. A value
            // that was extended from i32 is in range already.
            std::string narrow = source;
            if (!cast.getIn().getDefiningOp<arith::ExtSIOp>()) {
              constexpr StringLiteral wide = "__vrc_i64_scratch_0";
              addSlot(wide, "SystemInt64", "null", false);
              std::string wordBits = immutableSlot("SystemInt32", "32");
              emitPush(cast.getLoc(), source);
              emitPush(cast.getLoc(), wordBits);
              emitPush(cast.getLoc(), wide);
              emitExtern(cast.getLoc(),
                         "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__"
                         "SystemInt64");
              emitPush(cast.getLoc(), wide);
              emitPush(cast.getLoc(), wordBits);
              emitPush(cast.getLoc(), wide);
              emitExtern(
                  cast.getLoc(),
                  "SystemInt64.__op_RightShift__SystemInt64_SystemInt32__"
                  "SystemInt64");
              narrow = wide.str();
            }
            emitPush(cast.getLoc(), narrow);
            emitPush(cast.getLoc(), result);
            emitExtern(cast.getLoc(),
                       "SystemConvert.__ToInt32__SystemInt64__SystemInt32");
          } else if (cast.getIn().getType().isInteger(32) &&
                     (cast.getOut().getType().isInteger(8) ||
                      cast.getOut().getType().isInteger(16))) {
            std::string mask = immutableSlot(
                "SystemInt32",
                cast.getOut().getType().isInteger(8) ? "255" : "65535");
            emitPush(cast.getLoc(), source);
            emitPush(cast.getLoc(), mask);
            emitPush(cast.getLoc(), result);
            emitExtern(cast.getLoc(),
                       "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                       "SystemInt32");
          } else {
            return cast.emitError("unsupported integer truncation");
          }
          continue;
        }
        if (auto cast = dyn_cast<arith::SIToFPOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty() ||
              !cast.getIn().getType().isInteger(32) ||
              !cast.getOut().getType().isF32())
            return cast.emitError(
                "signed integer to float conversion supports only i32 to f32");
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), result);
          emitExtern(cast.getLoc(),
                     "SystemConvert.__ToSingle__SystemInt32__SystemSingle");
          continue;
        }
        if (auto cast = dyn_cast<arith::UIToFPOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty() ||
              !cast.getIn().getType().isInteger(32) ||
              !cast.getOut().getType().isF32())
            return cast.emitError(
                "unsigned integer to float conversion supports only i32 to "
                "f32");
          constexpr StringLiteral widened = "__vrc_uitofp_widened";
          constexpr StringLiteral adjusted = "__vrc_uitofp_adjusted";
          constexpr StringLiteral offset = "__vrc_uitofp_offset";
          constexpr StringLiteral negative = "__vrc_uitofp_negative";
          constexpr StringLiteral unsignedValue = "__vrc_uitofp_unsigned";
          addSlot(widened, "SystemInt64", "null", false);
          addSlot(adjusted, "SystemInt64", "null", false);
          addSlot(offset, "SystemInt64", "null", false);
          addSlot(negative, "SystemBoolean", "null", false);
          addSlot(unsignedValue, "SystemUInt32", "0", false);
          emitI64Constant(cast.getLoc(), llvm::APInt(64, uint64_t{1} << 32),
                          offset);
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), widened);
          emitExtern(cast.getLoc(),
                     "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
          std::string zero = immutableSlot("SystemInt32", "0");
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), zero);
          emitPush(cast.getLoc(), negative);
          emitExtern(cast.getLoc(),
                     "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                     "SystemBoolean");
          emitPush(cast.getLoc(), negative);
          Operation *nonnegative = create(
              cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitPush(cast.getLoc(), widened);
          emitPush(cast.getLoc(), offset);
          emitPush(cast.getLoc(), adjusted);
          emitExtern(cast.getLoc(),
                     "SystemInt64.__op_Addition__SystemInt64_SystemInt64__"
                     "SystemInt64");
          emitCopy(cast.getLoc(), adjusted, widened);
          nonnegative->setAttr("target", builder.getI64IntegerAttr(
                                             static_cast<int64_t>(address)));
          emitPush(cast.getLoc(), widened);
          emitPush(cast.getLoc(), unsignedValue);
          emitExtern(cast.getLoc(),
                     "SystemConvert.__ToUInt32__SystemInt64__SystemUInt32");
          emitPush(cast.getLoc(), unsignedValue);
          emitPush(cast.getLoc(), result);
          emitExtern(cast.getLoc(),
                     "SystemConvert.__ToSingle__SystemUInt32__SystemSingle");
          continue;
        }
        if (auto cast = dyn_cast<arith::FPToSIOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty() ||
              !cast.getIn().getType().isF32() ||
              !cast.getOut().getType().isInteger(32))
            return cast.emitError(
                "float to signed integer conversion supports only f32 to "
                "i32");
          constexpr StringLiteral nonnegative = "__vrc_fptosi_i32_nonnegative";
          addSlot(nonnegative, "SystemBoolean", "null", false);
          std::string zero = immutableSlot("SystemSingle", "0");
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), zero);
          emitPush(cast.getLoc(), nonnegative);
          emitExtern(cast.getLoc(),
                     "SystemSingle.__op_GreaterThanOrEqual__SystemSingle_"
                     "SystemSingle__SystemBoolean");
          emitPush(cast.getLoc(), nonnegative);
          Operation *useCeiling = create(
              cast.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), result);
          emitExtern(cast.getLoc(),
                     "UnityEngineMathf.__FloorToInt__SystemSingle__"
                     "SystemInt32");
          Operation *done = emitJump(cast.getLoc(), 0);
          useCeiling->setAttr("target", builder.getI64IntegerAttr(
                                            static_cast<int64_t>(address)));
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), result);
          emitExtern(cast.getLoc(),
                     "UnityEngineMathf.__CeilToInt__SystemSingle__"
                     "SystemInt32");
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto cast = dyn_cast<arith::BitcastOp>(operation)) {
          std::string source = valueSlots.lookup(cast.getIn());
          std::string result = valueSlots.lookup(cast.getOut());
          if (source.empty() || result.empty())
            return cast.emitError("bitcast has missing Udon heap slots");
          emitPush(cast.getLoc(), source);
          emitPush(cast.getLoc(), result);
          if (cast.getIn().getType().isF32() &&
              cast.getOut().getType().isInteger(32)) {
            emitExtern(cast.getLoc(),
                       "SystemBitConverter.__SingleToInt32Bits__SystemSingle__"
                       "SystemInt32");
          } else if (cast.getIn().getType().isInteger(32) &&
                     cast.getOut().getType().isF32()) {
            emitExtern(cast.getLoc(),
                       "SystemBitConverter.__Int32BitsToSingle__SystemInt32__"
                       "SystemSingle");
          } else {
            return cast.emitError(
                "Udon bitcast supports only bit-exact f32/i32 casts");
          }
          continue;
        }
        if (auto select = dyn_cast<arith::SelectOp>(operation)) {
          std::string condition = valueSlots.lookup(select.getCondition());
          std::string trueValue = valueSlots.lookup(select.getTrueValue());
          std::string falseValue = valueSlots.lookup(select.getFalseValue());
          std::string result = valueSlots.lookup(select.getResult());
          if (condition.empty() || trueValue.empty() || falseValue.empty() ||
              result.empty())
            return select.emitError("select has missing heap slots");
          emitPush(select.getLoc(), condition);
          Operation *useFalse = create(
              select.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(select.getLoc(), trueValue, result);
          Operation *done = emitJump(select.getLoc(), 0);
          useFalse->setAttr("target", builder.getI64IntegerAttr(
                                          static_cast<int64_t>(address)));
          emitCopy(select.getLoc(), falseValue, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto maximum = dyn_cast<arith::MaxSIOp>(operation)) {
          std::string lhs = valueSlots.lookup(maximum.getLhs());
          std::string rhs = valueSlots.lookup(maximum.getRhs());
          std::string result = valueSlots.lookup(maximum.getResult());
          constexpr StringLiteral condition = "__vrc_i32_max_condition";
          if (lhs.empty() || rhs.empty() || result.empty() ||
              !maximum.getType().isInteger(32))
            return maximum.emitError("unsupported signed integer maximum");
          addSlot(condition, "SystemBoolean", "null", false);
          emitPush(maximum.getLoc(), lhs);
          emitPush(maximum.getLoc(), rhs);
          emitPush(maximum.getLoc(), condition);
          emitExtern(maximum.getLoc(),
                     "SystemInt32.__op_GreaterThanOrEqual__SystemInt32_"
                     "SystemInt32__SystemBoolean");
          emitPush(maximum.getLoc(), condition);
          Operation *useRhs = create(
              maximum.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(maximum.getLoc(), lhs, result);
          Operation *done = emitJump(maximum.getLoc(), 0);
          useRhs->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          emitCopy(maximum.getLoc(), rhs, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto minimum = dyn_cast<arith::MinSIOp>(operation)) {
          std::string lhs = valueSlots.lookup(minimum.getLhs());
          std::string rhs = valueSlots.lookup(minimum.getRhs());
          std::string result = valueSlots.lookup(minimum.getResult());
          std::string condition = result + "_min_condition";
          if (lhs.empty() || rhs.empty() || result.empty() ||
              !minimum.getType().isInteger(32))
            return minimum.emitError("unsupported signed integer minimum");
          addSlot(condition, "SystemBoolean", "null", false);
          emitPush(minimum.getLoc(), lhs);
          emitPush(minimum.getLoc(), rhs);
          emitPush(minimum.getLoc(), condition);
          emitExtern(minimum.getLoc(),
                     "SystemInt32.__op_LessThanOrEqual__SystemInt32_"
                     "SystemInt32__SystemBoolean");
          emitPush(minimum.getLoc(), condition);
          Operation *useRhs = create(
              minimum.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(minimum.getLoc(), lhs, result);
          Operation *done = emitJump(minimum.getLoc(), 0);
          useRhs->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          emitCopy(minimum.getLoc(), rhs, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto shift = dyn_cast<arith::ShRUIOp>(operation)) {
          std::string value = valueSlots.lookup(shift.getLhs());
          std::string amount = valueSlots.lookup(shift.getRhs());
          std::string result = valueSlots.lookup(shift.getResult());
          if (value.empty() || amount.empty() || result.empty() ||
              !shift.getType().isInteger(32))
            return shift.emitError(
                "logical right shift currently requires i32 operands");

          constexpr StringLiteral arithmeticShift =
              "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
              "SystemInt32";
          // The arithmetic shift fills with the sign bit, so it is the
          // logical shift of a value whose sign bit is clear.
          if (isKnownNonNegative(shift.getLhs())) {
            emitPush(shift.getLoc(), value);
            emitPush(shift.getLoc(), amount);
            emitPush(shift.getLoc(), result);
            emitExtern(shift.getLoc(), arithmeticShift);
            continue;
          }
          // A constant amount fixes the mask that clears the copies of the
          // sign bit.
          llvm::APInt constantAmount;
          if (matchPattern(shift.getRhs(), m_ConstantInt(&constantAmount)) &&
              constantAmount.ugt(0) && constantAmount.ult(32)) {
            constexpr StringLiteral shifted = "__vrc_lshr_i32_arithmetic";
            addSlot(shifted, "SystemInt32", "0", false);
            std::string mask = immutableSlot(
                "SystemInt32", std::to_string(llvm::maskTrailingOnes<uint32_t>(
                                   32 - static_cast<unsigned>(
                                            constantAmount.getZExtValue()))));
            emitPush(shift.getLoc(), value);
            emitPush(shift.getLoc(), amount);
            emitPush(shift.getLoc(), shifted);
            emitExtern(shift.getLoc(), arithmeticShift);
            emitPush(shift.getLoc(), shifted);
            emitPush(shift.getLoc(), mask);
            emitPush(shift.getLoc(), result);
            emitExtern(shift.getLoc(),
                       "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                       "SystemInt32");
            continue;
          }

          std::string zero = immutableSlot("SystemInt32", "0");
          std::string width = immutableSlot("SystemInt32", "32");
          std::string allOnes = immutableSlot("SystemInt32", "-1");
          constexpr StringLiteral isZero = "__vrc_lshr_i32_is_zero";
          constexpr StringLiteral arithmetic = "__vrc_lshr_i32_arithmetic";
          constexpr StringLiteral inverseAmount =
              "__vrc_lshr_i32_inverse_amount";
          constexpr StringLiteral highMask = "__vrc_lshr_i32_high_mask";
          constexpr StringLiteral lowMask = "__vrc_lshr_i32_low_mask";
          addSlot(isZero, "SystemBoolean", "null", false);
          addSlot(arithmetic, "SystemInt32", "0", false);
          addSlot(inverseAmount, "SystemInt32", "0", false);
          addSlot(highMask, "SystemInt32", "0", false);
          addSlot(lowMask, "SystemInt32", "0", false);

          emitPush(shift.getLoc(), amount);
          emitPush(shift.getLoc(), zero);
          emitPush(shift.getLoc(), isZero);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                     "SystemBoolean");
          emitPush(shift.getLoc(), isZero);
          Operation *useMaskedShift = create(
              shift.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(shift.getLoc(), value, result);
          Operation *done = emitJump(shift.getLoc(), 0);
          useMaskedShift->setAttr("target", builder.getI64IntegerAttr(
                                                static_cast<int64_t>(address)));

          emitPush(shift.getLoc(), value);
          emitPush(shift.getLoc(), amount);
          emitPush(shift.getLoc(), arithmetic);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitPush(shift.getLoc(), width);
          emitPush(shift.getLoc(), amount);
          emitPush(shift.getLoc(), inverseAmount);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitPush(shift.getLoc(), allOnes);
          emitPush(shift.getLoc(), inverseAmount);
          emitPush(shift.getLoc(), highMask);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitPush(shift.getLoc(), highMask);
          emitPush(shift.getLoc(), allOnes);
          emitPush(shift.getLoc(), lowMask);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitPush(shift.getLoc(), arithmetic);
          emitPush(shift.getLoc(), lowMask);
          emitPush(shift.getLoc(), result);
          emitExtern(shift.getLoc(),
                     "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                     "SystemInt32");
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto remainder = dyn_cast<arith::RemSIOp>(operation)) {
          std::string lhs = valueSlots.lookup(remainder.getLhs());
          std::string rhs = valueSlots.lookup(remainder.getRhs());
          std::string result = valueSlots.lookup(remainder.getResult());
          constexpr StringLiteral quotient = "__vrc_remsi_quotient";
          constexpr StringLiteral product = "__vrc_remsi_product";
          if (!remainder.getType().isInteger(32) || lhs.empty() ||
              rhs.empty() || result.empty())
            return remainder.emitError(
                "signed remainder requires allocated i32 slots");
          addSlot(quotient, "SystemInt32", "0", false);
          addSlot(product, "SystemInt32", "0", false);
          emitPush(remainder.getLoc(), lhs);
          emitPush(remainder.getLoc(), rhs);
          emitPush(remainder.getLoc(), quotient);
          emitExtern(remainder.getLoc(),
                     "SystemInt32.__op_Division__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitPush(remainder.getLoc(), quotient);
          emitPush(remainder.getLoc(), rhs);
          emitPush(remainder.getLoc(), product);
          emitExtern(remainder.getLoc(),
                     "SystemInt32.__op_Multiplication__SystemInt32_"
                     "SystemInt32__SystemInt32");
          emitPush(remainder.getLoc(), lhs);
          emitPush(remainder.getLoc(), product);
          emitPush(remainder.getLoc(), result);
          emitExtern(remainder.getLoc(),
                     "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
                     "SystemInt32");
          continue;
        }
        if (auto bitAnd = dyn_cast<arith::AndIOp>(operation);
            bitAnd && bitAnd.getType().isInteger(1)) {
          std::string lhs = valueSlots.lookup(bitAnd.getLhs());
          std::string rhs = valueSlots.lookup(bitAnd.getRhs());
          std::string result = valueSlots.lookup(bitAnd.getResult());
          if (lhs.empty() || rhs.empty() || result.empty())
            return bitAnd.emitError(
                "boolean conjunction has missing Udon heap slots");

          // Udon has no SystemBoolean logical-and extern. Preserve i1
          // semantics with short-circuit control flow instead of passing
          // Boolean heap slots to the integer bitwise extern.
          emitCopy(bitAnd.getLoc(), lhs, result);
          emitPush(bitAnd.getLoc(), lhs);
          Operation *done = create(
              bitAnd.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(bitAnd.getLoc(), rhs, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto bitOr = dyn_cast<arith::OrIOp>(operation);
            bitOr && bitOr.getType().isInteger(1)) {
          std::string lhs = valueSlots.lookup(bitOr.getLhs());
          std::string rhs = valueSlots.lookup(bitOr.getRhs());
          std::string result = valueSlots.lookup(bitOr.getResult());
          if (lhs.empty() || rhs.empty() || result.empty())
            return bitOr.emitError(
                "boolean disjunction has missing Udon heap slots");
          emitCopy(bitOr.getLoc(), lhs, result);
          emitPush(bitOr.getLoc(), lhs);
          Operation *useRhs = create(
              bitOr.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          Operation *done = emitJump(bitOr.getLoc(), 0);
          useRhs->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          emitCopy(bitOr.getLoc(), rhs, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto bitXor = dyn_cast<arith::XOrIOp>(operation);
            bitXor && bitXor.getType().isInteger(1)) {
          std::string lhs = valueSlots.lookup(bitXor.getLhs());
          std::string rhs = valueSlots.lookup(bitXor.getRhs());
          std::string result = valueSlots.lookup(bitXor.getResult());
          if (lhs.empty() || rhs.empty() || result.empty())
            return bitXor.emitError(
                "boolean exclusive-or has missing Udon heap slots");
          std::string falseValue = immutableSlot("SystemBoolean", "null");
          std::string one = immutableSlot("SystemInt32", "1");
          emitCopy(bitXor.getLoc(), rhs, result);
          emitPush(bitXor.getLoc(), lhs);
          Operation *lhsFalse = create(
              bitXor.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          emitCopy(bitXor.getLoc(), falseValue, result);
          emitPush(bitXor.getLoc(), rhs);
          Operation *rhsFalse = create(
              bitXor.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          Operation *done = emitJump(bitXor.getLoc(), 0);
          rhsFalse->setAttr("target", builder.getI64IntegerAttr(
                                          static_cast<int64_t>(address)));
          emitPush(bitXor.getLoc(), one);
          emitPush(bitXor.getLoc(), one);
          emitPush(bitXor.getLoc(), result);
          emitExtern(bitXor.getLoc(),
                     "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                     "SystemBoolean");
          auto doneAddress =
              builder.getI64IntegerAttr(static_cast<int64_t>(address));
          lhsFalse->setAttr("target", doneAddress);
          done->setAttr("target", doneAddress);
          continue;
        }
        if (auto comparison = dyn_cast<arith::CmpIOp>(operation);
            comparison && comparison.getLhs().getType().isInteger(1)) {
          if (comparison.getPredicate() != arith::CmpIPredicate::eq &&
              comparison.getPredicate() != arith::CmpIPredicate::ne)
            return comparison.emitError(
                "boolean Udon comparison supports only equality and "
                "inequality");
          std::string lhs = valueSlots.lookup(comparison.getLhs());
          std::string rhs = valueSlots.lookup(comparison.getRhs());
          std::string result = valueSlots.lookup(comparison.getResult());
          if (lhs.empty() || rhs.empty() || result.empty())
            return comparison.emitError(
                "boolean comparison has missing Udon heap slots");

          // Udon has no guaranteed Boolean equality extern. Compute eq/ne
          // with Boolean control flow, materializing true through the stable
          // Int32 equality extern already used for i1 constants.
          std::string falseValue = immutableSlot("SystemBoolean", "null");
          std::string one = immutableSlot("SystemInt32", "1");
          emitCopy(comparison.getLoc(), rhs, result);
          emitPush(comparison.getLoc(), lhs);
          Operation *lhsFalse = create(
              comparison.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          SmallVector<Operation *> done;
          bool equality = comparison.getPredicate() == arith::CmpIPredicate::eq;
          if (equality) {
            done.push_back(emitJump(comparison.getLoc(), 0));
            lhsFalse->setAttr("target", builder.getI64IntegerAttr(
                                            static_cast<int64_t>(address)));
          }
          emitCopy(comparison.getLoc(), falseValue, result);
          emitPush(comparison.getLoc(), rhs);
          Operation *rhsFalse = create(
              comparison.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          done.push_back(emitJump(comparison.getLoc(), 0));
          rhsFalse->setAttr("target", builder.getI64IntegerAttr(
                                          static_cast<int64_t>(address)));
          emitPush(comparison.getLoc(), one);
          emitPush(comparison.getLoc(), one);
          emitPush(comparison.getLoc(), result);
          emitExtern(comparison.getLoc(),
                     "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                     "SystemBoolean");
          auto doneAddress =
              builder.getI64IntegerAttr(static_cast<int64_t>(address));
          if (!equality)
            lhsFalse->setAttr("target", doneAddress);
          for (Operation *jump : done)
            jump->setAttr("target", doneAddress);
          continue;
        }
        if (auto comparison = dyn_cast<arith::CmpFOp>(operation);
            comparison &&
            comparison.getPredicate() == arith::CmpFPredicate::UNO) {
          std::string lhs = valueSlots.lookup(comparison.getLhs());
          std::string rhs = valueSlots.lookup(comparison.getRhs());
          std::string result = valueSlots.lookup(comparison.getResult());
          if (lhs.empty() || rhs.empty() || result.empty() ||
              !comparison.getLhs().getType().isF32())
            return comparison.emitError(
                "unordered float comparison requires allocated f32 slots");
          constexpr StringLiteral lhsNan = "__vrc_cmpf_lhs_nan";
          constexpr StringLiteral rhsNan = "__vrc_cmpf_rhs_nan";
          addSlot(lhsNan, "SystemBoolean", "null", false);
          addSlot(rhsNan, "SystemBoolean", "null", false);
          auto emitIsNan = [&](StringRef value, StringRef destination) {
            emitPush(comparison.getLoc(), value);
            emitPush(comparison.getLoc(), value);
            emitPush(comparison.getLoc(), destination);
            emitExtern(comparison.getLoc(),
                       "SystemSingle.__op_Inequality__SystemSingle_"
                       "SystemSingle__SystemBoolean");
          };
          emitIsNan(lhs, lhsNan);
          emitIsNan(rhs, rhsNan);
          emitCopy(comparison.getLoc(), lhsNan, result);
          emitPush(comparison.getLoc(), lhsNan);
          Operation *useRhs = create(
              comparison.getLoc(), vm::JumpIfFalseOp::getOperationName(),
              {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
          address += 8;
          Operation *done = emitJump(comparison.getLoc(), 0);
          useRhs->setAttr("target", builder.getI64IntegerAttr(
                                        static_cast<int64_t>(address)));
          emitCopy(comparison.getLoc(), rhsNan, result);
          done->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(address)));
          continue;
        }
        if (auto comparison = dyn_cast<arith::CmpIOp>(operation);
            comparison &&
            (comparison.getPredicate() == arith::CmpIPredicate::ult ||
             comparison.getPredicate() == arith::CmpIPredicate::ule ||
             comparison.getPredicate() == arith::CmpIPredicate::ugt ||
             comparison.getPredicate() == arith::CmpIPredicate::uge)) {
          Type type = comparison.getLhs().getType();
          if (!type.isInteger(32) && !type.isInteger(64))
            return comparison.emitError(
                "unsigned Udon comparison supports only i32/i64");
          std::string lhs = valueSlots.lookup(comparison.getLhs());
          std::string rhs = valueSlots.lookup(comparison.getRhs());
          std::string result = valueSlots.lookup(comparison.getResult());
          if (lhs.empty() || rhs.empty() || result.empty())
            return comparison.emitError(
                "unsigned comparison has missing Udon heap slots");
          StringRef systemType =
              type.isInteger(64) ? "SystemInt64" : "SystemInt32";
          std::string mask;
          if (type.isInteger(64)) {
            mask = "__vrc_unsigned_cmp_sign_i64";
            addSlot(mask, systemType, "null", false);
            emitI64Constant(comparison.getLoc(), llvm::APInt::getSignMask(64),
                            mask);
          } else {
            mask = "__vrc_unsigned_cmp_sign_i32";
            addSlot(mask, systemType, "null", false);
            // The assembler cannot spell the minimum SystemInt32.
            emitPush(comparison.getLoc(), immutableSlot("SystemInt32", "1"));
            emitPush(comparison.getLoc(), immutableSlot("SystemInt32", "31"));
            emitPush(comparison.getLoc(), mask);
            emitExtern(comparison.getLoc(),
                       "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                       "SystemInt32");
          }
          std::string adjustedLhs = type.isInteger(64)
                                        ? "__vrc_unsigned_cmp_lhs_i64"
                                        : "__vrc_unsigned_cmp_lhs_i32";
          std::string adjustedRhs = type.isInteger(64)
                                        ? "__vrc_unsigned_cmp_rhs_i64"
                                        : "__vrc_unsigned_cmp_rhs_i32";
          addSlot(adjustedLhs, systemType, "null", false);
          addSlot(adjustedRhs, systemType, "null", false);
          auto adjust = [&](StringRef source, StringRef destination) {
            emitPush(comparison.getLoc(), source);
            emitPush(comparison.getLoc(), mask);
            emitPush(comparison.getLoc(), destination);
            emitExtern(comparison.getLoc(),
                       (systemType + ".__op_LogicalXor__" + systemType + "_" +
                        systemType + "__" + systemType)
                           .str());
          };
          adjust(lhs, adjustedLhs);
          adjust(rhs, adjustedRhs);
          StringRef comparisonName;
          switch (comparison.getPredicate()) {
          case arith::CmpIPredicate::ult:
            comparisonName = "LessThan";
            break;
          case arith::CmpIPredicate::ule:
            comparisonName = "LessThanOrEqual";
            break;
          case arith::CmpIPredicate::ugt:
            comparisonName = "GreaterThan";
            break;
          case arith::CmpIPredicate::uge:
            comparisonName = "GreaterThanOrEqual";
            break;
          default:
            llvm_unreachable("handled unsigned comparison predicate");
          }
          emitPush(comparison.getLoc(), adjustedLhs);
          emitPush(comparison.getLoc(), adjustedRhs);
          emitPush(comparison.getLoc(), result);
          emitExtern(comparison.getLoc(),
                     (systemType + ".__op_" + comparisonName + "__" +
                      systemType + "_" + systemType + "__SystemBoolean")
                         .str());
          continue;
        }
        if (isa<arith::DivUIOp, arith::RemUIOp>(operation)) {
          if (!operation.getOperand(0).getType().isInteger(32))
            return operation.emitError(
                "unsigned Udon division/remainder currently requires i32");
          std::string lhs = valueSlots.lookup(operation.getOperand(0));
          std::string rhs = valueSlots.lookup(operation.getOperand(1));
          std::string result = valueSlots.lookup(operation.getResult(0));
          if (lhs.empty() || rhs.empty() || result.empty())
            return operation.emitError(
                "unsigned division/remainder has missing Udon heap slots");
          if (failed(emitUnsignedDivRem(operation.getLoc(), lhs, rhs, result,
                                        isa<arith::RemUIOp>(operation))))
            return operation.emitError(
                "failed to lower unsigned division/remainder");
          continue;
        }
        StringRef signature = binaryExtern(&operation);
        if (auto comparison = dyn_cast<host::RefCmpOp>(operation))
          signature = comparison.getPredicate() == "eq"
                          ? "SystemObject.__op_Equality__SystemObject_"
                            "SystemObject__SystemBoolean"
                          : "SystemObject.__op_Inequality__SystemObject_"
                            "SystemObject__SystemBoolean";
        if (auto comparison = dyn_cast<arith::CmpIOp>(operation))
          signature = comparisonExtern(comparison);
        if (auto comparison = dyn_cast<arith::CmpFOp>(operation))
          signature = comparisonExtern(comparison);
        if (signature.empty())
          if (auto comparison = dyn_cast<arith::CmpFOp>(operation))
            return comparison.emitError()
                   << "unsupported floating comparison predicate "
                   << arith::stringifyCmpFPredicate(comparison.getPredicate());
        if (signature.empty() || operation.getNumOperands() != 2 ||
            operation.getNumResults() != 1)
          return operation.emitError()
                 << "operation " << operation.getName()
                 << " is not in the initial scalar Udon extern legalization "
                    "set";
        auto lhs = valueSlots.find(operation.getOperand(0));
        auto rhs = valueSlots.find(operation.getOperand(1));
        if (lhs == valueSlots.end() || rhs == valueSlots.end())
          return operation.emitError("operand has no allocated Udon heap slot");
        std::string result = valueSlots.lookup(operation.getResult(0));
        std::string rhsSlot = rhs->second;
        if (isa<arith::ShLIOp, arith::ShRSIOp>(operation) &&
            operation.getOperand(1).getType().isInteger(64))
          rhsSlot = i64ShiftAmount(operation.getLoc(), operation.getOperand(1),
                                   rhsSlot);
        emitPush(operation.getLoc(), lhs->second);
        emitPush(operation.getLoc(), rhsSlot);
        emitPush(operation.getLoc(), result);
        emitExtern(operation.getLoc(), signature);
      }
    }
    for (auto [jump, target] : relocations) {
      auto found = blockAddresses.find(target);
      if (found == blockAddresses.end())
        return jump->emitError("branch target is outside the lowered function");
      jump->setAttr("target", builder.getI64IntegerAttr(
                                  static_cast<int64_t>(found->second)));
    }
    return success();
  }

  void addSlot(StringRef name, StringRef type, StringRef initial,
               bool isPublic) {
    if (llvm::any_of(slots,
                     [&](const Slot &slot) { return slot.name == name; }))
      return;
    if (type == "SystemInt64" && initial == "0")
      initial = "null";
    slots.push_back({name.str(), type.str(), initial.str(), isPublic});
  }

  std::string materializeImmutableSlot(StringRef type, StringRef initial) {
    std::string key = (type + "\n" + initial).str();
    auto found = immutableSlots.find(key);
    if (found != immutableSlots.end())
      return found->second;
    std::string name =
        "__vrc_constant_" + std::to_string(sharedConstantIndex++);
    addSlot(name, type, initial, false);
    immutableSlots.try_emplace(key, name);
    return name;
  }

  std::string immutableSlot(StringRef type, StringRef initial) {
    int64_t value = 0;
    if (type == "SystemInt32" && !initial.getAsInteger(10, value) &&
        llvm::isInt<32>(value))
      return requestResidentI32Literal(value, "backend", "lowering_i32");
    return materializeImmutableSlot(type, initial);
  }

  std::string requestResidentLiteral(Type logicalType, Attribute value,
                                     StringRef initial, StringRef origin,
                                     StringRef kind) {
    HostLiteralKey key = getHostLiteralKey(logicalType, value);
    auto slot = residentLiteralSlots.find(key.id);
    if (slot == residentLiteralSlots.end()) {
      auto allocated = allocatorResidentSlots.find(key.id);
      std::string name;
      if (allocated != allocatorResidentSlots.end()) {
        name = allocated->second;
        addSlot(name, key.physicalType, initial, false);
      } else {
        name = materializeImmutableSlot(key.physicalType, initial);
      }
      slot = residentLiteralSlots.try_emplace(key.id, std::move(name)).first;
    }
    recordResidentLiteral(logicalType, value, slot->second, origin, kind);
    return slot->second;
  }

  void recordResidentLiteral(Type logicalType, Attribute value, StringRef slot,
                             StringRef origin, StringRef kind) {
    HostLiteralKey key = getHostLiteralKey(logicalType, value);
    residentLiteralSlots.try_emplace(key.id, slot.str());
    std::string requestId = (origin + "\n" + kind + "\n" + key.id).str();
    auto [found, inserted] = residentLiteralRequests.try_emplace(
        requestId,
        ResidentLiteralRequest{key, origin.str(), kind.str(), slot.str()});
    ++found->second.useCount;
  }

  std::string requestResidentI32Literal(int64_t value, StringRef origin,
                                        StringRef kind) {
    auto attribute = builder.getI32IntegerAttr(value);
    return requestResidentLiteral(builder.getI32Type(), attribute,
                                  std::to_string(value), origin, kind);
  }

  std::string loadUnityBufferAtIndex(Location location, StringRef index,
                                     StringRef prefix) {
    if (unityBufferPool.empty())
      return {};
    std::string selected = (prefix + "_texture").str();
    addSlot(selected, "UnityEngineRenderTexture", "null", false);
    emitPush(location, "__udoncl_buffer_pool");
    emitPush(location, index);
    emitPush(location, selected);
    emitExtern(location, "SystemObjectArray.__Get__SystemInt32__SystemObject");
    return selected;
  }

  std::string loadUnityBufferFromHeapSlot(Location location, StringRef heapSlot,
                                          StringRef prefix) {
    auto entry = llvm::find_if(unityBufferPool, [&](const auto &candidate) {
      return candidate.heapSlot == heapSlot;
    });
    if (entry == unityBufferPool.end())
      return {};
    return loadUnityBufferAtIndex(
        location,
        requestResidentI32Literal(entry->index, "backend",
                                  "unity_buffer_pool_index"),
        prefix);
  }

  std::string selectUnityBuffer(Location location, StringRef token,
                                StringRef prefix) {
    if (unityBufferPool.empty())
      return {};
    std::string index = (prefix + "_index").str();
    addSlot(index, "SystemInt32", "-1", false);
    emitPush(location, token);
    emitPush(location, immutableSlot("SystemInt32", "1"));
    emitPush(location, index);
    emitExtern(location,
               "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
               "SystemInt32");
    return loadUnityBufferAtIndex(location, index, prefix);
  }

  void emitUnityBufferToken(Location location, StringRef logicalId,
                            StringRef token) {
    emitCopy(location, immutableSlot("SystemInt32", "0"), token);
    SmallVector<Operation *> done;
    for (const auto &entry : unityBufferPool) {
      std::string id;
      if (rematerializedUnityBufferIds.contains(entry.id)) {
        constexpr StringLiteral accumulator = "__vrc_return_address_i32";
        addSlot(accumulator, "SystemInt32", "0", false);
        emitI32Literal(location, static_cast<uint32_t>(entry.id), accumulator);
        id = accumulator.str();
      } else {
        id = requestResidentI32Literal(entry.id, "backend", "unity_buffer_id");
      }
      constexpr StringLiteral matches = "__vrc_unity_buffer_matches";
      addSlot(matches, "SystemBoolean", "null", false);
      emitPush(location, logicalId);
      emitPush(location, id);
      emitPush(location, matches);
      emitExtern(location,
                 "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                 "SystemBoolean");
      emitPush(location, matches);
      Operation *next = create(
          location, vm::JumpIfFalseOp::getOperationName(),
          {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
      address += 8;
      emitCopy(location,
               requestResidentI32Literal(entry.index + 1, "backend",
                                         "unity_buffer_token"),
               token);
      done.push_back(emitJump(location, 0));
      next->setAttr("target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    }
    for (Operation *jump : done)
      jump->setAttr("target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
  }

  std::string selectUnityReadableBuffer(Location location, StringRef token,
                                        StringRef prefix) {
    if (unityBufferPool.empty())
      return {};
    (void)prefix;
    constexpr StringLiteral selected = "__udoncl_readable_texture";
    constexpr StringLiteral isStatic = "__udoncl_readable_is_static";
    addSlot("__udoncl_static_tensors", "UnityEngineTexture2DArray", "null",
            true);
    addSlot(selected, "UnityEngineTexture", "null", false);
    addSlot(isStatic, "SystemBoolean", "null", false);
    emitPush(location, token);
    emitPush(location, immutableSlot("SystemInt32", "0"));
    emitPush(location, isStatic);
    emitExtern(location, "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    emitPush(location, isStatic);
    Operation *dynamic =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;

    constexpr StringLiteral index = "__udoncl_readable_static_index";
    constexpr StringLiteral loaded = "__udoncl_readable_static_texture";
    addSlot(index, "SystemInt32", "0", false);
    addSlot(loaded, "UnityEngineTexture2D", "null", false);
    emitPush(location, immutableSlot("SystemInt32", "-1"));
    emitPush(location, token);
    emitPush(location, index);
    emitExtern(location,
               "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, "__udoncl_static_tensors");
    emitPush(location, index);
    emitPush(location, loaded);
    emitExtern(location, "UnityEngineTexture2DArray.__Get__SystemInt32__"
                         "UnityEngineTexture2D");
    emitCopy(location, loaded, selected);
    Operation *done = emitJump(location, 0);

    dynamic->setAttr("target",
                     builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    std::string dynamicTexture =
        selectUnityBuffer(location, token, "__udoncl_readable_dynamic");
    if (dynamicTexture.empty())
      return {};
    emitCopy(location, dynamicTexture, selected);
    done->setAttr("target",
                  builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    return selected.str();
  }

  void emitReturnAddress(Location location, StringRef result,
                         Operation *callSite = nullptr) {
    if (callSite) {
      auto cached = cachedReturnAddressSlots.find(callSite);
      if (cached != cachedReturnAddressSlots.end()) {
        constexpr uint64_t copyBytes = 20;
        constexpr uint64_t jumpBytes = 8;
        uint64_t continuation = address + copyBytes + jumpBytes;
        addSlot(cached->second, "SystemUInt32", std::to_string(continuation),
                false);
        emitCopy(location, cached->second, result);
        return;
      }
    }
    // Udon has no immediate PUSH. Materialize the continuation with a fixed
    // four-byte instruction sequence so its value can account for the exact
    // sequence length without reserving one Udon Heap slot per call site.
    // Each byte costs four PUSH/PUSH/PUSH/EXTERN groups (128 bytes), preceded
    // by a 20-byte zero copy and followed by a 24-byte i32 -> u32 conversion.
    constexpr uint64_t materializationBytes = 20 + 4 * 128 + 24;
    constexpr uint64_t jumpBytes = 8;
    uint64_t continuation = address + materializationBytes + jumpBytes;
    assert(continuation <= UINT32_MAX && "Udon return address exceeds 32 bits");

    constexpr StringLiteral accumulator = "__vrc_return_address_i32";
    constexpr StringLiteral highScratch = "__vrc_return_address_high";
    constexpr StringLiteral byteScratch = "__vrc_return_address_byte";
    constexpr StringLiteral shiftedScratch = "__vrc_return_address_shifted";
    addSlot(accumulator, "SystemInt32", "0", false);
    addSlot(highScratch, "SystemInt32", "0", false);
    addSlot(byteScratch, "SystemInt32", "0", false);
    addSlot(shiftedScratch, "SystemInt32", "0", false);
    std::string zero = immutableSlot("SystemInt32", "0");
    std::string nibbleShift = immutableSlot("SystemInt32", "4");
    emitCopy(location, zero, accumulator);
    for (unsigned byteIndex = 0; byteIndex < 4; ++byteIndex) {
      uint8_t byte = static_cast<uint8_t>(continuation >> (byteIndex * 8));
      std::string high =
          immutableSlot("SystemInt32", std::to_string(byte >> 4));
      std::string low = immutableSlot("SystemInt32", std::to_string(byte & 15));
      std::string shift =
          immutableSlot("SystemInt32", std::to_string(byteIndex * 8));
      emitPush(location, high);
      emitPush(location, nibbleShift);
      emitPush(location, highScratch);
      emitExtern(location,
                 "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                 "SystemInt32");
      emitPush(location, highScratch);
      emitPush(location, low);
      emitPush(location, byteScratch);
      emitExtern(location,
                 "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                 "SystemInt32");
      emitPush(location, byteScratch);
      emitPush(location, shift);
      emitPush(location, shiftedScratch);
      emitExtern(location,
                 "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                 "SystemInt32");
      emitPush(location, accumulator);
      emitPush(location, shiftedScratch);
      emitPush(location, accumulator);
      emitExtern(location,
                 "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__"
                 "SystemInt32");
    }
    emitPush(location, accumulator);
    emitPush(location, result);
    emitExtern(location, "SystemConvert.__ToUInt32__SystemInt32__SystemUInt32");
    assert(address + jumpBytes == continuation &&
           "return address materialization length changed");
  }

  void emitI32Literal(Location location, uint64_t value, StringRef result) {
    assert(value <= UINT32_MAX && "i32 literal exceeds 32 bits");
    unsigned highestNibble = 0;
    for (unsigned nibble = 1; nibble < 8; ++nibble)
      if ((value >> (nibble * 4)) & 15)
        highestNibble = nibble;
    emitCopy(location,
             immutableSlot("SystemInt32",
                           std::to_string((value >> (highestNibble * 4)) & 15)),
             result);
    // A run of zero nibbles is one shift by the width of the whole run.
    unsigned pendingShift = 0;
    auto flushShift = [&] {
      if (!pendingShift)
        return;
      emitPush(location, result);
      emitPush(location,
               immutableSlot("SystemInt32", std::to_string(pendingShift)));
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                 "SystemInt32");
      pendingShift = 0;
    };
    for (unsigned nibble = highestNibble; nibble-- > 0;) {
      pendingShift += 4;
      uint64_t digit = (value >> (nibble * 4)) & 15;
      if (!digit)
        continue;
      flushShift();
      emitPush(location, result);
      emitPush(location, immutableSlot("SystemInt32", std::to_string(digit)));
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__"
                 "SystemInt32");
    }
    flushShift();
  }

  void emitRawAddress(Location location, uint64_t address, StringRef result) {
    auto closest = cachedRawGlobalBases.end();
    uint64_t closestDistance = UINT64_MAX;
    for (auto candidate = cachedRawGlobalBases.begin();
         candidate != cachedRawGlobalBases.end(); ++candidate) {
      uint64_t distance = candidate->first > address
                              ? candidate->first - address
                              : address - candidate->first;
      if (distance < closestDistance) {
        closest = candidate;
        closestDistance = distance;
      }
    }
    // A nearby cached address is cheaper than rebuilding a multi-byte raw
    // address and needs no additional Udon Heap slot.
    if (closest == cachedRawGlobalBases.end() || closestDistance > UINT16_MAX) {
      emitI32Literal(location, address, result);
      return;
    }
    constexpr StringLiteral delta = "__vrc_return_address_i32";
    addSlot(delta, "SystemInt32", "0", false);
    emitCopy(location, closest->second, result);
    emitI32Literal(location, closestDistance, delta);
    emitPush(location, result);
    emitPush(location, delta);
    emitPush(location, result);
    emitExtern(location,
               closest->first <= address
                   ? "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                     "SystemInt32"
                   : "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
                     "SystemInt32");
  }

  void emitI64Constant(Location location, const llvm::APInt &value,
                       StringRef result) {
    constexpr StringLiteral wide = "__vrc_i64_scratch_0";
    constexpr StringLiteral toInt64 =
        "SystemConvert.__ToInt64__SystemInt32__SystemInt64";
    constexpr StringLiteral leftShift =
        "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__SystemInt64";
    // The SDK assembler has no SystemInt64 literal and cannot spell the
    // minimum SystemInt32, so every other SystemInt32 literal is a seed.
    auto seed = [&](int64_t word) {
      return immutableSlot("SystemInt32", std::to_string(word));
    };
    auto isSeed = [](int64_t word) {
      return llvm::isInt<32>(word) && word != INT32_MIN;
    };
    auto widen = [&](int64_t word, StringRef destination) {
      emitPush(location, seed(word));
      emitPush(location, destination);
      emitExtern(location, toInt64);
    };
    auto shiftInPlace = [&](StringRef slot, unsigned amount) {
      emitPush(location, slot);
      emitPush(location, seed(amount));
      emitPush(location, slot);
      emitExtern(location, leftShift);
    };
    // A sign-extended word, optionally shifted left: one or two externs.
    unsigned trailingZeros = value.isZero() ? 0 : value.countr_zero();
    int64_t shiftedWord = value.ashr(trailingZeros).getSExtValue();
    if (isSeed(value.getSExtValue())) {
      widen(value.getSExtValue(), result);
      return;
    }
    if (isSeed(shiftedWord)) {
      widen(shiftedWord, result);
      shiftInPlace(result, trailingZeros);
      return;
    }
    // Two words. Widening the low word sign-extends it, which flips every
    // high bit when the low word is negative; the high word is complemented
    // up front so that the exclusive OR restores it.
    int64_t low = static_cast<int32_t>(value.extractBitsAsZExtValue(32, 0));
    int64_t high = static_cast<int32_t>(value.extractBitsAsZExtValue(32, 32));
    if (low < 0)
      high = static_cast<int32_t>(~static_cast<uint32_t>(high));
    if (isSeed(low) && isSeed(high)) {
      addSlot(wide, "SystemInt64", "null", false);
      widen(high, result);
      shiftInPlace(result, 32);
      widen(low, wide);
      emitPush(location, result);
      emitPush(location, wide);
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt64.__op_LogicalXor__SystemInt64_SystemInt64__"
                 "SystemInt64");
      return;
    }
    // A word equal to the minimum SystemInt32: assemble the non-zero bytes.
    addSlot(wide, "SystemInt64", "null", false);
    bool first = true;
    for (unsigned byteIndex = 0; byteIndex < 8; ++byteIndex) {
      uint64_t byteValue = value.extractBitsAsZExtValue(8, byteIndex * 8);
      if (!byteValue)
        continue;
      StringRef component = first ? result : StringRef(wide);
      widen(static_cast<int64_t>(byteValue), component);
      if (byteIndex)
        shiftInPlace(component, byteIndex * 8);
      if (!first) {
        emitPush(location, result);
        emitPush(location, component);
        emitPush(location, result);
        emitExtern(location,
                   "SystemInt64.__op_LogicalOr__SystemInt64_SystemInt64__"
                   "SystemInt64");
      }
      first = false;
    }
  }

  void emitByteLiteral(Location location, uint8_t value, StringRef result) {
    uint8_t high = value >> 4;
    uint8_t low = value & 15;
    auto nibbleSlot = [&](uint8_t nibble) {
      return immutableSlot("SystemInt32", std::to_string(nibble));
    };
    std::string lowSlot = nibbleSlot(low);
    if (!high) {
      emitCopy(location, lowSlot, result);
      return;
    }
    std::string highSlot = nibbleSlot(high);
    std::string shift = immutableSlot("SystemInt32", "4");
    constexpr StringLiteral shifted = "__vrc_byte_literal_shifted";
    addSlot(shifted, "SystemInt32", "0", false);
    emitPush(location, highSlot);
    emitPush(location, shift);
    emitPush(location, shifted);
    emitExtern(location, "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                         "SystemInt32");
    if (!low) {
      emitCopy(location, shifted, result);
      return;
    }
    emitPush(location, shifted);
    emitPush(location, lowSlot);
    emitPush(location, result);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
  }

  /// Returns a SystemInt32 slot holding the i64 shift `amount`, whose slot is
  /// `amountSlot`. The SystemInt64 shift externs take a SystemInt32 amount.
  /// An amount of 64 or more makes the shift poison, so converting with the
  /// range-checked SystemConvert.ToInt32 is exact on every defined execution.
  std::string i64ShiftAmount(Location location, Value amount,
                             StringRef amountSlot) {
    llvm::APInt constant;
    if (matchPattern(amount, m_ConstantInt(&constant)) && constant.ult(64))
      return immutableSlot("SystemInt32",
                           std::to_string(constant.getZExtValue()));
    constexpr StringLiteral narrow = "__vrc_i64_shift_amount";
    addSlot(narrow, "SystemInt32", "0", false);
    emitPush(location, amountSlot);
    emitPush(location, narrow);
    emitExtern(location, "SystemConvert.__ToInt32__SystemInt64__SystemInt32");
    return narrow.str();
  }

  LogicalResult emitUnsignedDivRem(Location location, StringRef lhs,
                                   StringRef rhs, StringRef result,
                                   bool remainder) {
    constexpr StringLiteral offset = "__vrc_unsigned_div_offset";
    constexpr StringLiteral widened = "__vrc_unsigned_div_widened";
    constexpr StringLiteral adjusted = "__vrc_unsigned_div_adjusted";
    constexpr StringLiteral negative = "__vrc_unsigned_div_negative";
    constexpr StringLiteral unsignedLhs = "__vrc_unsigned_div_lhs";
    constexpr StringLiteral unsignedRhs = "__vrc_unsigned_div_rhs";
    constexpr StringLiteral unsignedQuotient = "__vrc_unsigned_div_quotient";
    constexpr StringLiteral quotientWide = "__vrc_unsigned_div_quotient_wide";
    constexpr StringLiteral signedQuotient =
        "__vrc_unsigned_div_signed_quotient";
    constexpr StringLiteral aboveSignedMax =
        "__vrc_unsigned_div_above_signed_max";
    constexpr StringLiteral signedMaxWide =
        "__vrc_unsigned_div_signed_max_wide";
    addSlot(offset, "SystemInt64", "null", false);
    addSlot(widened, "SystemInt64", "null", false);
    addSlot(adjusted, "SystemInt64", "null", false);
    addSlot(negative, "SystemBoolean", "null", false);
    addSlot(unsignedLhs, "SystemUInt32", "0", false);
    addSlot(unsignedRhs, "SystemUInt32", "0", false);
    addSlot(unsignedQuotient, "SystemUInt32", "0", false);
    addSlot(quotientWide, "SystemInt64", "null", false);
    addSlot(signedQuotient, "SystemInt64", "null", false);
    addSlot(aboveSignedMax, "SystemBoolean", "null", false);
    addSlot(signedMaxWide, "SystemInt64", "null", false);
    emitI64Constant(location, llvm::APInt(64, uint64_t{1} << 32), offset);

    std::string zero = immutableSlot("SystemInt32", "0");
    auto toUnsigned = [&](StringRef source, StringRef destination) {
      emitPush(location, source);
      emitPush(location, widened);
      emitExtern(location, "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
      emitPush(location, source);
      emitPush(location, zero);
      emitPush(location, negative);
      emitExtern(location,
                 "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                 "SystemBoolean");
      emitPush(location, negative);
      Operation *nonnegative = create(
          location, vm::JumpIfFalseOp::getOperationName(),
          {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
      address += 8;
      emitPush(location, widened);
      emitPush(location, offset);
      emitPush(location, adjusted);
      emitExtern(location,
                 "SystemInt64.__op_Addition__SystemInt64_SystemInt64__"
                 "SystemInt64");
      emitCopy(location, adjusted, widened);
      nonnegative->setAttr(
          "target", builder.getI64IntegerAttr(static_cast<int64_t>(address)));
      emitPush(location, widened);
      emitPush(location, destination);
      emitExtern(location,
                 "SystemConvert.__ToUInt32__SystemInt64__SystemUInt32");
    };
    toUnsigned(lhs, unsignedLhs);
    toUnsigned(rhs, unsignedRhs);
    emitPush(location, unsignedLhs);
    emitPush(location, unsignedRhs);
    emitPush(location, unsignedQuotient);
    emitExtern(location,
               "SystemUInt32.__op_Division__SystemUInt32_SystemUInt32__"
               "SystemUInt32");

    emitPush(location, unsignedQuotient);
    emitPush(location, quotientWide);
    emitExtern(location, "SystemConvert.__ToInt64__SystemUInt32__SystemInt64");
    std::string signedMax = immutableSlot("SystemInt32", "2147483647");
    emitPush(location, signedMax);
    emitPush(location, signedMaxWide);
    emitExtern(location, "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
    emitPush(location, quotientWide);
    emitPush(location, signedMaxWide);
    emitPush(location, aboveSignedMax);
    emitExtern(location,
               "SystemInt64.__op_GreaterThan__SystemInt64_SystemInt64__"
               "SystemBoolean");
    emitCopy(location, quotientWide, signedQuotient);
    emitPush(location, aboveSignedMax);
    Operation *fitsSigned =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    emitPush(location, quotientWide);
    emitPush(location, offset);
    emitPush(location, signedQuotient);
    emitExtern(location,
               "SystemInt64.__op_Subtraction__SystemInt64_SystemInt64__"
               "SystemInt64");
    fitsSigned->setAttr(
        "target", builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    constexpr StringLiteral quotient = "__vrc_unsigned_div_quotient_i32";
    addSlot(quotient, "SystemInt32", "0", false);
    emitPush(location, signedQuotient);
    emitPush(location, quotient);
    emitExtern(location, "SystemConvert.__ToInt32__SystemInt64__SystemInt32");
    if (!remainder) {
      emitCopy(location, quotient, result);
      return success();
    }
    constexpr StringLiteral product = "__vrc_unsigned_div_product";
    addSlot(product, "SystemInt32", "0", false);
    emitPush(location, quotient);
    emitPush(location, rhs);
    emitPush(location, product);
    emitExtern(location,
               "SystemInt32.__op_Multiplication__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, lhs);
    emitPush(location, product);
    emitPush(location, result);
    emitExtern(location,
               "SystemInt32.__op_Subtraction__SystemInt32_SystemInt32__"
               "SystemInt32");
    return success();
  }

  void emitRawWordIndex(Location location, StringRef byteAddress,
                        StringRef result) {
    std::string shift = immutableSlot("SystemInt32", "2");
    emitPush(location, byteAddress);
    emitPush(location, shift);
    emitPush(location, result);
    emitExtern(location,
               "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
               "SystemInt32");
  }

  /// Returns the slot holding the raw-heap word index of `byteAddress`, plus
  /// `wordOffset` words. A compile-time address is a literal; any other one is
  /// shifted, and offset, into `scratch`.
  std::string rawWordIndex(Location location, StringRef byteAddress,
                           StringRef scratch,
                           std::optional<uint64_t> staticAddress,
                           unsigned wordOffset = 0) {
    if (staticAddress)
      return immutableSlot("SystemInt32",
                           std::to_string(*staticAddress / 4 + wordOffset));
    if (!wordOffset) {
      emitRawWordIndex(location, byteAddress, scratch);
      return scratch.str();
    }
    // The caller already holds the index of the first word in `scratch`.
    emitPush(location, scratch);
    emitPush(location,
             immutableSlot("SystemInt32", std::to_string(wordOffset)));
    emitPush(location, scratch);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
    return scratch.str();
  }

  /// A byte of the Byte heap, zero-extended in its SystemInt32 slot like a
  /// raw i8 load, or, for an i1 `result`, whether it is nonzero, like a raw
  /// i1 load.
  void emitByteHeapLoad(Location location, StringRef address, StringRef result,
                        bool boolean) {
    addSlot(byteHeapByteSlot, "SystemByte", "null", false);
    if (boolean)
      addSlot(byteHeapMaskedSlot, "SystemInt32", "0", false);
    emitPush(location, byteHeapSlot);
    emitPush(location, address);
    emitPush(location, byteHeapByteSlot);
    emitExtern(location, "SystemByteArray.__Get__SystemInt32__SystemByte");
    emitPush(location, byteHeapByteSlot);
    emitPush(location, boolean ? StringRef(byteHeapMaskedSlot) : result);
    emitExtern(location, "SystemConvert.__ToInt32__SystemByte__SystemInt32");
    if (!boolean)
      return;
    emitPush(location, byteHeapMaskedSlot);
    emitPush(location, immutableSlot("SystemInt32", "0"));
    emitPush(location, result);
    emitExtern(location,
               "SystemInt32.__op_Inequality__SystemInt32_SystemInt32__"
               "SystemBoolean");
  }

  /// The low 8 bits of `value` into the Byte heap, or for an i1 `value` 1 or
  /// 0, like a raw i1 store. Convert.ToByte is checked and halts the VM out
  /// of range, so the value is masked first.
  void emitByteHeapStore(Location location, StringRef address, StringRef value,
                         bool boolean) {
    addSlot(byteHeapByteSlot, "SystemByte", "null", false);
    addSlot(byteHeapMaskedSlot, "SystemInt32", "0", false);
    if (boolean) {
      emitCopy(location, immutableSlot("SystemInt32", "0"), byteHeapMaskedSlot);
      emitPush(location, value);
      Operation *done = create(
          location, vm::JumpIfFalseOp::getOperationName(),
          {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
      this->address += 8;
      emitCopy(location, immutableSlot("SystemInt32", "1"), byteHeapMaskedSlot);
      done->setAttr("target", builder.getI64IntegerAttr(
                                  static_cast<int64_t>(this->address)));
    } else {
      emitPush(location, value);
      emitPush(location, immutableSlot("SystemInt32", "255"));
      emitPush(location, byteHeapMaskedSlot);
      emitExtern(location,
                 "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                 "SystemInt32");
    }
    emitPush(location, byteHeapMaskedSlot);
    emitPush(location, byteHeapByteSlot);
    emitExtern(location, "SystemConvert.__ToByte__SystemInt32__SystemByte");
    emitPush(location, byteHeapSlot);
    emitPush(location, address);
    emitPush(location, byteHeapByteSlot);
    emitExtern(location,
               "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid");
  }

  /// An element of the UInt16 heap, zero-extended in its SystemInt32 slot
  /// like a raw i16 load.
  void emitUInt16HeapLoad(Location location, StringRef index,
                          StringRef result) {
    addSlot(uint16HeapValueSlot, "SystemUInt16", "null", false);
    emitPush(location, uint16HeapSlot);
    emitPush(location, index);
    emitPush(location, uint16HeapValueSlot);
    emitExtern(location, "SystemUInt16Array.__Get__SystemInt32__SystemUInt16");
    emitPush(location, uint16HeapValueSlot);
    emitPush(location, result);
    emitExtern(location, "SystemConvert.__ToInt32__SystemUInt16__SystemInt32");
  }

  /// The low 16 bits of `value` into the UInt16 heap. Convert.ToUInt16 is
  /// checked and halts the VM out of range, so the value is masked first.
  void emitUInt16HeapStore(Location location, StringRef index,
                           StringRef value) {
    addSlot(uint16HeapValueSlot, "SystemUInt16", "null", false);
    addSlot(uint16HeapMaskedSlot, "SystemInt32", "0", false);
    emitPush(location, value);
    emitPush(location, immutableSlot("SystemInt32", "65535"));
    emitPush(location, uint16HeapMaskedSlot);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, uint16HeapMaskedSlot);
    emitPush(location, uint16HeapValueSlot);
    emitExtern(location, "SystemConvert.__ToUInt16__SystemInt32__SystemUInt16");
    emitPush(location, uint16HeapSlot);
    emitPush(location, index);
    emitPush(location, uint16HeapValueSlot);
    emitExtern(location,
               "SystemUInt16Array.__Set__SystemInt32_SystemUInt16__SystemVoid");
  }

  void emitPackedByteLoad(Location location, StringRef byteAddress,
                          StringRef result) {
    constexpr StringLiteral wordIndex = "__vrc_raw_byte_load_word_index";
    constexpr StringLiteral byteOffset = "__vrc_raw_byte_load_offset";
    constexpr StringLiteral shift = "__vrc_raw_byte_load_shift";
    constexpr StringLiteral word = "__vrc_raw_byte_load_word";
    constexpr StringLiteral shifted = "__vrc_raw_byte_load_shifted";
    addSlot(wordIndex, "SystemInt32", "0", false);
    addSlot(byteOffset, "SystemInt32", "0", false);
    addSlot(shift, "SystemInt32", "0", false);
    addSlot(word, "SystemInt32", "0", false);
    addSlot(shifted, "SystemInt32", "0", false);
    emitRawWordIndex(location, byteAddress, wordIndex);
    emitPush(location, byteAddress);
    emitPush(location, immutableSlot("SystemInt32", "3"));
    emitPush(location, byteOffset);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, byteOffset);
    emitPush(location, immutableSlot("SystemInt32", "3"));
    emitPush(location, shift);
    emitExtern(location, "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, rawHeapSlot);
    emitPush(location, wordIndex);
    emitPush(location, word);
    emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
    emitPush(location, word);
    emitPush(location, shift);
    emitPush(location, shifted);
    emitExtern(location,
               "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, shifted);
    emitPush(location, immutableSlot("SystemInt32", "255"));
    emitPush(location, result);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
  }

  void emitPackedByteStore(Location location, StringRef byteAddress,
                           StringRef value) {
    constexpr StringLiteral wordIndex = "__vrc_raw_byte_store_word_index";
    constexpr StringLiteral byteOffset = "__vrc_raw_byte_store_offset";
    constexpr StringLiteral shift = "__vrc_raw_byte_store_shift";
    constexpr StringLiteral word = "__vrc_raw_byte_store_word";
    constexpr StringLiteral maskedByte = "__vrc_raw_byte_store_masked_byte";
    constexpr StringLiteral shiftedByte = "__vrc_raw_byte_store_shifted_byte";
    constexpr StringLiteral shiftedMask = "__vrc_raw_byte_store_shifted_mask";
    constexpr StringLiteral inverseMask = "__vrc_raw_byte_store_inverse_mask";
    constexpr StringLiteral clearedWord = "__vrc_raw_byte_store_cleared_word";
    constexpr StringLiteral combined = "__vrc_raw_byte_store_combined";
    for (StringRef slot :
         {wordIndex, byteOffset, shift, word, maskedByte, shiftedByte,
          shiftedMask, inverseMask, clearedWord, combined})
      addSlot(slot, "SystemInt32", "0", false);
    emitRawWordIndex(location, byteAddress, wordIndex);
    emitPush(location, byteAddress);
    emitPush(location, immutableSlot("SystemInt32", "3"));
    emitPush(location, byteOffset);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, byteOffset);
    emitPush(location, immutableSlot("SystemInt32", "3"));
    emitPush(location, shift);
    emitExtern(location, "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, rawHeapSlot);
    emitPush(location, wordIndex);
    emitPush(location, word);
    emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
    emitPush(location, value);
    emitPush(location, immutableSlot("SystemInt32", "255"));
    emitPush(location, maskedByte);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, maskedByte);
    emitPush(location, shift);
    emitPush(location, shiftedByte);
    emitExtern(location, "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, immutableSlot("SystemInt32", "255"));
    emitPush(location, shift);
    emitPush(location, shiftedMask);
    emitExtern(location, "SystemInt32.__op_LeftShift__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, shiftedMask);
    emitPush(location, immutableSlot("SystemInt32", "-1"));
    emitPush(location, inverseMask);
    emitExtern(location,
               "SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, word);
    emitPush(location, inverseMask);
    emitPush(location, clearedWord);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, clearedWord);
    emitPush(location, shiftedByte);
    emitPush(location, combined);
    emitExtern(location, "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, rawHeapSlot);
    emitPush(location, wordIndex);
    emitPush(location, combined);
    emitExtern(location,
               "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid");
  }

  LogicalResult
  emitRawLoad(Location location, StringRef pointer, StringRef result, Type type,
              uint64_t alignment,
              std::optional<uint64_t> staticAddress = std::nullopt) {
    if (!type.isInteger(1) && !type.isInteger(8) && !type.isInteger(16) &&
        !type.isInteger(32) && !type.isInteger(64) && !type.isF32() &&
        !isa<host::PtrType, runtime::BufferType, runtime::EventType,
             runtime::DispatchDescType>(type))
      return failure();
    bool wide = type.isInteger(64);
    unsigned byteWidth = type.isInteger(1)    ? 1
                         : type.isInteger(8)  ? 1
                         : type.isInteger(16) ? 2
                         : wide               ? 8
                                              : 4;
    bool wordType = type.isInteger(32) || type.isF32() ||
                    isa<host::PtrType, runtime::BufferType, runtime::EventType,
                        runtime::DispatchDescType>(type);
    if (alignment >= 4 && wordType) {
      constexpr StringLiteral wordIndex = "__vrc_raw_load_word_index";
      constexpr StringLiteral word = "__vrc_raw_load_word";
      addSlot(wordIndex, "SystemInt32", "0", false);
      addSlot(word, "SystemInt32", "0", false);
      std::string index =
          rawWordIndex(location, pointer, wordIndex, staticAddress);
      emitPush(location, rawHeapSlot);
      emitPush(location, index);
      emitPush(location, type.isF32() ? StringRef(word) : result);
      emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
      if (type.isF32()) {
        emitPush(location, word);
        emitPush(location, result);
        emitExtern(location,
                   "SystemBitConverter.__Int32BitsToSingle__SystemInt32__"
                   "SystemSingle");
      }
      return success();
    }
    if (alignment >= 4 && wide) {
      // Two word loads. Widening the low word sign-extends it, which flips
      // every high bit when the low word is negative; the high word is
      // complemented by the low word's sign so that the exclusive OR restores
      // it.
      constexpr StringLiteral wordIndex = "__vrc_raw_load_word_index";
      constexpr StringLiteral low = "__vrc_raw_load_i64_low";
      constexpr StringLiteral high = "__vrc_raw_load_i64_high";
      constexpr StringLiteral lowSign = "__vrc_raw_load_i64_low_sign";
      constexpr StringLiteral lowWide = "__vrc_i64_scratch_0";
      for (StringRef slot : {wordIndex, low, high, lowSign})
        addSlot(slot, "SystemInt32", "0", false);
      addSlot(lowWide, "SystemInt64", "null", false);
      std::string lowIndex =
          rawWordIndex(location, pointer, wordIndex, staticAddress);
      emitPush(location, rawHeapSlot);
      emitPush(location, lowIndex);
      emitPush(location, low);
      emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
      std::string highIndex =
          rawWordIndex(location, pointer, wordIndex, staticAddress, 1);
      emitPush(location, rawHeapSlot);
      emitPush(location, highIndex);
      emitPush(location, high);
      emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
      emitPush(location, low);
      emitPush(location, immutableSlot("SystemInt32", "31"));
      emitPush(location, lowSign);
      emitExtern(location,
                 "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
                 "SystemInt32");
      emitPush(location, high);
      emitPush(location, lowSign);
      emitPush(location, high);
      emitExtern(location,
                 "SystemInt32.__op_LogicalXor__SystemInt32_SystemInt32__"
                 "SystemInt32");
      emitPush(location, high);
      emitPush(location, result);
      emitExtern(location, "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
      emitPush(location, result);
      emitPush(location, immutableSlot("SystemInt32", "32"));
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__"
                 "SystemInt64");
      emitPush(location, low);
      emitPush(location, lowWide);
      emitExtern(location, "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
      emitPush(location, result);
      emitPush(location, lowWide);
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt64.__op_LogicalXor__SystemInt64_SystemInt64__"
                 "SystemInt64");
      return success();
    }
    std::string prefix =
        wide ? "__vrc_raw_load_i64_scratch" : "__vrc_raw_load_i32_scratch";
    std::string bits = wide ? "__vrc_i64_scratch_0" : prefix + "_bits";
    std::string scratchIndex = prefix + "_index";
    std::string scratchByte = prefix + "_byte";
    std::string scratchWide = wide ? "__vrc_i64_scratch_1" : prefix + "_wide";
    std::string scratchComponent =
        wide ? "__vrc_i64_scratch_2" : prefix + "_component";
    std::string scratchCombined =
        wide ? "__vrc_i64_scratch_3" : prefix + "_combined";
    addSlot(bits, wide ? "SystemInt64" : "SystemInt32", "0", false);
    for (unsigned byteIndex = 0; byteIndex < byteWidth; ++byteIndex) {
      std::string index = pointer.str();
      if (byteIndex) {
        std::string offset =
            immutableSlot("SystemInt32", std::to_string(byteIndex));
        index = scratchIndex;
        addSlot(index, "SystemInt32", "0", false);
        emitPush(location, pointer);
        emitPush(location, offset);
        emitPush(location, index);
        emitExtern(location,
                   "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                   "SystemInt32");
      }
      std::string byte = scratchByte;
      addSlot(byte, "SystemInt32", "0", false);
      emitPackedByteLoad(location, index, byte);
      std::string component = byte;
      if (wide) {
        component = scratchWide;
        addSlot(component, "SystemInt64", "0", false);
        emitPush(location, byte);
        emitPush(location, component);
        emitExtern(location,
                   "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
      }
      if (byteIndex) {
        std::string shift =
            immutableSlot("SystemInt32", std::to_string(byteIndex * 8));
        std::string shifted = scratchComponent;
        addSlot(shifted, wide ? "SystemInt64" : "SystemInt32", "0", false);
        emitPush(location, component);
        emitPush(location, shift);
        emitPush(location, shifted);
        emitExtern(location, wide ? "SystemInt64.__op_LeftShift__SystemInt64_"
                                    "SystemInt32__SystemInt64"
                                  : "SystemInt32.__op_LeftShift__SystemInt32_"
                                    "SystemInt32__SystemInt32");
        component = shifted;
      }
      if (!byteIndex) {
        emitCopy(location, component, bits);
      } else {
        std::string combined = scratchCombined;
        addSlot(combined, wide ? "SystemInt64" : "SystemInt32", "0", false);
        emitPush(location, bits);
        emitPush(location, component);
        emitPush(location, combined);
        emitExtern(location,
                   wide
                       ? "SystemInt64.__op_LogicalOr__SystemInt64_SystemInt64__"
                         "SystemInt64"
                       : "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__"
                         "SystemInt32");
        emitCopy(location, combined, bits);
      }
    }
    if (type.isInteger(1)) {
      std::string zero = immutableSlot("SystemInt32", "0");
      emitPush(location, bits);
      emitPush(location, zero);
      emitPush(location, result);
      emitExtern(location,
                 "SystemInt32.__op_Inequality__SystemInt32_SystemInt32__"
                 "SystemBoolean");
    } else if (type.isF32()) {
      emitPush(location, bits);
      emitPush(location, result);
      emitExtern(location,
                 "SystemBitConverter.__Int32BitsToSingle__SystemInt32__"
                 "SystemSingle");
    } else {
      emitCopy(location, bits, result);
    }
    return success();
  }

  LogicalResult
  emitRawStore(Location location, StringRef pointer, StringRef value, Type type,
               uint64_t alignment,
               std::optional<uint64_t> staticAddress = std::nullopt) {
    if (!type.isInteger(1) && !type.isInteger(8) && !type.isInteger(16) &&
        !type.isInteger(32) && !type.isInteger(64) && !type.isF32() &&
        !isa<host::PtrType, runtime::BufferType, runtime::EventType,
             runtime::DispatchDescType>(type))
      return failure();
    bool wide = type.isInteger(64);
    unsigned byteWidth = type.isInteger(1)    ? 1
                         : type.isInteger(8)  ? 1
                         : type.isInteger(16) ? 2
                         : wide               ? 8
                                              : 4;
    bool wordType = type.isInteger(32) || type.isF32() ||
                    isa<host::PtrType, runtime::BufferType, runtime::EventType,
                        runtime::DispatchDescType>(type);
    if (alignment >= 4 && wordType) {
      constexpr StringLiteral wordIndex = "__vrc_raw_store_word_index";
      constexpr StringLiteral word = "__vrc_raw_store_word";
      addSlot(wordIndex, "SystemInt32", "0", false);
      addSlot(word, "SystemInt32", "0", false);
      std::string index =
          rawWordIndex(location, pointer, wordIndex, staticAddress);
      StringRef stored = value;
      if (type.isF32()) {
        emitPush(location, value);
        emitPush(location, word);
        emitExtern(location,
                   "SystemBitConverter.__SingleToInt32Bits__SystemSingle__"
                   "SystemInt32");
        stored = word;
      }
      emitPush(location, rawHeapSlot);
      emitPush(location, index);
      emitPush(location, stored);
      emitExtern(location,
                 "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid");
      return success();
    }
    if (alignment >= 4 && wide) {
      // Two word stores. SystemConvert.ToInt32 is range checked, so each word
      // is first reduced to its sign-extended 32 bits by arithmetic shifts.
      constexpr StringLiteral wordIndex = "__vrc_raw_store_word_index";
      constexpr StringLiteral word = "__vrc_raw_store_word";
      constexpr StringLiteral wordWide = "__vrc_i64_scratch_0";
      addSlot(wordIndex, "SystemInt32", "0", false);
      addSlot(word, "SystemInt32", "0", false);
      addSlot(wordWide, "SystemInt64", "null", false);
      std::string wordBits = immutableSlot("SystemInt32", "32");
      constexpr StringLiteral leftShift =
          "SystemInt64.__op_LeftShift__SystemInt64_SystemInt32__SystemInt64";
      constexpr StringLiteral rightShift =
          "SystemInt64.__op_RightShift__SystemInt64_SystemInt32__SystemInt64";
      auto shift = [&](StringRef source, StringRef signature) {
        emitPush(location, source);
        emitPush(location, wordBits);
        emitPush(location, wordWide);
        emitExtern(location, signature);
      };
      auto storeWord = [&](StringRef index) {
        emitPush(location, wordWide);
        emitPush(location, word);
        emitExtern(location,
                   "SystemConvert.__ToInt32__SystemInt64__SystemInt32");
        emitPush(location, rawHeapSlot);
        emitPush(location, index);
        emitPush(location, word);
        emitExtern(
            location,
            "SystemInt32Array.__Set__SystemInt32_SystemInt32__SystemVoid");
      };
      std::string lowIndex =
          rawWordIndex(location, pointer, wordIndex, staticAddress);
      shift(value, leftShift);
      shift(wordWide, rightShift);
      storeWord(lowIndex);
      std::string highIndex =
          rawWordIndex(location, pointer, wordIndex, staticAddress, 1);
      shift(value, rightShift);
      storeWord(highIndex);
      return success();
    }
    std::string prefix =
        wide ? "__vrc_raw_store_i64_scratch" : "__vrc_raw_store_i32_scratch";
    std::string bits = wide ? "__vrc_i64_scratch_0" : prefix + "_bits";
    std::string mask = wide ? "__vrc_i64_scratch_1" : prefix + "_mask";
    std::string scratchComponent =
        wide ? "__vrc_i64_scratch_2" : prefix + "_component";
    std::string scratchByte = prefix + "_byte";
    std::string scratchWideByte =
        wide ? "__vrc_i64_scratch_3" : prefix + "_byte_wide";
    std::string scratchIndex = prefix + "_index";
    addSlot(bits, wide ? "SystemInt64" : "SystemInt32", "0", false);
    addSlot(mask, wide ? "SystemInt64" : "SystemInt32", wide ? "null" : "255",
            false);
    if (wide) {
      std::string maskSeed = immutableSlot("SystemInt32", "255");
      emitPush(location, maskSeed);
      emitPush(location, mask);
      emitExtern(location, "SystemConvert.__ToInt64__SystemInt32__SystemInt64");
    }
    if (type.isInteger(1)) {
      std::string zero = immutableSlot("SystemInt32", "0");
      std::string one = immutableSlot("SystemInt32", "1");
      emitCopy(location, zero, bits);
      emitPush(location, value);
      Operation *done = create(
          location, vm::JumpIfFalseOp::getOperationName(),
          {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
      address += 8;
      emitCopy(location, one, bits);
      done->setAttr("target",
                    builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    } else if (type.isF32()) {
      emitPush(location, value);
      emitPush(location, bits);
      emitExtern(location,
                 "SystemBitConverter.__SingleToInt32Bits__SystemSingle__"
                 "SystemInt32");
    } else {
      emitCopy(location, value, bits);
    }
    for (unsigned byteIndex = 0; byteIndex < byteWidth; ++byteIndex) {
      std::string component = bits;
      if (byteIndex) {
        std::string shift =
            immutableSlot("SystemInt32", std::to_string(byteIndex * 8));
        component = scratchComponent;
        addSlot(component, wide ? "SystemInt64" : "SystemInt32", "0", false);
        emitPush(location, bits);
        emitPush(location, shift);
        emitPush(location, component);
        emitExtern(location, wide ? "SystemInt64.__op_RightShift__SystemInt64_"
                                    "SystemInt32__SystemInt64"
                                  : "SystemInt32.__op_RightShift__SystemInt32_"
                                    "SystemInt32__SystemInt32");
      }
      std::string byte = scratchByte;
      std::string masked = wide ? scratchWideByte : byte;
      addSlot(masked, wide ? "SystemInt64" : "SystemInt32", "0", false);
      addSlot(byte, "SystemInt32", "0", false);
      emitPush(location, component);
      emitPush(location, mask);
      emitPush(location, masked);
      emitExtern(location,
                 wide ? "SystemInt64.__op_LogicalAnd__SystemInt64_SystemInt64__"
                        "SystemInt64"
                      : "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                        "SystemInt32");
      if (wide) {
        emitPush(location, masked);
        emitPush(location, byte);
        emitExtern(location,
                   "SystemConvert.__ToInt32__SystemInt64__SystemInt32");
      }
      std::string index = pointer.str();
      if (byteIndex) {
        std::string offset =
            immutableSlot("SystemInt32", std::to_string(byteIndex));
        index = scratchIndex;
        addSlot(index, "SystemInt32", "0", false);
        emitPush(location, pointer);
        emitPush(location, offset);
        emitPush(location, index);
        emitExtern(location,
                   "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                   "SystemInt32");
      }
      emitPackedByteStore(location, index, byte);
    }
    return success();
  }

  /// System.Buffer.BlockCopy of `count` bytes from the byte offset `source`
  /// of `sourceArray` to the byte offset `destination` of
  /// `destinationArray`. Verified on the editor VM: memmove semantics within
  /// one array, any alignment, and copies between an int[] and a byte[]
  /// little-endian; a zero count copies nothing.
  void emitBlockCopy(Location location, StringRef sourceArray, StringRef source,
                     StringRef destinationArray, StringRef destination,
                     StringRef count) {
    emitPush(location, sourceArray);
    emitPush(location, source);
    emitPush(location, destinationArray);
    emitPush(location, destination);
    emitPush(location, count);
    emitExtern(location, "SystemBuffer.__BlockCopy__SystemArray_SystemInt32_"
                         "SystemArray_SystemInt32_SystemInt32__SystemVoid");
  }

  /// Copies `count` UTF-16 code units from the raw heap at the byte address
  /// `units` into a new SystemCharArray, one little-endian i16 raw load per
  /// unit, and constructs the System.String `result` from the whole array.
  void emitStringFromUtf16(Location location, StringRef units, StringRef count,
                           StringRef result) {
    constexpr StringLiteral chars = "__vrc_string_from_utf16_chars";
    constexpr StringLiteral character = "__vrc_string_from_utf16_char";
    constexpr StringLiteral cursor = "__vrc_string_from_utf16_address";
    constexpr StringLiteral index = "__vrc_string_from_utf16_index";
    constexpr StringLiteral condition = "__vrc_string_from_utf16_condition";
    constexpr StringLiteral unit = "__vrc_string_from_utf16_unit";
    addSlot(chars, "SystemCharArray", "null", false);
    addSlot(character, "SystemChar", "null", false);
    addSlot(cursor, "SystemInt32", "0", false);
    addSlot(index, "SystemInt32", "0", false);
    addSlot(condition, "SystemBoolean", "null", false);
    addSlot(unit, "SystemInt32", "0", false);
    std::string zero = immutableSlot("SystemInt32", "0");
    std::string one = immutableSlot("SystemInt32", "1");
    std::string two = immutableSlot("SystemInt32", "2");
    emitPush(location, count);
    emitPush(location, chars);
    emitExtern(location,
               "SystemCharArray.__ctor__SystemInt32__SystemCharArray");
    emitCopy(location, units, cursor);
    emitCopy(location, zero, index);
    uint64_t loopAddress = address;
    emitPush(location, index);
    emitPush(location, count);
    emitPush(location, condition);
    emitExtern(location, "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    emitPush(location, condition);
    Operation *done =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    // The units need not be word aligned: an i16 load below word alignment
    // reads its two bytes, and a code unit is never negative.
    (void)emitRawLoad(location, cursor, unit, builder.getI16Type(),
                      /*alignment=*/2);
    emitPush(location, unit);
    emitPush(location, character);
    emitExtern(location, "SystemConvert.__ToChar__SystemInt32__SystemChar");
    emitPush(location, chars);
    emitPush(location, index);
    emitPush(location, character);
    emitExtern(location,
               "SystemCharArray.__Set__SystemInt32_SystemChar__SystemVoid");
    emitPush(location, index);
    emitPush(location, one);
    emitPush(location, index);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitPush(location, cursor);
    emitPush(location, two);
    emitPush(location, cursor);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitJump(location, static_cast<int64_t>(loopAddress));
    done->setAttr("target",
                  builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    emitPush(location, chars);
    emitPush(location, zero);
    emitPush(location, count);
    emitPush(location, result);
    emitExtern(location, "SystemString.__ctor__SystemCharArray_SystemInt32_"
                         "SystemInt32__SystemString");
  }

  static bool isZeroByte(Value value) {
    llvm::APInt constant;
    return matchPattern(value, m_ConstantInt(&constant)) && constant.isZero();
  }

  /// The size of a memory operation when it is a constant.
  static std::optional<uint64_t> constantByteCount(Value size) {
    llvm::APInt constant;
    if (!matchPattern(size, m_ConstantInt(&constant)) || constant.isNegative())
      return std::nullopt;
    return constant.getZExtValue();
  }

  /// A Byte heap address known at compile time: the placed object's base,
  /// `udonhl.inttoptr` of a constant, advanced by constant offsets.
  static std::optional<uint64_t> staticByteHeapAddress(Value address) {
    llvm::APInt constant;
    if (auto integer = address.getDefiningOp<host::IntToPtrOp>()) {
      if (matchPattern(integer.getAddress(), m_ConstantInt(&constant)) &&
          !constant.isNegative())
        return constant.getZExtValue();
      return std::nullopt;
    }
    auto add = address.getDefiningOp<host::PtrAddOp>();
    if (!add || !matchPattern(add.getByteOffset(), m_ConstantInt(&constant)))
      return std::nullopt;
    std::optional<uint64_t> base = staticByteHeapAddress(add.getPointer());
    if (!base)
      return std::nullopt;
    int64_t sum = static_cast<int64_t>(*base) + constant.getSExtValue();
    if (sum < 0 || sum > INT32_MAX)
      return std::nullopt;
    return static_cast<uint64_t>(sum);
  }

  /// A jump to a target patched later, taken when `condition` is false.
  Operation *emitJumpIfFalse(Location location, StringRef condition) {
    emitPush(location, condition);
    Operation *jump =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    return jump;
  }

  /// Points `jump` at the next instruction.
  void patchJump(Operation *jump) {
    jump->setAttr("target",
                  builder.getI64IntegerAttr(static_cast<int64_t>(address)));
  }

  /// System.Array.Clear of `length` elements from `index`: words of the raw
  /// heap, bytes of the Byte heap.
  void emitArrayClear(Location location, StringRef array, StringRef index,
                      StringRef length) {
    emitPush(location, array);
    emitPush(location, index);
    emitPush(location, length);
    emitExtern(location,
               "SystemArray.__Clear__SystemArray_SystemInt32_SystemInt32__"
               "SystemVoid");
  }

  /// memset of `byteCount` bytes from the byte address `destination` of the
  /// raw heap, or from the element `destination` of the Byte heap.
  /// `constantCount` and `staticDestination` are what is known at compile
  /// time.
  ///
  /// A zero fill of the Byte heap is one Array.Clear. Array.Clear of the raw
  /// heap clears whole words, so a zero fill there is one Array.Clear of
  /// literal words when the address and the size are known word multiples,
  /// and otherwise Array.Clear of the words when a run-time test finds both
  /// word aligned. Every other fill stores its first byte and doubles the
  /// filled prefix with Buffer.BlockCopy (emitDoublingFill).
  void emitMemset(Location location, bool byteHeap, StringRef destination,
                  StringRef byteValue, StringRef byteCount, bool isZero,
                  std::optional<uint64_t> constantCount,
                  std::optional<uint64_t> staticDestination) {
    if (constantCount && *constantCount == 0)
      return;
    auto literal = [&](uint64_t value) {
      return immutableSlot("SystemInt32", std::to_string(value));
    };
    std::string start =
        staticDestination ? literal(*staticDestination) : destination.str();
    std::string count =
        constantCount ? literal(*constantCount) : byteCount.str();
    StringRef array = byteHeap ? byteHeapSlot : rawHeapSlot;
    if (isZero && byteHeap) {
      emitArrayClear(location, array, start, count);
      return;
    }
    Operation *clearedDone = nullptr;
    if (isZero) {
      if (staticDestination && constantCount && *staticDestination % 4 == 0 &&
          *constantCount % 4 == 0) {
        emitArrayClear(location, array, literal(*staticDestination / 4),
                       literal(*constantCount / 4));
        return;
      }
      bool mayBeAligned = !(staticDestination && *staticDestination % 4) &&
                          !(constantCount && *constantCount % 4);
      if (mayBeAligned) {
        constexpr StringLiteral alignment = "__vrc_memset_alignment";
        constexpr StringLiteral aligned = "__vrc_memset_aligned";
        constexpr StringLiteral wordIndex = "__vrc_memset_word_index";
        constexpr StringLiteral wordCount = "__vrc_memset_word_count";
        addSlot(alignment, "SystemInt32", "0", false);
        addSlot(aligned, "SystemBoolean", "null", false);
        addSlot(wordIndex, "SystemInt32", "0", false);
        addSlot(wordCount, "SystemInt32", "0", false);
        emitPush(location, start);
        emitPush(location, count);
        emitPush(location, alignment);
        emitExtern(location,
                   "SystemInt32.__op_LogicalOr__SystemInt32_SystemInt32__"
                   "SystemInt32");
        emitPush(location, alignment);
        emitPush(location, literal(3));
        emitPush(location, alignment);
        emitExtern(location,
                   "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
                   "SystemInt32");
        emitPush(location, alignment);
        emitPush(location, literal(0));
        emitPush(location, aligned);
        emitExtern(location,
                   "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                   "SystemBoolean");
        Operation *unaligned = emitJumpIfFalse(location, aligned);
        emitPush(location, start);
        emitPush(location, literal(2));
        emitPush(location, wordIndex);
        emitExtern(location,
                   "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
                   "SystemInt32");
        emitPush(location, count);
        emitPush(location, literal(2));
        emitPush(location, wordCount);
        emitExtern(location,
                   "SystemInt32.__op_RightShift__SystemInt32_SystemInt32__"
                   "SystemInt32");
        emitArrayClear(location, array, wordIndex, wordCount);
        clearedDone = emitJump(location, 0);
        patchJump(unaligned);
      }
    }
    emitDoublingFill(location, byteHeap, start, byteValue, count, constantCount,
                     staticDestination);
    if (clearedDone)
      patchJump(clearedDone);
  }

  /// Fills `count` bytes from `start` (a raw byte address or a Byte heap
  /// element) with the low 8 bits of `byteValue`. The first byte is stored
  /// (Buffer.SetByte on the raw heap, the array Set on the Byte heap); then,
  /// while fewer than `count` bytes are filled, the `filled` bytes filled so
  /// far are copied right after themselves with one Buffer.BlockCopy of
  /// min(filled, count - filled) bytes. The two ranges of each copy are
  /// disjoint, and a fill is ceil(log2(count)) copies. A constant count
  /// unrolls the copies with literal counts; a dynamic count loops and
  /// stores nothing for a count that is not positive. Convert.ToByte is
  /// checked and halts the VM out of range, so the value is masked first.
  void emitDoublingFill(Location location, bool byteHeap, StringRef start,
                        StringRef byteValue, StringRef count,
                        std::optional<uint64_t> constantCount,
                        std::optional<uint64_t> staticDestination) {
    constexpr StringLiteral masked = "__vrc_memset_masked";
    constexpr StringLiteral byte = "__vrc_memset_byte";
    constexpr StringLiteral condition = "__vrc_memset_condition";
    constexpr StringLiteral filled = "__vrc_memset_filled";
    constexpr StringLiteral chunk = "__vrc_memset_chunk";
    constexpr StringLiteral target = "__vrc_memset_target";
    addSlot(masked, "SystemInt32", "0", false);
    addSlot(byte, "SystemByte", "null", false);
    StringRef array = byteHeap ? byteHeapSlot : rawHeapSlot;
    auto literal = [&](uint64_t value) {
      return immutableSlot("SystemInt32", std::to_string(value));
    };
    Operation *empty = nullptr;
    if (!constantCount) {
      addSlot(condition, "SystemBoolean", "null", false);
      emitPush(location, literal(0));
      emitPush(location, count);
      emitPush(location, condition);
      emitExtern(location,
                 "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                 "SystemBoolean");
      empty = emitJumpIfFalse(location, condition);
    }
    emitPush(location, byteValue);
    emitPush(location, literal(255));
    emitPush(location, masked);
    emitExtern(location,
               "SystemInt32.__op_LogicalAnd__SystemInt32_SystemInt32__"
               "SystemInt32");
    emitPush(location, masked);
    emitPush(location, byte);
    emitExtern(location, "SystemConvert.__ToByte__SystemInt32__SystemByte");
    emitPush(location, array);
    emitPush(location, start);
    emitPush(location, byte);
    emitExtern(location,
               byteHeap
                   ? "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid"
                   : "SystemBuffer.__SetByte__SystemArray_SystemInt32_"
                     "SystemByte__SystemVoid");
    if (constantCount) {
      for (uint64_t done = 1; done < *constantCount;) {
        uint64_t copied = std::min(done, *constantCount - done);
        std::string destination;
        if (staticDestination) {
          destination = literal(*staticDestination + done);
        } else {
          addSlot(target, "SystemInt32", "0", false);
          emitPush(location, start);
          emitPush(location, literal(done));
          emitPush(location, target);
          emitExtern(location,
                     "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                     "SystemInt32");
          destination = target.str();
        }
        emitBlockCopy(location, array, start, array, destination,
                      literal(copied));
        done += copied;
      }
      return;
    }
    addSlot(filled, "SystemInt32", "0", false);
    addSlot(chunk, "SystemInt32", "0", false);
    addSlot(target, "SystemInt32", "0", false);
    emitCopy(location, literal(1), filled);
    uint64_t loop = address;
    emitPush(location, filled);
    emitPush(location, count);
    emitPush(location, condition);
    emitExtern(location, "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    Operation *finished = emitJumpIfFalse(location, condition);
    // chunk = min(filled, count - filled)
    emitPush(location, count);
    emitPush(location, filled);
    emitPush(location, chunk);
    emitExtern(location, "SystemInt32.__op_Subtraction__SystemInt32_"
                         "SystemInt32__SystemInt32");
    emitPush(location, filled);
    emitPush(location, chunk);
    emitPush(location, condition);
    emitExtern(location, "SystemInt32.__op_LessThan__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    Operation *rest = emitJumpIfFalse(location, condition);
    emitCopy(location, filled, chunk);
    patchJump(rest);
    emitPush(location, start);
    emitPush(location, filled);
    emitPush(location, target);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitBlockCopy(location, array, start, array, target, chunk);
    emitPush(location, filled);
    emitPush(location, chunk);
    emitPush(location, filled);
    emitExtern(location, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                         "SystemInt32");
    emitJump(location, static_cast<int64_t>(loop));
    patchJump(finished);
    patchJump(empty);
  }

  /// Creates the typed heaps (the Byte heap, the UInt16 heap and the typed
  /// global banks) and writes every initial element that is not all zero
  /// bits into them, one literal index and value each: a byte through the
  /// checked Convert.ToByte, a UInt16 element through Convert.ToUInt16, a
  /// float from its bits (so -0.0 and NaN payloads keep them).
  void emitTypedHeapCreation(Location location) {
    constexpr StringLiteral globalLengthSlot = "__vrc_global_init_length";
    constexpr StringLiteral globalIndexSlot = "__vrc_global_init_index";
    constexpr StringLiteral globalIntValueSlot = "__vrc_global_init_int_value";
    constexpr StringLiteral globalFloatValueSlot =
        "__vrc_global_init_float_value";
    constexpr StringLiteral byteValueSlot = "__vrc_typed_heap_init_byte";
    constexpr StringLiteral uint16ValueSlot = "__vrc_typed_heap_init_uint16";
    addSlot(globalLengthSlot, "SystemInt32", "0", false);
    addSlot(globalIndexSlot, "SystemInt32", "0", false);
    addSlot(globalIntValueSlot, "SystemInt32", "0", false);
    // The element `index` of `array` becomes `bits`, converted by
    // `conversion` (if any) into `valueSlot`.
    auto write = [&](StringRef array, uint64_t index, uint32_t bits,
                     StringRef conversion, StringRef valueSlot, StringRef set) {
      if (!bits)
        return;
      emitI32Literal(location, index, globalIndexSlot);
      emitI32Literal(location, bits, globalIntValueSlot);
      StringRef value = globalIntValueSlot;
      if (!conversion.empty()) {
        emitPush(location, globalIntValueSlot);
        emitPush(location, valueSlot);
        emitExtern(location, conversion);
        value = valueSlot;
      }
      emitPush(location, array);
      emitPush(location, globalIndexSlot);
      emitPush(location, value);
      emitExtern(location, set);
    };
    if (byteHeapBytes) {
      emitPush(location, byteHeapLengthSlot);
      emitPush(location, byteHeapSlot);
      emitExtern(location,
                 "SystemByteArray.__ctor__SystemInt32__SystemByteArray");
      if (byteHeapImage) {
        addSlot(byteValueSlot, "SystemByte", "null", false);
        for (auto [index, byte] : llvm::enumerate(byteHeapImage.asArrayRef()))
          write(byteHeapSlot, index, static_cast<uint8_t>(byte),
                "SystemConvert.__ToByte__SystemInt32__SystemByte",
                byteValueSlot,
                "SystemByteArray.__Set__SystemInt32_SystemByte__SystemVoid");
      }
    }
    if (uint16HeapLength) {
      emitPush(location, uint16HeapLengthSlot);
      emitPush(location, uint16HeapSlot);
      emitExtern(location,
                 "SystemUInt16Array.__ctor__SystemInt32__SystemUInt16Array");
      if (uint16HeapImage) {
        addSlot(uint16ValueSlot, "SystemUInt16", "null", false);
        for (auto [index, element] :
             llvm::enumerate(uint16HeapImage.asArrayRef()))
          write(uint16HeapSlot, index, static_cast<uint16_t>(element),
                "SystemConvert.__ToUInt16__SystemInt32__SystemUInt16",
                uint16ValueSlot,
                "SystemUInt16Array.__Set__SystemInt32_SystemUInt16__"
                "SystemVoid");
      }
    }
    for (const GlobalBankPlan &bank : globalBanks) {
      emitI32Literal(location, bank.length, globalLengthSlot);
      emitPush(location, globalLengthSlot);
      emitPush(location, bank.slot);
      bool single = bank.elementType.isF32();
      emitExtern(
          location,
          single ? "SystemSingleArray.__ctor__SystemInt32__SystemSingleArray"
                 : "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array");
      StringRef conversion =
          single ? "SystemBitConverter.__Int32BitsToSingle__SystemInt32__"
                   "SystemSingle"
                 : "";
      if (single)
        addSlot(globalFloatValueSlot, "SystemSingle", "0", false);
      StringRef set =
          single ? "SystemSingleArray.__Set__SystemInt32_SystemSingle__"
                   "SystemVoid"
                 : "SystemInt32Array.__Set__SystemInt32_SystemInt32__"
                   "SystemVoid";
      // The placed parts' image first, then the typed globals.
      if (bank.image)
        for (auto [index, word] : llvm::enumerate(bank.image.asArrayRef()))
          write(bank.slot, index, static_cast<uint32_t>(word), conversion,
                globalFloatValueSlot, set);
      for (auto [base, initializer] : bank.initializers) {
        uint64_t index = base;
        for (Attribute value : initializer.getValues<Attribute>())
          write(bank.slot, index++, initialElementBits(value), conversion,
                globalFloatValueSlot, set);
      }
    }
  }

  void emitGlobalInitialization(Location location) {
    emitPush(location, globalInitializedSlot);
    emitPush(location, globalOneSlot);
    emitPush(location, globalReadySlot);
    emitExtern(location, "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    emitPush(location, globalReadySlot);
    Operation *initialize =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    Operation *ready = emitJump(location, 0);
    uint64_t initializeAddress = address;
    if (rawHeapBytes && !externalRawHeapInitialization) {
      emitPush(location, rawHeapLengthSlot);
      emitPush(location, rawHeapSlot);
      emitExtern(location,
                 "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array");
    }
    if (vaStackWords) {
      emitPush(location, vaStackLengthSlot);
      emitPush(location, vaStackSlot);
      emitExtern(location,
                 "SystemInt32Array.__ctor__SystemInt32__SystemInt32Array");
    }
    constexpr StringLiteral rawIndexSlot = "__vrc_raw_global_init_index";
    constexpr StringLiteral rawValueSlot = "__vrc_raw_global_init_value";
    constexpr StringLiteral rawNextSlot = "__vrc_raw_global_init_next";
    constexpr StringLiteral rawOneSlot = "__vrc_raw_global_init_one";
    if (!externalRawHeapInitialization) {
      addSlot(rawIndexSlot, "SystemInt32", "0", false);
      addSlot(rawValueSlot, "SystemInt32", "0", false);
      addSlot(rawNextSlot, "SystemInt32", "0", false);
      addSlot(rawOneSlot, "SystemInt32", "1", false);
      auto emitRawImage = [&](uint64_t base, ArrayRef<int8_t> image) {
        emitI32Literal(location, base, rawIndexSlot);
        for (int8_t byte : image) {
          if (byte) {
            emitByteLiteral(location, static_cast<uint8_t>(byte), rawValueSlot);
            emitPackedByteStore(location, rawIndexSlot, rawValueSlot);
          }
          emitPush(location, rawIndexSlot);
          emitPush(location, rawOneSlot);
          emitPush(location, rawNextSlot);
          emitExtern(location,
                     "SystemInt32.__op_Addition__SystemInt32_SystemInt32__"
                     "SystemInt32");
          emitCopy(location, rawNextSlot, rawIndexSlot);
        }
      };
      for (host::GlobalOp global : module.getOps<host::GlobalOp>()) {
        auto initial = rawGlobalInitializers.find(global.getSymName());
        auto base = rawGlobalBases.find(global.getSymName());
        if (initial == rawGlobalInitializers.end() ||
            base == rawGlobalBases.end())
          continue;
        emitRawImage(base->second, initial->second.asArrayRef());
      }
    }
    // With an external initializer the binding has set every typed heap
    // from its image already.
    if (!externalRawHeapInitialization)
      emitTypedHeapCreation(location);
    emitCopy(location, globalOneSlot, globalInitializedSlot);
    initialize->setAttr("target", builder.getI64IntegerAttr(
                                      static_cast<int64_t>(initializeAddress)));
    ready->setAttr("target",
                   builder.getI64IntegerAttr(static_cast<int64_t>(address)));
  }

  ArrayAttr dataMetadata() {
    SmallVector<Attribute> attributes;
    for (const Slot &slot : slots) {
      SmallVector<NamedAttribute> fields;
      fields.push_back(
          builder.getNamedAttr("name", builder.getStringAttr(slot.name)));
      fields.push_back(
          builder.getNamedAttr("type", builder.getStringAttr(slot.type)));
      fields.push_back(
          builder.getNamedAttr("initial", builder.getStringAttr(slot.initial)));
      if (slot.isPublic)
        fields.push_back(builder.getNamedAttr("public", builder.getUnitAttr()));
      attributes.push_back(DictionaryAttr::get(module.getContext(), fields));
    }
    return ArrayAttr::get(module.getContext(), attributes);
  }

  Operation *create(Location location, StringRef name,
                    ArrayRef<NamedAttribute> attributes = {}) {
    OperationState state(location, name);
    state.addAttributes(attributes);
    return builder.create(state);
  }

  // The binding executes the single published host-transfer command only after
  // the current Udon event yields and then clears the kind slot. Publishing a
  // command while the slot is still occupied would silently overwrite an
  // unexecuted transfer, so the occupied case reports CL_INVALID_OPERATION as
  // the transfer's event instead of publishing anything.
  void emitGuardedTransferCommand(Location location, StringRef kind,
                                  StringRef buffer, StringRef offset,
                                  StringRef size, StringRef pointer,
                                  StringRef event) {
    constexpr StringLiteral idleKind = "__udoncl_async_command_idle_kind";
    constexpr StringLiteral idle = "__udoncl_async_command_slot_idle";
    constexpr StringLiteral overwrite =
        "__udoncl_async_command_overwrite_status";
    addSlot(idleKind, "SystemInt32", "0", false);
    addSlot(idle, "SystemBoolean", "null", false);
    addSlot(overwrite, "SystemInt32", "-59", false);
    emitPush(location, asyncCommandKindSlot);
    emitPush(location, idleKind);
    emitPush(location, idle);
    emitExtern(location, "SystemInt32.__op_Equality__SystemInt32_SystemInt32__"
                         "SystemBoolean");
    emitPush(location, idle);
    Operation *occupied =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    emitCopy(location, buffer, asyncCommandBufferSlot);
    emitCopy(location, offset, asyncCommandOffsetSlot);
    emitCopy(location, size, asyncCommandSizeSlot);
    emitCopy(location, pointer, asyncCommandPointerSlot);
    emitCopy(location, kind, asyncCommandKindSlot);
    emitCopy(location, asyncEventSlot, event);
    Operation *done = emitJump(location, 0);
    occupied->setAttr("target",
                      builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    emitCopy(location, overwrite, event);
    done->setAttr("target",
                  builder.getI64IntegerAttr(static_cast<int64_t>(address)));
  }

  // Words transferred through the transfer material: the program's buffer
  // copy material, whose shader leaves every texel outside the destination
  // word range [first, first + count) untouched. A fill or a small upload
  // therefore rewrites only its own words and never reads back the surface.
  static constexpr int kTransferPatternWords = kDeviceUploadPatchWords;
  static constexpr int kTransferPatchBytes = 4 * kTransferPatternWords;

  void emitSetTransferInteger(Location location, StringRef material,
                              StringRef property, StringRef value) {
    std::string name = ("__udoncl_transfer_property_" + property).str();
    addSlot(name, "SystemString", ("\"_VRC_Transfer" + property + "\"").str(),
            false);
    emitPush(location, material);
    emitPush(location, name);
    emitPush(location, value);
    emitExtern(location, "UnityEngineMaterial.__SetInteger__SystemString_"
                         "SystemInt32__SystemVoid");
  }

  void emitBinaryI32(Location location, StringRef lhs, StringRef rhs,
                     StringRef result, StringRef operation) {
    emitPush(location, lhs);
    emitPush(location, rhs);
    emitPush(location, result);
    emitExtern(location, ("SystemInt32.__op_" + operation +
                          "__SystemInt32_SystemInt32__SystemInt32")
                             .str());
  }

  /// Branches unless `condition(lhs, rhs)` holds; returns the branch whose
  /// target the caller patches.
  Operation *emitBranchUnless(Location location, StringRef lhs, StringRef rhs,
                              StringRef condition) {
    constexpr StringLiteral holds = "__udoncl_transfer_condition";
    addSlot(holds, "SystemBoolean", "null", false);
    emitPush(location, lhs);
    emitPush(location, rhs);
    emitPush(location, holds);
    emitExtern(location, ("SystemInt32.__op_" + condition +
                          "__SystemInt32_SystemInt32__SystemBoolean")
                             .str());
    emitPush(location, holds);
    Operation *branch =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    return branch;
  }

  /// Falls through only for an upload a word patch can write: a mutable
  /// buffer token, 1 to kTransferPatchBytes bytes, and a word-aligned offset,
  /// size and Host pointer. Returns the branches taken otherwise.
  SmallVector<Operation *> emitWordPatchGuard(Location location,
                                              StringRef token, StringRef offset,
                                              StringRef size,
                                              StringRef pointer) {
    constexpr StringLiteral bits = "__udoncl_transfer_alignment";
    addSlot(bits, "SystemInt32", "0", false);
    std::string zero = immutableSlot("SystemInt32", "0");
    SmallVector<Operation *> rejected;
    rejected.push_back(emitBranchUnless(location, token, zero, "GreaterThan"));
    rejected.push_back(emitBranchUnless(location, size, zero, "GreaterThan"));
    rejected.push_back(emitBranchUnless(
        location, size,
        immutableSlot("SystemInt32", std::to_string(kTransferPatchBytes)),
        "LessThanOrEqual"));
    emitBinaryI32(location, offset, size, bits, "LogicalOr");
    emitBinaryI32(location, bits, pointer, bits, "LogicalOr");
    emitBinaryI32(location, bits, immutableSlot("SystemInt32", "3"), bits,
                  "LogicalAnd");
    rejected.push_back(emitBranchUnless(location, bits, zero, "Equality"));
    return rejected;
  }

  /// True when the program's Device buffers hold four words per texel; its
  /// transfer material then has passes (see the word-texel transfer shader).
  bool wordTexels() const {
    auto format = module->getAttrOfType<StringAttr>("vrc.texel_format");
    return format && format.getValue() != "rgba8_unorm";
  }

  /// Copies a dispatched output before subsequent Host work can reuse it.
  /// The world supplies a capture shader and a separate target for each site.
  void emitDispatchCapture(Location location, StringRef output, int64_t site) {
    constexpr StringLiteral enabled = "__udoncl_capture_dispatch_enabled";
    constexpr StringLiteral material = "__udoncl_capture_dispatch_material";
    std::string target =
        "__udoncl_capture_dispatch_target_" + std::to_string(site);
    addSlot(enabled, "SystemBoolean", "null", true);
    addSlot(material, "UnityEngineMaterial", "null", true);
    addSlot(target, "UnityEngineRenderTexture", "null", true);
    emitPush(location, enabled);
    Operation *skip =
        create(location, vm::JumpIfFalseOp::getOperationName(),
               {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
    address += 8;
    emitPush(location, output);
    emitPush(location, target);
    emitPush(location, material);
    emitExtern(location,
               "VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_"
               "UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid");
    skip->setAttr("target",
                  builder.getI64IntegerAttr(static_cast<int64_t>(address)));
  }

  /// Blits with the transfer material; word-texel programs select the pass
  /// that reads and writes word texels.
  void emitTransferBlit(Location location, StringRef source,
                        StringRef destination, StringRef material) {
    emitPush(location, source);
    emitPush(location, destination);
    emitPush(location, material);
    if (!wordTexels()) {
      emitExtern(location,
                 "VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_"
                 "UnityEngineRenderTexture_UnityEngineMaterial__SystemVoid");
      return;
    }
    emitPush(location, immutableSlot("SystemInt32", "1"));
    emitExtern(location, "VRCSDKBaseVRCGraphics.__Blit__UnityEngineTexture_"
                         "UnityEngineRenderTexture_UnityEngineMaterial_"
                         "SystemInt32__SystemVoid");
  }

  void emitIssuedDeviceWork(Operation *command) {
    auto cost = command->getAttrOfType<IntegerAttr>(kIssuedDeviceWorkAttr);
    if (!module->hasAttr(kTrackIssuedDeviceWorkAttr) || !cost ||
        cost.getInt() <= 0)
      return;

    Location location = command->getLoc();
    auto skipIfFalse = [&](StringRef condition) {
      emitPush(location, condition);
      Operation *jump = create(
          location, vm::JumpIfFalseOp::getOperationName(),
          {builder.getNamedAttr("target", builder.getI64IntegerAttr(0))});
      address += 8;
      return jump;
    };
    Operation *inactive = skipIfFalse(kIssuedDeviceWorkActiveSlot);
    constexpr StringLiteral amount = "__udoncl_issued_device_work_amount";
    constexpr StringLiteral overflow = "__udoncl_issued_device_work_overflow";
    addSlot(amount, "SystemInt64", "null", false);
    addSlot(overflow, "SystemBoolean", "null", false);
    emitI64Constant(location, llvm::APInt(64, cost.getInt()), amount);
    emitPush(location, kIssuedDeviceWorkSlot);
    emitPush(location, amount);
    emitPush(location, kIssuedDeviceWorkSlot);
    emitExtern(location, "SystemInt64.__op_Addition__SystemInt64_SystemInt64__"
                         "SystemInt64");
    // Two nonnegative signed operands can only wrap to a negative result.
    emitI64Constant(location, llvm::APInt(64, 0), amount);
    emitPush(location, amount);
    emitPush(location, kIssuedDeviceWorkSlot);
    emitPush(location, overflow);
    emitExtern(location,
               "SystemInt64.__op_GreaterThan__SystemInt64_SystemInt64__"
               "SystemBoolean");
    Operation *withinRange = skipIfFalse(overflow);
    emitI64Constant(location, llvm::APInt(64, INT64_MAX),
                    kIssuedDeviceWorkSlot);
    auto done = builder.getI64IntegerAttr(static_cast<int64_t>(address));
    inactive->setAttr("target", done);
    withinRange->setAttr("target", done);
  }

  /// A word-texel transfer of a word range writes whole texels: it first
  /// copies the destination (mode 0, the material default) to the program's
  /// scratch texture, from which the words outside the range are kept.
  void emitTransferSnapshot(Location location, StringRef material,
                            StringRef destination) {
    if (!wordTexels())
      return;
    constexpr StringLiteral scratch = "__udoncl_transfer_scratch";
    constexpr StringLiteral property = "__udoncl_transfer_property_Previous";
    addSlot(scratch, "UnityEngineRenderTexture", "null", true);
    addSlot(property, "SystemString", "\"_VRC_TransferPrevious\"", false);
    emitTransferBlit(location, destination, scratch, material);
    emitPush(location, material);
    emitPush(location, property);
    emitPush(location, scratch);
    emitExtern(location, "UnityEngineMaterial.__SetTexture__SystemString_"
                         "UnityEngineTexture__SystemVoid");
  }

  /// Unbinds the snapshot once its transfer is issued: the next snapshot
  /// Blits into the scratch texture, and a Blit target bound as an input of
  /// its own material is undefined.
  void emitTransferRelease(Location location, StringRef material) {
    if (!wordTexels())
      return;
    constexpr StringLiteral property = "__udoncl_transfer_property_Previous";
    addSlot("__udoncl_null_texture", "UnityEngineTexture", "null", false);
    emitPush(location, material);
    emitPush(location, property);
    emitPush(location, "__udoncl_null_texture");
    emitExtern(location, "UnityEngineMaterial.__SetTexture__SystemString_"
                         "UnityEngineTexture__SystemVoid");
  }

  /// Blits a word fill of the RenderTexture in `destination`: Device words
  /// [offset / 4, (offset + size) / 4) take pattern word
  /// ((word - offset / 4) mod (patternBytes / 4)), read from the raw heap at
  /// byte address `pointer` when the command is issued. Every operand is a
  /// multiple of 4 and the pattern has at most kTransferPatternWords words.
  /// A statically known pattern length loads exactly `patternWords` words.
  void emitWordFillBlit(Location location, StringRef material,
                        StringRef destination, StringRef offset, StringRef size,
                        StringRef pointer, StringRef patternBytes,
                        std::optional<int> patternWords = std::nullopt) {
    constexpr StringLiteral width = "__udoncl_transfer_width";
    constexpr StringLiteral first = "__udoncl_transfer_first";
    constexpr StringLiteral count = "__udoncl_transfer_count";
    constexpr StringLiteral period = "__udoncl_transfer_period";
    constexpr StringLiteral base = "__udoncl_transfer_base";
    constexpr StringLiteral index = "__udoncl_transfer_index";
    constexpr StringLiteral word = "__udoncl_transfer_word";
    for (StringRef slot : {width, first, count, period, base, index, word})
      addSlot(slot, "SystemInt32", "0", false);
    emitTransferSnapshot(location, material, destination);
    emitPush(location, destination);
    emitPush(location, width);
    emitExtern(location, "UnityEngineRenderTexture.__get_width__SystemInt32");
    std::string two = immutableSlot("SystemInt32", "2");
    for (auto [bytes, words] : {std::pair{offset, StringRef(first)},
                                std::pair{size, StringRef(count)},
                                std::pair{patternBytes, StringRef(period)},
                                std::pair{pointer, StringRef(base)}}) {
      emitPush(location, bytes);
      emitPush(location, two);
      emitPush(location, words);
      emitExtern(location, "SystemInt32.__op_RightShift__SystemInt32_"
                           "SystemInt32__SystemInt32");
    }
    emitSetTransferInteger(location, material, "Mode", two);
    emitSetTransferInteger(location, material, "Width", width);
    emitSetTransferInteger(location, material, "First", first);
    emitSetTransferInteger(location, material, "Count", count);
    emitSetTransferInteger(location, material, "Period", period);
    // The pattern has at least one word; load words until the period ends.
    SmallVector<Operation *> loaded;
    for (int wordIndex = 0;
         wordIndex < patternWords.value_or(kTransferPatternWords);
         ++wordIndex) {
      std::string offsetSlot =
          immutableSlot("SystemInt32", std::to_string(wordIndex));
      if (wordIndex && !patternWords)
        loaded.push_back(
            emitBranchUnless(location, offsetSlot, period, "LessThan"));
      emitBinaryI32(location, base, offsetSlot, index, "Addition");
      emitPush(location, rawHeapSlot);
      emitPush(location, index);
      emitPush(location, word);
      emitExtern(location, "SystemInt32Array.__Get__SystemInt32__SystemInt32");
      emitSetTransferInteger(location, material,
                             "Word" + std::to_string(wordIndex), word);
    }
    for (Operation *branch : loaded)
      branch->setAttr("target",
                      builder.getI64IntegerAttr(static_cast<int64_t>(address)));
    addSlot("__udoncl_null_texture", "UnityEngineTexture", "null", false);
    emitTransferBlit(location, "__udoncl_null_texture", destination, material);
    emitTransferRelease(location, material);
    // The material is shared with whole-buffer copies and the generated
    // binding's uploads, which expect the default whole-surface copy mode.
    emitSetTransferInteger(location, material, "Mode",
                           immutableSlot("SystemInt32", "0"));
  }

  /// Blits a word-range copy: Device words [destinationOffset / 4,
  /// (destinationOffset + size) / 4) of the RenderTexture in `destination`
  /// take the words of `source` starting at sourceOffset / 4, and every
  /// other destination word keeps its contents. Every operand is a multiple
  /// of 4; the two surfaces may have different shapes.
  void emitWordRangeCopyBlit(Location location, StringRef material,
                             StringRef source, StringRef destination,
                             StringRef sourceOffset,
                             StringRef destinationOffset, StringRef size) {
    constexpr StringLiteral width = "__udoncl_transfer_width";
    constexpr StringLiteral first = "__udoncl_transfer_first";
    constexpr StringLiteral count = "__udoncl_transfer_count";
    constexpr StringLiteral delta = "__udoncl_transfer_delta";
    for (StringRef slot : {width, first, count, delta})
      addSlot(slot, "SystemInt32", "0", false);
    emitTransferSnapshot(location, material, destination);
    emitPush(location, destination);
    emitPush(location, width);
    emitExtern(location, "UnityEngineRenderTexture.__get_width__SystemInt32");
    std::string two = immutableSlot("SystemInt32", "2");
    for (auto [bytes, words] : {std::pair{destinationOffset, StringRef(first)},
                                std::pair{size, StringRef(count)},
                                std::pair{sourceOffset, StringRef(delta)}}) {
      emitPush(location, bytes);
      emitPush(location, two);
      emitPush(location, words);
      emitExtern(location, "SystemInt32.__op_RightShift__SystemInt32_"
                           "SystemInt32__SystemInt32");
    }
    emitBinaryI32(location, delta, first, delta, "Subtraction");
    emitSetTransferInteger(location, material, "Mode",
                           immutableSlot("SystemInt32", "1"));
    emitSetTransferInteger(location, material, "Width", width);
    emitSetTransferInteger(location, material, "First", first);
    emitSetTransferInteger(location, material, "Count", count);
    emitSetTransferInteger(location, material, "Delta", delta);
    emitTransferBlit(location, source, destination, material);
    emitTransferRelease(location, material);
    // The material is shared with whole-buffer copies and the generated
    // binding's uploads, which expect the default whole-surface copy mode.
    emitSetTransferInteger(location, material, "Mode",
                           immutableSlot("SystemInt32", "0"));
  }

  void emitPush(Location location, StringRef slot) {
    create(location, vm::PushOp::getOperationName(),
           {builder.getNamedAttr("slot", builder.getStringAttr(slot))});
    address += 8;
  }

  void emitExtern(Location location, StringRef signature) {
    create(
        location, vm::ExternOp::getOperationName(),
        {builder.getNamedAttr("signature", builder.getStringAttr(signature))});
    address += 8;
  }

  void emitCopy(Location location, StringRef source, StringRef destination) {
    emitPush(location, source);
    emitPush(location, destination);
    create(location, vm::CopyOp::getOperationName());
    address += 4;
  }

  Operation *emitJump(Location location, int64_t target) {
    Operation *operation = create(
        location, vm::JumpOp::getOperationName(),
        {builder.getNamedAttr("target", builder.getI64IntegerAttr(target))});
    address += 8;
    return operation;
  }

  ModuleOp module;
  OpBuilder builder;
  uint64_t address = 0;
  SmallVector<Slot> slots;
  SmallVector<Attribute> exports;
  llvm::DenseMap<Operation *, UdonSharpMethodABI> methodABIs;
  llvm::DenseMap<Operation *, FunctionPlan> functionPlans;
  llvm::DenseMap<Value, std::string> interproceduralValueSlots;
  llvm::DenseMap<Value, unsigned> allocatorDirectColors;
  bool hasWritableAllocationPlan = false;
  llvm::DenseSet<Operation *> materializedConstants;
  llvm::DenseMap<Operation *, ConstantPoolLocation> pooledConstants;
  SmallVector<uint32_t> constantPoolValues;
  uint64_t constantPoolWordBase = 0;
  llvm::StringMap<std::string> scalarRegisterSlots;
  llvm::StringMap<std::string> asyncPersistentSlots;
  llvm::StringMap<GlobalPlan> globalPlans;
  llvm::StringMap<unsigned> globalBankIndices;
  SmallVector<GlobalBankPlan> globalBanks;
  llvm::StringMap<std::string> sharedConstantSlots;
  llvm::StringMap<std::string> immutableSlots;
  std::map<std::string, std::string> residentLiteralSlots;
  std::map<std::string, std::string> allocatorResidentSlots;
  std::map<std::string, ResidentLiteralRequest> residentLiteralRequests;
  unsigned sharedConstantIndex = 0;
  llvm::StringMap<std::string> variableSlots;
  llvm::StringMap<DispatchMaterialPlan> materialPlans;
  llvm::StringSet<> variableSlotNames;
  llvm::StringMap<uint64_t> rawGlobalBases;
  llvm::StringMap<DenseI8ArrayAttr> rawGlobalInitializers;
  SmallVector<std::pair<std::string, unsigned>> rawAddressCandidates;
  llvm::StringMap<std::string> cachedRawGlobalSlots;
  SmallVector<std::pair<uint64_t, std::string>> cachedRawGlobalBases;
  llvm::DenseMap<Operation *, std::string> cachedReturnAddressSlots;
  llvm::DenseMap<Operation *, uint64_t> rawAllocaBases;
  SmallVector<RawObjectPlan> rawObjects;
  SmallVector<UnityBufferPoolEntry> unityBufferPool;
  llvm::SmallSet<int64_t, 8> rematerializedUnityBufferIds;
  uint64_t rawHeapBytes = 0;
  uint64_t vaStackWords = 0;
  uint64_t byteHeapBytes = 0;
  /// The initial image of the Byte heap, its first bytes; null when the heap
  /// starts all zero.
  DenseI8ArrayAttr byteHeapImage;
  ArrayAttr byteHeapObjects;
  /// The length of the UInt16 heap, and its initial image, its first
  /// elements; null when the heap starts all zero.
  uint64_t uint16HeapLength = 0;
  DenseI16ArrayAttr uint16HeapImage;
  /// The objects of `vrc.typed_heaps`: the split objects and their parts.
  ArrayAttr splitObjects;
  unsigned materializationLimit = 0;
  unsigned rawAddressCacheLimit = 0;
  unsigned rawAddressCacheCandidateCount = 0;
  unsigned unityBufferIdRematerializationCount = 0;
  unsigned unityBufferIdRematerializationAddressDelta = 0;
  unsigned unityBufferIdRematerializationAttempts = 0;
  bool enforceCapacity = true;
  unsigned requestedScalarRegisterBudget = 16;
  unsigned minimumScalarRegisterCount = 16;
  bool externalRawHeapInitialization = false;
  SmallVector<std::pair<Operation *, func::FuncOp>> callRelocations;
  SmallVector<AsyncResumeTarget> asyncResumeTargets;
  SmallVector<std::pair<Operation *, Block *>> asyncResumeRelocations;
  llvm::DenseMap<Block *, uint64_t> globalBlockAddresses;
  uint64_t callReturnIndex = 0;
  static constexpr StringLiteral globalInitializedSlot =
      "__vrc_globals_initialized";
  static constexpr StringLiteral globalOneSlot = "__vrc_globals_one";
  static constexpr StringLiteral globalReadySlot = "__vrc_globals_ready";
  static constexpr StringLiteral rawHeapSlot = "__vrc_raw_heap";
  static constexpr StringLiteral rawHeapLengthSlot = "__vrc_raw_heap_length";
  static constexpr StringLiteral vaStackSlot = "__vrc_va_stack";
  static constexpr StringLiteral vaStackLengthSlot = "__vrc_va_stack_length";
  static constexpr StringLiteral byteHeapSlot = "__vrc_byte_heap";
  static constexpr StringLiteral byteHeapLengthSlot = "__vrc_byte_heap_length";
  static constexpr StringLiteral byteHeapByteSlot = "__vrc_byte_heap_byte";
  static constexpr StringLiteral byteHeapMaskedSlot = "__vrc_byte_heap_masked";
  static constexpr StringLiteral uint16HeapSlot = "__vrc_uint16_heap";
  static constexpr StringLiteral uint16HeapLengthSlot =
      "__vrc_uint16_heap_length";
  static constexpr StringLiteral uint16HeapValueSlot =
      "__vrc_uint16_heap_value";
  static constexpr StringLiteral uint16HeapMaskedSlot =
      "__vrc_uint16_heap_masked";
  static constexpr StringLiteral doubleTransientSlot = "__vrc_double_transient";
  static constexpr StringLiteral asyncResumeStateSlot =
      "__udoncl_async_resume_state";
  static constexpr StringLiteral asyncCompletionStatusSlot =
      "__udoncl_async_completion_status";
  static constexpr StringLiteral asyncCompletionObjectSlot =
      "__udoncl_async_completion_object";
  static constexpr StringLiteral asyncPendingObjectSlot =
      "__udoncl_async_pending_object";
  static constexpr StringLiteral asyncPendingYieldSlot =
      "__udoncl_async_pending_yield";
  static constexpr StringLiteral asyncCommandKindSlot =
      "__udoncl_async_command_kind";
  static constexpr StringLiteral asyncCommandBufferSlot =
      "__udoncl_async_command_buffer";
  static constexpr StringLiteral asyncCommandOffsetSlot =
      "__udoncl_async_command_offset";
  static constexpr StringLiteral asyncCommandSizeSlot =
      "__udoncl_async_command_size";
  static constexpr StringLiteral asyncCommandPointerSlot =
      "__udoncl_async_command_pointer";
  static constexpr StringLiteral asyncEventSlot = "__udoncl_async_event";
};

struct LowerUdonHLToUdonAsmPass
    : impl::LowerUdonHLToUdonAsmPassBase<LowerUdonHLToUdonAsmPass> {
  LowerUdonHLToUdonAsmPass() = default;
  explicit LowerUdonHLToUdonAsmPass(bool measurementOnly)
      : measurementOnly(measurementOnly) {}

  static unsigned addressCount(ModuleOp module) {
    auto data = module->getAttrOfType<ArrayAttr>("udonasm.data");
    llvm::StringSet<> externs;
    module.walk([&](vm::ExternOp operation) {
      externs.insert(operation.getSignature());
    });
    return (data ? data.size() : 0) + externs.size();
  }

  void runOnOperation() override {
    constexpr unsigned physicalAddressLimit = kUdonHeapMaximumCapacity;
    std::optional<std::string> inputFingerprint;
    if (measurementOnly ||
        getOperation()->hasAttr("vrc.host_scalar_lowering_plan"))
      inputFingerprint = hostStorageIRFingerprint(getOperation());
    unsigned finalDataSlotReserve = 0;
    if (auto configured = getOperation()->getAttrOfType<IntegerAttr>(
            "vrc.final_data_slot_reserve")) {
      if (configured.getInt() < 0 ||
          configured.getInt() >= physicalAddressLimit) {
        getOperation().emitError(
            "vrc.final_data_slot_reserve must be smaller than the Udon heap "
            "maximum capacity");
        signalPassFailure();
        return;
      }
      finalDataSlotReserve = static_cast<unsigned>(configured.getInt());
    }
    unsigned addressLimit = physicalAddressLimit - finalDataSlotReserve;
    struct ProbeResult {
      unsigned addresses;
      unsigned dataSlots;
      unsigned addressCacheCandidates;
      bool hasLiteralAccumulator;
    };
    unsigned dataSlotCapacity = addressLimit;
    if (auto configured = getOperation()->getAttrOfType<IntegerAttr>(
            "vrc.data_slot_capacity"))
      if (configured.getInt() > 0 &&
          configured.getInt() <= physicalAddressLimit)
        dataSlotCapacity =
            std::min(addressLimit, static_cast<unsigned>(configured.getInt()));
    getOperation()->setAttr(
        "vrc.data_slot_capacity",
        IntegerAttr::get(IntegerType::get(getOperation().getContext(), 32),
                         dataSlotCapacity));
    unsigned scalarRegisterBudget = 16;
    if (auto configured = getOperation()->getAttrOfType<IntegerAttr>(
            "vrc.scalar_register_budget"))
      scalarRegisterBudget = static_cast<unsigned>(configured.getInt());
    if (!measurementOnly &&
        getOperation()->hasAttr("vrc.host_storage_capacity_verification")) {
      auto plan = getOperation()->getAttrOfType<DictionaryAttr>(
          "vrc.host_scalar_lowering_plan");
      auto read = [&](StringRef name) -> FailureOr<unsigned> {
        auto value = plan ? plan.getAs<IntegerAttr>(name) : IntegerAttr();
        if (!value || value.getInt() < 0 ||
            static_cast<uint64_t>(value.getInt()) >
                std::numeric_limits<unsigned>::max())
          return failure();
        return static_cast<unsigned>(value.getInt());
      };
      auto schema = read("schema_version");
      auto materialization = read("materialization_limit");
      auto registers = read("scalar_register_budget");
      auto rematerialization = read("unity_buffer_id_rematerialization_count");
      auto rematerializationDelta =
          read("unity_buffer_id_rematerialization_address_delta");
      auto rematerializationAttempts =
          read("unity_buffer_id_rematerialization_attempts");
      auto cache = read("raw_address_cache_limit");
      auto expectedAddresses = read("expected_address_count");
      auto expectedData = read("expected_data_slot_count");
      auto expectedExterns = read("expected_unique_extern_count");
      auto expectedAddressLimit = read("address_limit");
      auto expectedDataCapacity = read("data_slot_capacity");
      auto expectedReserve = read("final_data_slot_reserve");
      auto expectedReduction = read("required_reduction");
      auto fingerprint =
          plan ? plan.getAs<StringAttr>("ir_fingerprint") : StringAttr();
      if (!plan || plan.size() != 15 || failed(schema) || *schema != 1 ||
          failed(materialization) || failed(registers) ||
          failed(rematerialization) || failed(rematerializationDelta) ||
          failed(rematerializationAttempts) || failed(cache) ||
          failed(expectedAddresses) || failed(expectedData) ||
          failed(expectedExterns) || failed(expectedAddressLimit) ||
          failed(expectedDataCapacity) || failed(expectedReserve) ||
          failed(expectedReduction) || *expectedReduction != 0 ||
          *expectedAddresses != *expectedData + *expectedExterns ||
          *expectedAddressLimit != addressLimit ||
          *expectedDataCapacity != dataSlotCapacity ||
          *expectedReserve != finalDataSlotReserve || !fingerprint ||
          !inputFingerprint || fingerprint.getValue() != *inputFingerprint) {
        getOperation().emitError("invalid or stale Host scalar lowering plan");
        signalPassFailure();
        return;
      }
      getOperation()->setAttr(
          "vrc.scalar_register_budget",
          IntegerAttr::get(IntegerType::get(getOperation().getContext(), 32),
                           *registers));
      ScalarLoweringOptions options;
      options.materializationLimit = *materialization;
      options.rawAddressCacheLimit = *cache;
      options.unityBufferIdRematerializationCount = *rematerialization;
      options.unityBufferIdRematerializationAddressDelta =
          *rematerializationDelta;
      options.unityBufferIdRematerializationAttempts =
          *rematerializationAttempts;
      if (failed(ScalarLowering(getOperation(), options).run())) {
        signalPassFailure();
        return;
      }
      unsigned addresses = addressCount(getOperation());
      auto data = getOperation()->getAttrOfType<ArrayAttr>("udonasm.data");
      unsigned dataSlots = data ? data.size() : 0;
      if (addresses != *expectedAddresses || dataSlots != *expectedData ||
          addresses - dataSlots != *expectedExterns) {
        getOperation().emitError()
            << "Host scalar lowering result does not match its selected plan; "
               "expected address/data/extern="
            << *expectedAddresses << "/" << *expectedData << "/"
            << *expectedExterns << ", actual=" << addresses << "/" << dataSlots
            << "/" << addresses - dataSlots;
        signalPassFailure();
      }
      return;
    }
    auto probe = [&](unsigned materializationLimit, unsigned registerBudget,
                     unsigned rematerializationCount,
                     unsigned addressCacheLimit = 0) -> FailureOr<ProbeResult> {
      Operation *cloned = getOperation()->clone();
      ModuleOp module = cast<ModuleOp>(cloned);
      module->setAttr(
          "vrc.scalar_register_budget",
          IntegerAttr::get(IntegerType::get(module.getContext(), 32),
                           registerBudget));
      ScalarLoweringOptions options;
      options.materializationLimit = materializationLimit;
      options.rawAddressCacheLimit = addressCacheLimit;
      options.unityBufferIdRematerializationCount = rematerializationCount;
      options.enforceCapacity = false;
      if (failed(ScalarLowering(module, options).run())) {
        cloned->erase();
        return failure();
      }
      unsigned count = addressCount(module);
      unsigned dataSlots = 0;
      bool hasLiteralAccumulator = false;
      unsigned addressCacheCandidates = 0;
      if (auto data = module->getAttrOfType<ArrayAttr>("udonasm.data")) {
        dataSlots = data.size();
        for (Attribute attribute : data) {
          auto slot = dyn_cast<DictionaryAttr>(attribute);
          auto name = slot ? slot.getAs<StringAttr>("name") : StringAttr();
          hasLiteralAccumulator |=
              name && name.getValue() == "__vrc_return_address_i32";
        }
      }
      if (auto report =
              module->getAttrOfType<DictionaryAttr>("udonasm.storage_report"))
        if (auto candidates =
                report.getAs<IntegerAttr>("address_cache_candidate_count"))
          addressCacheCandidates = static_cast<unsigned>(candidates.getUInt());
      cloned->erase();
      return ProbeResult{count, dataSlots, addressCacheCandidates,
                         hasLiteralAccumulator};
    };
    auto pressure = [&](const ProbeResult &result) {
      unsigned totalOverflow =
          result.addresses > addressLimit ? result.addresses - addressLimit : 0;
      unsigned dataOverflow = result.dataSlots > dataSlotCapacity
                                  ? result.dataSlots - dataSlotCapacity
                                  : 0;
      return std::make_tuple(std::max(totalOverflow, dataOverflow),
                             totalOverflow + dataOverflow, result.addresses,
                             result.dataSlots);
    };
    auto requiredReduction = [&](const ProbeResult &result) {
      return std::get<0>(pressure(result));
    };
    auto unmaterialized = probe(0, scalarRegisterBudget, 0);
    if (failed(unmaterialized)) {
      signalPassFailure();
      return;
    }
    unsigned materializationLimit = 0;
    ProbeResult best = *unmaterialized;
    if (requiredReduction(best)) {
      // A fixed cap leaves large, otherwise valid Host programs with one Udon
      // Heap slot per scalar identity. Let the existing interprocedural
      // coloring and typed-spill allocator own every eligible integer
      // constant once direct declarations exceed the target address space.
      materializationLimit = best.addresses;
      auto materialized = probe(materializationLimit, scalarRegisterBudget, 0);
      if (failed(materialized)) {
        signalPassFailure();
        return;
      }
      best = *materialized;
    }
    if (requiredReduction(best) && scalarRegisterBudget > 1) {
      unsigned overflow = requiredReduction(best);
      unsigned reduction = std::min(overflow, scalarRegisterBudget - 1);
      unsigned reducedBudget = scalarRegisterBudget - reduction;
      auto reduced = probe(materializationLimit, reducedBudget, 0);
      if (failed(reduced)) {
        signalPassFailure();
        return;
      }
      if (pressure(*reduced) < pressure(best)) {
        scalarRegisterBudget = reducedBudget;
        best = *reduced;
        getOperation()->setAttr(
            "vrc.scalar_register_budget",
            IntegerAttr::get(IntegerType::get(getOperation().getContext(), 32),
                             reducedBudget));
      }
    }
    unsigned unityBufferIdRematerializationCount = 0;
    unsigned unityBufferIdRematerializationAddressDelta = 0;
    unsigned unityBufferIdRematerializationAttempts = 0;
    unsigned selectorBaselineAddresses = best.addresses;
    auto pool =
        getOperation()->getAttrOfType<ArrayAttr>("vrc.unity_buffer_pool");
    unsigned poolSize = pool ? pool.size() : 0;
    while (requiredReduction(best) &&
           unityBufferIdRematerializationAttempts < 2 &&
           unityBufferIdRematerializationCount < poolSize) {
      unsigned extra = requiredReduction(best);
      if (!unityBufferIdRematerializationCount && !best.hasLiteralAccumulator)
        ++extra;
      unsigned candidateCount =
          std::min(poolSize, unityBufferIdRematerializationCount + extra);
      if (candidateCount == unityBufferIdRematerializationCount)
        break;
      auto rematerialized =
          probe(materializationLimit, scalarRegisterBudget, candidateCount);
      ++unityBufferIdRematerializationAttempts;
      if (failed(rematerialized)) {
        signalPassFailure();
        return;
      }
      if (pressure(*rematerialized) < pressure(best)) {
        unityBufferIdRematerializationCount = candidateCount;
        best = *rematerialized;
      } else
        break;
    }
    unityBufferIdRematerializationAddressDelta =
        selectorBaselineAddresses > best.addresses
            ? selectorBaselineAddresses - best.addresses
            : 0;
    // Optional address caches consume Udon Heap addresses but can also remove
    // literal-synthesis EXTERN signatures. Trial the exact remaining capacity
    // after semantic placement instead of disabling caches for programs that
    // needed constant pooling or relying on a fixed reserve.
    unsigned rawAddressCacheLimit = std::min(
        best.dataSlots < dataSlotCapacity ? dataSlotCapacity - best.dataSlots
                                          : 0,
        best.addresses < addressLimit ? addressLimit - best.addresses : 0);
    // Every address-cache candidate consumes at most one data slot. When all
    // candidates fit in the remaining address and data-slot headroom, the
    // already-computed candidate count proves capacity without cloning and
    // lowering the whole module a second time. Capacity-constrained programs
    // retain the exact trial below because shared immutable slots can allow a
    // useful prefix larger than a conservative slot-count bound.
    if (!measurementOnly &&
        rawAddressCacheLimit >= best.addressCacheCandidates) {
      rawAddressCacheLimit = best.addressCacheCandidates;
    } else if (rawAddressCacheLimit) {
      auto cached =
          probe(materializationLimit, scalarRegisterBudget,
                unityBufferIdRematerializationCount, rawAddressCacheLimit);
      if (failed(cached)) {
        signalPassFailure();
        return;
      }
      // Helper scratch introduced by a selected cache may make the nominal
      // slot headroom optimistic. Retry with the measured overflow removed.
      for (unsigned retry = 0; requiredReduction(*cached) && retry < 2;
           ++retry) {
        unsigned reduction = requiredReduction(*cached);
        rawAddressCacheLimit = reduction >= rawAddressCacheLimit
                                   ? 0
                                   : rawAddressCacheLimit - reduction;
        cached =
            probe(materializationLimit, scalarRegisterBudget,
                  unityBufferIdRematerializationCount, rawAddressCacheLimit);
        if (failed(cached)) {
          signalPassFailure();
          return;
        }
      }
      if (requiredReduction(*cached))
        rawAddressCacheLimit = 0;
      else
        best = *cached;
    }
    if (measurementOnly) {
      Builder builder(getOperation().getContext());
      getOperation()->setAttr(
          "vrc.host_scalar_lowering_plan",
          builder.getDictionaryAttr({
              builder.getNamedAttr("schema_version",
                                   builder.getI32IntegerAttr(1)),
              builder.getNamedAttr(
                  "materialization_limit",
                  builder.getI64IntegerAttr(materializationLimit)),
              builder.getNamedAttr(
                  "scalar_register_budget",
                  builder.getI64IntegerAttr(scalarRegisterBudget)),
              builder.getNamedAttr("unity_buffer_id_rematerialization_count",
                                   builder.getI64IntegerAttr(
                                       unityBufferIdRematerializationCount)),
              builder.getNamedAttr(
                  "unity_buffer_id_rematerialization_address_delta",
                  builder.getI64IntegerAttr(
                      unityBufferIdRematerializationAddressDelta)),
              builder.getNamedAttr("unity_buffer_id_rematerialization_attempts",
                                   builder.getI64IntegerAttr(
                                       unityBufferIdRematerializationAttempts)),
              builder.getNamedAttr(
                  "raw_address_cache_limit",
                  builder.getI64IntegerAttr(rawAddressCacheLimit)),
              builder.getNamedAttr("expected_address_count",
                                   builder.getI64IntegerAttr(best.addresses)),
              builder.getNamedAttr("expected_data_slot_count",
                                   builder.getI64IntegerAttr(best.dataSlots)),
              builder.getNamedAttr(
                  "expected_unique_extern_count",
                  builder.getI64IntegerAttr(best.addresses - best.dataSlots)),
              builder.getNamedAttr("address_limit",
                                   builder.getI64IntegerAttr(addressLimit)),
              builder.getNamedAttr("data_slot_capacity",
                                   builder.getI64IntegerAttr(dataSlotCapacity)),
              builder.getNamedAttr(
                  "final_data_slot_reserve",
                  builder.getI64IntegerAttr(finalDataSlotReserve)),
              builder.getNamedAttr(
                  "required_reduction",
                  builder.getI64IntegerAttr(requiredReduction(best))),
              builder.getNamedAttr("ir_fingerprint",
                                   builder.getStringAttr(*inputFingerprint)),
          }));
      getOperation()->setAttr(
          "vrc.host_storage_capacity_measurement",
          DictionaryAttr::get(
              getOperation().getContext(),
              {NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "schema_version"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 32), 1)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "address_count"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       best.addresses)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "data_slot_count"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       best.dataSlots)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "unique_extern_count"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       best.addresses - best.dataSlots)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "address_limit"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       addressLimit)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "data_slot_capacity"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       dataSlotCapacity)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "final_data_slot_reserve"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       finalDataSlotReserve)),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(),
                                   "required_reduction"),
                   IntegerAttr::get(
                       IntegerType::get(getOperation().getContext(), 64),
                       requiredReduction(best))),
               NamedAttribute(
                   StringAttr::get(getOperation().getContext(), "fits"),
                   BoolAttr::get(getOperation().getContext(),
                                 !requiredReduction(best)))}));
      return;
    }
    ScalarLoweringOptions options;
    options.materializationLimit = materializationLimit;
    options.rawAddressCacheLimit = rawAddressCacheLimit;
    options.unityBufferIdRematerializationCount =
        unityBufferIdRematerializationCount;
    options.unityBufferIdRematerializationAddressDelta =
        unityBufferIdRematerializationAddressDelta;
    options.unityBufferIdRematerializationAttempts =
        unityBufferIdRematerializationAttempts;
    if (failed(ScalarLowering(getOperation(), options).run())) {
      signalPassFailure();
      return;
    }
    unsigned addresses = addressCount(getOperation());
    if (addresses > addressLimit) {
      auto data = getOperation()->getAttrOfType<ArrayAttr>("udonasm.data");
      llvm::StringSet<> externs;
      getOperation().walk([&](vm::ExternOp operation) {
        externs.insert(operation.getSignature());
      });
      auto report = getOperation()->getAttrOfType<DictionaryAttr>(
          "udonasm.storage_report");
      auto arraySize = [&](StringRef name) -> size_t {
        auto value = report ? report.getAs<ArrayAttr>(name) : ArrayAttr();
        return value ? value.size() : 0;
      };
      auto categoryCounts =
          report ? report.getAs<DictionaryAttr>("slot_category_counts")
                 : DictionaryAttr();
      auto categoryCount = [&](StringRef name) -> int64_t {
        auto value = categoryCounts ? categoryCounts.getAs<IntegerAttr>(name)
                                    : IntegerAttr();
        return value ? value.getInt() : 0;
      };
      auto typeCounts = [&](StringRef name) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        stream << "{";
        auto values = report ? report.getAs<ArrayAttr>(name) : ArrayAttr();
        if (values) {
          for (auto [index, value] : llvm::enumerate(values)) {
            auto item = dyn_cast<DictionaryAttr>(value);
            if (!item)
              continue;
            if (index)
              stream << ",";
            stream << item.getAs<StringAttr>("type").getValue() << ":"
                   << item.getAs<IntegerAttr>("count").getInt();
          }
        }
        stream << "}";
        stream.flush();
        return text;
      };
      if (getOperation()->hasAttr("vrc.debug_compiler_phases") && report) {
        auto dumpSlots = [&](StringRef category, StringRef name) {
          auto values = report.getAs<ArrayAttr>(name);
          if (!values)
            return;
          for (Attribute value : values) {
            auto item = dyn_cast<DictionaryAttr>(value);
            if (!item)
              continue;
            llvm::errs() << "udonclc-storage-slot category=" << category
                         << " name="
                         << item.getAs<StringAttr>("name").getValue()
                         << " type="
                         << item.getAs<StringAttr>("type").getValue() << "\n";
          }
        };
        dumpSlots("constant", "constant_slots");
        dumpSlots("other", "other_slots");
      }
      getOperation().emitError()
          << "Udon program requires " << addresses
          << " heap/extern addresses after constant materialization; limit is "
          << addressLimit << " (data=" << (data ? data.size() : 0)
          << ", externs=" << externs.size()
          << ", fixed=" << arraySize("fixed_named_slots")
          << ", scalar_registers=" << arraySize("scalar_registers")
          << ", async_persistent=" << arraySize("async_persistent_values")
          << ", typed_global_arrays=" << arraySize("typed_global_arrays")
          << ", constants=" << categoryCount("constant")
          << ", other=" << categoryCount("other")
          << ", constant_types=" << typeCounts("constant_slot_types")
          << ", other_types=" << typeCounts("other_slot_types") << ")";
      signalPassFailure();
    }
  }

private:
  bool measurementOnly = false;
};
} // namespace

std::unique_ptr<Pass> createHostStorageMeasurementLoweringPass() {
  return std::make_unique<LowerUdonHLToUdonAsmPass>(true);
}

} // namespace vrc
