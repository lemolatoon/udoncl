#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "udoncl/array.h"
#include "udoncl/string.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LOWERHOSTOBJECTINTRINSICSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

/// The type of an intrinsic operand or result.
enum class Kind { String, Int32Array, RawPointer, I32 };

/// A name-recognized Host intrinsic. It becomes the UdonHL operation
/// `operation`, or, when `signature` is set, a `udonhl.extern_call` of that
/// static Udon extern.
struct Intrinsic {
  StringRef operation;
  StringRef signature;
  SmallVector<Kind, 3> operands;
  SmallVector<Kind, 1> results;
};

std::optional<Intrinsic> intrinsic(StringRef name) {
  if (name == "udonStringLength")
    return Intrinsic{host::StringLengthOp::getOperationName(),
                     {},
                     {Kind::String},
                     {Kind::I32}};
  if (name == "udonStringCodeUnitAt")
    return Intrinsic{host::StringCodeUnitOp::getOperationName(),
                     {},
                     {Kind::String, Kind::I32},
                     {Kind::I32}};
  if (name == "udonStringFromUtf16")
    return Intrinsic{host::StringFromUtf16Op::getOperationName(),
                     {},
                     {Kind::RawPointer, Kind::I32},
                     {Kind::String}};
  if (name == "udonInt32ArrayLength")
    return Intrinsic{host::Int32ArrayLengthOp::getOperationName(),
                     {},
                     {Kind::Int32Array},
                     {Kind::I32}};
  if (name == "udonInt32ArrayGet")
    return Intrinsic{host::Int32ArrayGetOp::getOperationName(),
                     {},
                     {Kind::Int32Array, Kind::I32},
                     {Kind::I32}};
  if (name == "udonInt32ArraySet")
    return Intrinsic{host::Int32ArraySetOp::getOperationName(),
                     {},
                     {Kind::Int32Array, Kind::I32, Kind::I32},
                     {}};
  if (name == "udonRawMemoryArray")
    return Intrinsic{
        host::RawMemoryArrayOp::getOperationName(), {}, {}, {Kind::Int32Array}};
  if (name == "udonRawMemoryWordIndex")
    return Intrinsic{host::RawWordIndexOp::getOperationName(),
                     {},
                     {Kind::RawPointer},
                     {Kind::I32}};
  // The message is a System.String passed as the System.Object parameter.
  if (name == "udonDebugLog")
    return Intrinsic{{},
                     "UnityEngineDebug.__Log__SystemObject__SystemVoid",
                     {Kind::String},
                     {}};
  if (name == "udonDebugLogWarning")
    return Intrinsic{{},
                     "UnityEngineDebug.__LogWarning__SystemObject__SystemVoid",
                     {Kind::String},
                     {}};
  if (name == "udonDebugLogError")
    return Intrinsic{{},
                     "UnityEngineDebug.__LogError__SystemObject__SystemVoid",
                     {Kind::String},
                     {}};
  return std::nullopt;
}

bool matches(Type type, Kind kind) {
  auto pointer = dyn_cast<host::PtrType>(type);
  switch (kind) {
  case Kind::String:
    return pointer && pointer.getAddressSpace() == UDONCL_STRING_ADDRESS_SPACE;
  case Kind::Int32Array:
    return pointer &&
           pointer.getAddressSpace() == UDONCL_INT32_ARRAY_ADDRESS_SPACE;
  case Kind::RawPointer:
    return pointer && pointer.getAddressSpace() == 0;
  case Kind::I32:
    return type.isInteger(32);
  }
  return false;
}

struct LowerHostObjectIntrinsicsPass
    : impl::LowerHostObjectIntrinsicsPassBase<LowerHostObjectIntrinsicsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<func::CallOp> calls;
    module.walk([&](func::CallOp call) {
      if (intrinsic(call.getCallee()))
        calls.push_back(call);
    });
    for (func::CallOp call : calls) {
      Intrinsic spec = *intrinsic(call.getCallee());
      if (call.getNumOperands() != spec.operands.size() ||
          call.getNumResults() != spec.results.size()) {
        call.emitError("malformed Udon Host object intrinsic signature");
        signalPassFailure();
        return;
      }
      if (llvm::any_of(llvm::zip(call.getOperandTypes(), spec.operands),
                       [](auto pair) {
                         return !matches(std::get<0>(pair), std::get<1>(pair));
                       }) ||
          llvm::any_of(llvm::zip(call.getResultTypes(), spec.results),
                       [](auto pair) {
                         return !matches(std::get<0>(pair), std::get<1>(pair));
                       })) {
        call.emitError("Udon Host object intrinsic has incompatible types");
        signalPassFailure();
        return;
      }
      OpBuilder builder(call);
      Operation *replacement;
      if (!spec.signature.empty()) {
        replacement = host::ExternCallOp::create(
            builder, call.getLoc(), call.getResultTypes(),
            builder.getStringAttr(spec.signature), call.getOperands());
      } else {
        OperationState state(call.getLoc(), spec.operation);
        state.addOperands(call.getOperands());
        state.addTypes(call.getResultTypes());
        replacement = builder.create(state);
      }
      call.replaceAllUsesWith(replacement->getResults());
      call.erase();
    }
    SmallVector<func::FuncOp> declarations;
    for (func::FuncOp function : module.getOps<func::FuncOp>())
      if (function.isExternal() && intrinsic(function.getSymName()) &&
          function.use_empty())
        declarations.push_back(function);
    for (func::FuncOp function : declarations)
      function.erase();
  }
};
} // namespace
} // namespace vrc
