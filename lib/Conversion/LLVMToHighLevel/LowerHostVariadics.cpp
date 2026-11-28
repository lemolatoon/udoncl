// Clang -target spir keeps the va_arg instruction: no backend fixes a
// variadic calling convention for SPIR, so UdonCL defines one. This pass
// lowers it on the LLVM dialect of the whole linked Host program. The
// variadic arguments live in the va stack, a SystemInt32Array of their own
// (udonhl.va_stack_get/set), and a va_list holds a word index into it: each
// variadic function takes the index of its first variadic argument in place
// of `...`, each variadic call stores its (already promoted) variadic
// arguments at constant indices of its caller's static region, and va_start,
// va_arg, va_copy and va_end become reads and writes of the index the
// va_list holds.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LOWERHOSTVARIADICSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {
namespace host = ::vrc::udonhl;

constexpr StringLiteral slotTypes =
    "a Host variadic slot holds an integer of at most 64 bits, a float, a "
    "double or a pointer";

/// The va stack words of the slot of a variadic value: 1 for an integer of
/// at most 32 bits, a float or a raw pointer, 2 for an i64 or a double. A
/// Udon object pointer (another address space) is not raw memory and has no
/// slot.
std::optional<unsigned> slotWords(Type type) {
  if (auto pointer = dyn_cast<LLVM::LLVMPointerType>(type))
    return pointer.getAddressSpace() == 0 ? std::optional<unsigned>(1)
                                          : std::nullopt;
  if (auto integer = dyn_cast<IntegerType>(type)) {
    if (integer.getWidth() <= 32)
      return 1;
    if (integer.getWidth() == 64)
      return 2;
    return std::nullopt;
  }
  if (type.isF32())
    return 1;
  if (type.isF64())
    return 2;
  return std::nullopt;
}

/// The function type with a trailing i32 va stack index in place of `...`.
LLVM::LLVMFunctionType lowerFunctionType(LLVM::LLVMFunctionType type) {
  SmallVector<Type> parameters(type.getParams());
  parameters.push_back(IntegerType::get(type.getContext(), 32));
  return LLVM::LLVMFunctionType::get(type.getReturnType(), parameters,
                                     /*isVarArg=*/false);
}

/// Appends an empty dictionary for the trailing index to argument
/// attributes, when there are any.
ArrayAttr appendArgumentAttributes(ArrayAttr attributes, Builder &builder) {
  if (!attributes)
    return attributes;
  SmallVector<Attribute> values(attributes.getValue());
  values.push_back(builder.getDictionaryAttr({}));
  return builder.getArrayAttr(values);
}

Value i32Constant(OpBuilder &builder, Location loc, int64_t value) {
  return LLVM::ConstantOp::create(builder, loc, builder.getI32Type(),
                                  builder.getI32IntegerAttr(value));
}

struct LowerHostVariadicsPass
    : impl::LowerHostVariadicsPassBase<LowerHostVariadicsPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<LLVM::LLVMFuncOp> functions;
    SmallVector<LLVM::CallOp> calls;
    SmallVector<Operation *> listOperations;
    module.walk([&](Operation *op) {
      if (auto function = dyn_cast<LLVM::LLVMFuncOp>(op)) {
        if (function.isVarArg())
          functions.push_back(function);
      } else if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        if (call.getVarCalleeType())
          calls.push_back(call);
      } else if (isa<LLVM::VaStartOp, LLVM::VaArgOp, LLVM::VaCopyOp,
                     LLVM::VaEndOp>(op)) {
        listOperations.push_back(op);
      }
    });
    if (functions.empty() && calls.empty() && listOperations.empty())
      return;
    DataLayout layout(module);
    if (layout.getTypeSizeInBits(LLVM::LLVMPointerType::get(&getContext())) !=
        32) {
      module.emitError("Host variadics require 32-bit pointers");
      return signalPassFailure();
    }

    // Calls first: they read the variadic signatures. Each caller owns the
    // region of the va stack after the regions of the callers before it.
    llvm::MapVector<LLVM::LLVMFuncOp, unsigned> regionWords;
    llvm::MapVector<LLVM::LLVMFuncOp, SmallVector<LLVM::CallOp>> callers;
    for (LLVM::CallOp call : calls) {
      auto caller = call->getParentOfType<LLVM::LLVMFuncOp>();
      LLVM::LLVMFunctionType type = *call.getVarCalleeType();
      unsigned fixed = type.getNumParams();
      unsigned words = 0;
      for (auto [index, argument] :
           llvm::enumerate(call.getArgOperands().drop_front(fixed))) {
        std::optional<unsigned> slot = slotWords(argument.getType());
        if (!slot) {
          call.emitError() << "cannot pass variadic argument " << fixed + index
                           << " of type " << argument.getType() << ": "
                           << slotTypes;
          return signalPassFailure();
        }
        words += *slot;
      }
      unsigned &largest = regionWords[caller];
      largest = std::max(largest, words);
      callers[caller].push_back(call);
    }
    OpBuilder builder(&getContext());
    Type i32 = builder.getI32Type();
    // va_arg before the calls: a double read from a va_list and passed on
    // is then the bits it was read as.
    bool readsStack = false;
    for (Operation *op : listOperations) {
      auto argument = dyn_cast<LLVM::VaArgOp>(op);
      if (!argument)
        continue;
      builder.setInsertionPoint(op);
      Location loc = op->getLoc();
      Type type = argument.getType();
      std::optional<unsigned> words = slotWords(type);
      if (!words) {
        op->emitError() << "cannot lower llvm.va_arg of " << type << ": "
                        << slotTypes;
        return signalPassFailure();
      }
      Value list = argument.getArg();
      Value index =
          LLVM::LoadOp::create(builder, loc, i32, list, /*alignment=*/4);
      Value value = readSlot(builder, loc, type, index);
      Value next = LLVM::AddOp::create(builder, loc, index,
                                       i32Constant(builder, loc, *words));
      LLVM::StoreOp::create(builder, loc, next, list, /*alignment=*/4);
      argument.getResult().replaceAllUsesWith(value);
      if (type.isF64() && failed(useDoubleBits(argument, value, builder)))
        return signalPassFailure();
      readsStack = true;
    }
    llvm::erase_if(listOperations, [](Operation *op) {
      if (!isa<LLVM::VaArgOp>(op))
        return false;
      op->erase();
      return true;
    });

    uint64_t stackWords = 0;
    for (auto &[caller, callerCalls] : callers) {
      uint64_t base = stackWords;
      stackWords += regionWords[caller];
      if (stackWords > INT32_MAX) {
        caller.emitError("the Host va stack exceeds signed i32 indexing");
        return signalPassFailure();
      }
      for (LLVM::CallOp call : callerCalls)
        if (failed(lowerCall(call, base, layout, builder)))
          return signalPassFailure();
    }
    // The doubles that only reached slots, and the bitcasts of va_arg
    // doubles that only passed them on.
    for (Operation *op : deadDoubles.takeVector())
      if (op->use_empty())
        op->erase();

    for (LLVM::LLVMFuncOp function : functions) {
      function.setFunctionTypeAttr(
          TypeAttr::get(lowerFunctionType(function.getFunctionType())));
      if (ArrayAttr attributes = function.getArgAttrsAttr())
        function.setArgAttrsAttr(appendArgumentAttributes(attributes, builder));
      // The callee reads the va stack.
      function.removeMemoryEffectsAttr();
      if (!function.isExternal())
        function.getBody().front().addArgument(i32, function.getLoc());
    }

    for (Operation *op : listOperations) {
      builder.setInsertionPoint(op);
      Location loc = op->getLoc();
      if (auto start = dyn_cast<LLVM::VaStartOp>(op)) {
        auto function = op->getParentOfType<LLVM::LLVMFuncOp>();
        if (!function || !llvm::is_contained(functions, function)) {
          op->emitError("va_start outside a variadic function");
          return signalPassFailure();
        }
        LLVM::StoreOp::create(builder, loc,
                              function.getBody().front().getArguments().back(),
                              start.getArgList(), /*alignment=*/4);
      } else if (auto copy = dyn_cast<LLVM::VaCopyOp>(op)) {
        Value index = LLVM::LoadOp::create(builder, loc, i32, copy.getSrcList(),
                                           /*alignment=*/4);
        LLVM::StoreOp::create(builder, loc, index, copy.getDestList(),
                              /*alignment=*/4);
      }
      op->erase();
    }
    if (stackWords || readsStack)
      module->setAttr("vrc.va_stack_words",
                      builder.getI32IntegerAttr(static_cast<int32_t>(
                          std::max<uint64_t>(stackWords, 1))));
  }

  /// The value of type `type` in the slot at the va stack index `index`.
  Value readSlot(OpBuilder &builder, Location loc, Type type, Value index) {
    Type i32 = builder.getI32Type();
    Type i64 = builder.getI64Type();
    Value low = host::VaStackGetOp::create(builder, loc, i32, index);
    if (isa<LLVM::LLVMPointerType>(type))
      return LLVM::IntToPtrOp::create(builder, loc, type, low);
    if (type.isF32())
      return LLVM::BitcastOp::create(builder, loc, type, low);
    if (type.isInteger(32))
      return low;
    if (type.getIntOrFloatBitWidth() < 32)
      return LLVM::TruncOp::create(builder, loc, type, low);
    // Two words, low first. Sign-extending the low word flips every high
    // bit when the low word is negative; complementing the high word by the
    // low word's sign first makes the exclusive OR restore it.
    Value highIndex =
        LLVM::AddOp::create(builder, loc, index, i32Constant(builder, loc, 1));
    Value high = host::VaStackGetOp::create(builder, loc, i32, highIndex);
    Value lowSign =
        LLVM::AShrOp::create(builder, loc, low, i32Constant(builder, loc, 31));
    Value adjusted = LLVM::XOrOp::create(builder, loc, high, lowSign);
    Value wideAdjusted = LLVM::SExtOp::create(builder, loc, i64, adjusted);
    Value shift = LLVM::ConstantOp::create(builder, loc, i64,
                                           builder.getI64IntegerAttr(32));
    Value shifted = LLVM::ShlOp::create(builder, loc, wideAdjusted, shift);
    Value wideLow = LLVM::SExtOp::create(builder, loc, i64, low);
    Value bits = LLVM::XOrOp::create(builder, loc, shifted, wideLow);
    // A double slot holds the i64 bits of the double.
    if (type.isF64())
      return LLVM::BitcastOp::create(builder, loc, type, bits);
    return bits;
  }

  /// Replaces the uses of the va_arg double `value`, a bitcast of the bits
  /// read from its slot, that need no double: a truncation to float is one
  /// conversion of the bits and a bitcast to i64 is the bits. A variadic
  /// argument of another call keeps `value`, which the call lowering
  /// resolves to the bits; any other use needs a double value.
  LogicalResult useDoubleBits(LLVM::VaArgOp argument, Value value,
                              OpBuilder &builder) {
    auto cast = value.getDefiningOp<LLVM::BitcastOp>();
    Value bits = cast.getArg();
    for (OpOperand &use : llvm::make_early_inc_range(value.getUses())) {
      Operation *user = use.getOwner();
      if (auto truncation = dyn_cast<LLVM::FPTruncOp>(user);
          truncation && truncation.getType().isF32()) {
        builder.setInsertionPoint(truncation);
        truncation.replaceAllUsesWith(
            host::DoubleBitsToFloatOp::create(builder, truncation.getLoc(),
                                              truncation.getType(), bits)
                .getResult());
        truncation.erase();
        continue;
      }
      if (auto reinterpretation = dyn_cast<LLVM::BitcastOp>(user);
          reinterpretation && reinterpretation.getType().isInteger(64)) {
        reinterpretation.replaceAllUsesWith(bits);
        reinterpretation.erase();
        continue;
      }
      if (auto call = dyn_cast<LLVM::CallOp>(user);
          call && call.getVarCalleeType() &&
          use.getOperandNumber() >= (call.getCallee() ? 0 : 1) +
                                        call.getVarCalleeType()->getNumParams())
        continue;
      return argument.emitError(
          "va_arg of a double is used as a double value, which the Host does "
          "not have: it can only be truncated to float, bitcast to i64 or "
          "passed on as a variadic argument");
    }
    deadDoubles.insert(cast);
    return success();
  }

  /// The i64 bits of the double variadic argument `value`, which must not
  /// need a double value: a float promoted to double (converted once, with
  /// the SystemDouble only a transient of the Udon lowering), a double
  /// constant, or a va_arg double passed on (the bits it was read as).
  FailureOr<Value> doubleBits(OpBuilder &builder, Location loc, Value value) {
    Operation *definition = value.getDefiningOp();
    Value bits;
    if (auto extension = dyn_cast_or_null<LLVM::FPExtOp>(definition);
        extension && extension.getArg().getType().isF32())
      bits = host::FloatToDoubleBitsOp::create(
          builder, loc, builder.getI64Type(), extension.getArg());
    else if (auto constant = dyn_cast_or_null<LLVM::ConstantOp>(definition);
             constant && isa<FloatAttr>(constant.getValue()))
      bits = LLVM::ConstantOp::create(
          builder, loc, builder.getI64Type(),
          builder.getIntegerAttr(builder.getI64Type(),
                                 cast<FloatAttr>(constant.getValue())
                                     .getValue()
                                     .bitcastToAPInt()));
    else if (auto reinterpretation =
                 dyn_cast_or_null<LLVM::BitcastOp>(definition);
             reinterpretation &&
             reinterpretation.getArg().getType().isInteger(64))
      bits = reinterpretation.getArg();
    else
      return failure();
    deadDoubles.insert(definition);
    return bits;
  }

  /// The i32 words of the slot of the variadic argument `value`.
  FailureOr<SmallVector<Value, 2>> slotValues(OpBuilder &builder, Location loc,
                                              Value value,
                                              DictionaryAttr attributes) {
    Type i32 = builder.getI32Type();
    Type i64 = builder.getI64Type();
    Type type = value.getType();
    if (isa<LLVM::LLVMPointerType>(type))
      return SmallVector<Value, 2>{
          LLVM::PtrToIntOp::create(builder, loc, i32, value)};
    if (type.isF32())
      return SmallVector<Value, 2>{
          LLVM::BitcastOp::create(builder, loc, i32, value)};
    if (type.isInteger(32))
      return SmallVector<Value, 2>{value};
    if (type.getIntOrFloatBitWidth() < 32) {
      bool isSigned =
          attributes && attributes.get(LLVM::LLVMDialect::getSExtAttrName());
      return SmallVector<Value, 2>{
          isSigned ? Value(LLVM::SExtOp::create(builder, loc, i32, value))
                   : Value(LLVM::ZExtOp::create(builder, loc, i32, value))};
    }
    // A double slot holds the i64 bits of the double.
    if (type.isF64()) {
      FailureOr<Value> bits = doubleBits(builder, loc, value);
      if (failed(bits))
        return failure();
      value = *bits;
    }
    Value high = LLVM::LShrOp::create(
        builder, loc, value,
        LLVM::ConstantOp::create(builder, loc, i64,
                                 builder.getI64IntegerAttr(32)));
    return SmallVector<Value, 2>{
        LLVM::TruncOp::create(builder, loc, i32, value),
        LLVM::TruncOp::create(builder, loc, i32, high)};
  }

  /// Stores the variadic arguments of `call` into the va stack at
  /// consecutive words from `base` and passes `base` (0 without variadic
  /// arguments) in their place.
  LogicalResult lowerCall(LLVM::CallOp call, uint64_t base,
                          const DataLayout &layout, OpBuilder &builder) {
    Location loc = call.getLoc();
    auto pointer = LLVM::LLVMPointerType::get(&getContext());
    LLVM::LLVMFunctionType type = *call.getVarCalleeType();
    unsigned fixed = type.getNumParams();
    // An indirect call has the callee pointer in front of its arguments.
    unsigned calleeOperands = call.getCallee() ? 0 : 1;
    SmallVector<Value> operands(
        call.getCalleeOperands().take_front(calleeOperands + fixed));
    ArrayAttr argumentAttributes = call.getArgAttrsAttr();
    builder.setInsertionPoint(call);
    uint64_t word = base;
    for (auto [index, argument] :
         llvm::enumerate(call.getArgOperands().drop_front(fixed))) {
      unsigned position = fixed + index;
      DictionaryAttr attributes =
          argumentAttributes
              ? cast<DictionaryAttr>(argumentAttributes[position])
              : DictionaryAttr();
      Value value = argument;
      if (auto byval = attributes ? attributes.getAs<TypeAttr>(
                                        LLVM::LLVMDialect::getByValAttrName())
                                  : TypeAttr()) {
        // The callee owns a copy of a byval structure, in the raw heap.
        auto alignment = attributes.getAs<IntegerAttr>(
            LLVM::LLVMDialect::getAlignAttrName());
        auto caller = call->getParentOfType<LLVM::LLVMFuncOp>();
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(&caller.getBody().front());
        Value copy = LLVM::AllocaOp::create(
            builder, loc, pointer, byval.getValue(),
            i32Constant(builder, loc, 1),
            std::max<unsigned>(4, alignment ? alignment.getInt() : 4));
        builder.setInsertionPoint(call);
        Value size = i32Constant(
            builder, loc, layout.getTypeSize(byval.getValue()).getFixedValue());
        LLVM::MemcpyOp::create(builder, loc, copy, argument, size,
                               /*isVolatile=*/false);
        value = copy;
      }
      FailureOr<SmallVector<Value, 2>> slots =
          slotValues(builder, loc, value, attributes);
      if (failed(slots))
        return call.emitError()
               << "cannot pass variadic argument " << position << " of type "
               << value.getType()
               << ": the Host has no double values, so a double variadic "
                  "argument must be a float promoted to double, a double "
                  "constant or a double variadic argument";
      for (Value slot : *slots)
        host::VaStackSetOp::create(builder, loc, slot,
                                   i32Constant(builder, loc, word++));
    }
    operands.push_back(i32Constant(builder, loc, word == base ? 0 : base));
    call.getCalleeOperandsMutable().assign(operands);
    call.removeVarCalleeTypeAttr();
    if (argumentAttributes) {
      SmallVector<Attribute> attributes(
          argumentAttributes.getValue().take_front(fixed));
      attributes.push_back(builder.getDictionaryAttr({}));
      call.setArgAttrsAttr(builder.getArrayAttr(attributes));
    }
    // The callee reads the va stack and the caller's byval copies.
    call.setTailCallKind(LLVM::TailCallKind::None);
    call.removeMemoryEffectsAttr();
    return success();
  }

  /// The double operations whose bits replaced them, erased once unused.
  llvm::SetVector<Operation *> deadDoubles;
};

} // namespace
} // namespace vrc
