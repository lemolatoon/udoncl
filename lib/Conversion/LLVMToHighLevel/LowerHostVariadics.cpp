// Clang -target spir keeps the va_arg instruction: no backend fixes a
// variadic calling convention for SPIR, so UdonCL defines one. This pass
// lowers it on the LLVM dialect of the whole linked Host program: each
// variadic function takes a pointer to its caller's argument buffer in place
// of `...`, each variadic call stores its (already promoted) variadic
// arguments into that buffer, and va_start, va_arg, va_copy and va_end become
// loads and stores of the pointer held by the va_list. The result is ordinary
// raw memory that the Host recovery raises.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_LOWERHOSTVARIADICSPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

constexpr StringLiteral slotTypes =
    "a Host variadic slot holds an integer of at most 64 bits, a float, a "
    "double or a pointer";

/// The bytes of the slot of a variadic value: 4 for an integer of at most 32
/// bits, a float or a raw pointer, 8 for an i64 or a double. Every slot is
/// 4-byte aligned. A Udon object pointer (another address space) is not raw
/// memory and has no slot.
std::optional<unsigned> slotBytes(Type type) {
  if (auto pointer = dyn_cast<LLVM::LLVMPointerType>(type))
    return pointer.getAddressSpace() == 0 ? std::optional<unsigned>(4)
                                          : std::nullopt;
  if (auto integer = dyn_cast<IntegerType>(type)) {
    if (integer.getWidth() <= 32)
      return 4;
    if (integer.getWidth() == 64)
      return 8;
    return std::nullopt;
  }
  if (type.isF32())
    return 4;
  if (type.isF64())
    return 8;
  return std::nullopt;
}

/// The function type with a trailing pointer in place of `...`.
LLVM::LLVMFunctionType lowerFunctionType(LLVM::LLVMFunctionType type) {
  SmallVector<Type> parameters(type.getParams());
  parameters.push_back(LLVM::LLVMPointerType::get(type.getContext()));
  return LLVM::LLVMFunctionType::get(type.getReturnType(), parameters,
                                     /*isVarArg=*/false);
}

/// Appends an empty dictionary for the trailing pointer to argument
/// attributes, when there are any.
ArrayAttr appendArgumentAttributes(ArrayAttr attributes, Builder &builder) {
  if (!attributes)
    return attributes;
  SmallVector<Attribute> values(attributes.getValue());
  values.push_back(builder.getDictionaryAttr({}));
  return builder.getArrayAttr(values);
}

Value byteOffset(OpBuilder &builder, Location loc, Value base, int64_t offset) {
  if (!offset)
    return base;
  return LLVM::GEPOp::create(
      builder, loc, LLVM::LLVMPointerType::get(builder.getContext()),
      builder.getI8Type(), base, ArrayRef<LLVM::GEPArg>{offset});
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

    // Calls first: they read the variadic signatures.
    llvm::MapVector<LLVM::LLVMFuncOp, unsigned> bufferWords;
    llvm::MapVector<LLVM::LLVMFuncOp, SmallVector<LLVM::CallOp>> callers;
    for (LLVM::CallOp call : calls) {
      auto caller = call->getParentOfType<LLVM::LLVMFuncOp>();
      LLVM::LLVMFunctionType type = *call.getVarCalleeType();
      unsigned fixed = type.getNumParams();
      unsigned words = 0;
      for (auto [index, argument] :
           llvm::enumerate(call.getArgOperands().drop_front(fixed))) {
        std::optional<unsigned> bytes = slotBytes(argument.getType());
        if (!bytes) {
          call.emitError() << "cannot pass variadic argument " << fixed + index
                           << " of type " << argument.getType() << ": "
                           << slotTypes;
          return signalPassFailure();
        }
        words += *bytes / 4;
      }
      unsigned &largest = bufferWords[caller];
      largest = std::max(largest, words);
      callers[caller].push_back(call);
    }
    OpBuilder builder(&getContext());
    auto pointer = LLVM::LLVMPointerType::get(&getContext());
    Type i32 = builder.getI32Type();
    for (auto &[caller, callerCalls] : callers) {
      Location loc = caller.getLoc();
      builder.setInsertionPointToStart(&caller.getBody().front());
      Value one = LLVM::ConstantOp::create(builder, loc, i32,
                                           builder.getI32IntegerAttr(1));
      Value buffer;
      if (unsigned words = bufferWords[caller])
        buffer = LLVM::AllocaOp::create(
            builder, loc, pointer, LLVM::LLVMArrayType::get(i32, words), one,
            /*alignment=*/4);
      for (LLVM::CallOp call : callerCalls)
        if (failed(lowerCall(call, buffer, one, layout, builder)))
          return signalPassFailure();
    }

    for (LLVM::LLVMFuncOp function : functions) {
      function.setFunctionTypeAttr(
          TypeAttr::get(lowerFunctionType(function.getFunctionType())));
      if (ArrayAttr attributes = function.getArgAttrsAttr())
        function.setArgAttrsAttr(appendArgumentAttributes(attributes, builder));
      // The callee reads its caller's buffer.
      function.removeMemoryEffectsAttr();
      if (!function.isExternal())
        function.getBody().front().addArgument(pointer, function.getLoc());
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
        Value current = LLVM::LoadOp::create(
            builder, loc, pointer, copy.getSrcList(), /*alignment=*/4);
        LLVM::StoreOp::create(builder, loc, current, copy.getDestList(),
                              /*alignment=*/4);
      } else if (auto argument = dyn_cast<LLVM::VaArgOp>(op)) {
        Type type = argument.getType();
        std::optional<unsigned> bytes = slotBytes(type);
        if (!bytes) {
          op->emitError() << "cannot lower llvm.va_arg of " << type << ": "
                          << slotTypes;
          return signalPassFailure();
        }
        Value list = argument.getArg();
        Value current =
            LLVM::LoadOp::create(builder, loc, pointer, list, /*alignment=*/4);
        // A double slot holds the i64 bits of the double.
        Value value;
        if (type.isF64())
          value = LLVM::BitcastOp::create(
              builder, loc, type,
              LLVM::LoadOp::create(builder, loc, builder.getI64Type(), current,
                                   /*alignment=*/4));
        else
          value = LLVM::LoadOp::create(builder, loc, type, current,
                                       /*alignment=*/4);
        Value next = byteOffset(builder, loc, current, *bytes);
        LLVM::StoreOp::create(builder, loc, next, list, /*alignment=*/4);
        argument.getResult().replaceAllUsesWith(value);
      }
      op->erase();
    }
  }

  /// Stores the variadic arguments of `call` into `buffer` at consecutive
  /// slots and passes the buffer (or a null pointer without variadic
  /// arguments) in their place.
  LogicalResult lowerCall(LLVM::CallOp call, Value buffer, Value one,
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
    int64_t offset = 0;
    for (auto [index, argument] :
         llvm::enumerate(call.getArgOperands().drop_front(fixed))) {
      unsigned position = fixed + index;
      DictionaryAttr attributes =
          argumentAttributes
              ? cast<DictionaryAttr>(argumentAttributes[position])
              : DictionaryAttr();
      Type type = argument.getType();
      Value value = argument;
      if (auto byval = attributes ? attributes.getAs<TypeAttr>(
                                        LLVM::LLVMDialect::getByValAttrName())
                                  : TypeAttr()) {
        // The callee owns a copy of a byval structure.
        auto alignment = attributes.getAs<IntegerAttr>(
            LLVM::LLVMDialect::getAlignAttrName());
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointAfter(one.getDefiningOp());
        Value copy = LLVM::AllocaOp::create(
            builder, loc, pointer, byval.getValue(), one,
            std::max<unsigned>(4, alignment ? alignment.getInt() : 4));
        builder.setInsertionPoint(call);
        Value size = LLVM::ConstantOp::create(
            builder, loc, builder.getI32Type(),
            builder.getI32IntegerAttr(
                layout.getTypeSize(byval.getValue()).getFixedValue()));
        LLVM::MemcpyOp::create(builder, loc, copy, argument, size,
                               /*isVolatile=*/false);
        value = copy;
      } else if (auto integer = dyn_cast<IntegerType>(type);
                 integer && integer.getWidth() < 32) {
        bool isSigned =
            attributes && attributes.get(LLVM::LLVMDialect::getSExtAttrName());
        value = isSigned ? Value(LLVM::SExtOp::create(
                               builder, loc, builder.getI32Type(), argument))
                         : Value(LLVM::ZExtOp::create(
                               builder, loc, builder.getI32Type(), argument));
      }
      Value slot = byteOffset(builder, loc, buffer, offset);
      if (type.isF64())
        // A double slot holds the i64 bits of the double.
        value =
            LLVM::BitcastOp::create(builder, loc, builder.getI64Type(), value);
      LLVM::StoreOp::create(builder, loc, value, slot, /*alignment=*/4);
      offset += *slotBytes(type);
    }
    operands.push_back(
        offset ? buffer : Value(LLVM::ZeroOp::create(builder, loc, pointer)));
    call.getCalleeOperandsMutable().assign(operands);
    call.removeVarCalleeTypeAttr();
    if (argumentAttributes) {
      SmallVector<Attribute> attributes(
          argumentAttributes.getValue().take_front(fixed));
      attributes.push_back(builder.getDictionaryAttr({}));
      call.setArgAttrsAttr(builder.getArrayAttr(attributes));
    }
    // The callee reads the caller's buffer.
    call.setTailCallKind(LLVM::TailCallKind::None);
    call.removeMemoryEffectsAttr();
    return success();
  }
};

} // namespace
} // namespace vrc
