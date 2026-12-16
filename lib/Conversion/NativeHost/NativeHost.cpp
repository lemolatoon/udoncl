#include "VRC/Conversion/NativeHost.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace vrc {
namespace {
namespace host = ::vrc::udonhl;

constexpr StringLiteral imageName = "__vrc_native_host_image";
constexpr StringLiteral initializeName = "__vrc_native_host_initialize";
constexpr StringLiteral resetName = "__vrc_native_host_reset";
constexpr StringLiteral enterName = "__vrc_native_host_enter";
constexpr StringLiteral allocaName = "__vrc_native_host_alloca";
constexpr StringLiteral releaseName = "__vrc_native_host_release";
constexpr StringLiteral loadName = "__vrc_native_host_load";
constexpr StringLiteral storeName = "__vrc_native_host_store";
constexpr StringLiteral copyName = "__vrc_native_host_copy";
constexpr StringLiteral moveName = "__vrc_native_host_move";
constexpr StringLiteral fillName = "__vrc_native_host_fill";

struct GlobalImage {
  // Reserve the first word so that null never denotes arena storage.
  SmallVector<char> bytes{0, 0, 0, 0};
  llvm::StringMap<uint32_t> offsets;

  LogicalResult add(host::GlobalOp global) {
    std::optional<uint64_t> size = global.getObjectByteSize();
    if (!size || global.getAddressSpace() != 0 ||
        global.getLinkage() != "internal")
      return global.emitError("expected an internal native Host byte object");
    uint64_t offset = llvm::alignTo(bytes.size(), global.getAlignment());
    if (offset > UINT32_MAX || *size > UINT32_MAX - offset)
      return global.emitError(
          "native Host global image exceeds 32-bit offsets");
    offsets.try_emplace(global.getSymName(), offset);
    bytes.resize(offset + *size, 0);
    Attribute initial = global.getInitialValueAttr();
    if (!initial || isa<UnitAttr>(initial))
      return success();
    if (auto data = dyn_cast<DenseI8ArrayAttr>(initial)) {
      if (data.size() != *size)
        return global.emitError("native Host byte initializer has wrong size");
      llvm::copy(data.asArrayRef(), bytes.begin() + offset);
      return success();
    }
    APInt bits;
    if (auto integer = dyn_cast<IntegerAttr>(initial))
      bits = integer.getValue();
    else if (auto real = dyn_cast<FloatAttr>(initial))
      bits = real.getValue().bitcastToAPInt();
    else
      return global.emitError("unsupported native Host global initializer");
    if (llvm::divideCeil(bits.getBitWidth(), 8u) != *size)
      return global.emitError("native Host scalar initializer has wrong size");
    bits = bits.zextOrTrunc(*size * 8);
    for (uint64_t byte = 0; byte < *size; ++byte)
      bytes[offset + byte] =
          static_cast<char>(bits.extractBitsAsZExtValue(8, byte * 8));
    return success();
  }

  LogicalResult relocate(host::GlobalOp global) {
    if (!global.getRelocations())
      return success();
    for (Attribute attr : *global.getRelocations()) {
      auto relocation = host::GlobalRelocation::parse(attr);
      if (!relocation || !relocation->symbol)
        return global.emitError("expected a native Host symbol relocation");
      auto target = offsets.find(relocation->symbol.getValue());
      if (target == offsets.end())
        return global.emitError("native Host relocation target is absent");
      int64_t address = int64_t(target->second) + relocation->addend;
      if (address <= 0 || address > UINT32_MAX)
        return global.emitError(
            "native Host relocation exceeds 32-bit offsets");
      uint32_t slot = offsets.lookup(global.getSymName()) + relocation->offset;
      for (unsigned byte = 0; byte < 4; ++byte)
        bytes[slot + byte] =
            static_cast<char>((uint32_t(address) >> (byte * 8)) & 0xff);
    }
    return success();
  }
};

Type lowerType(Type type, Builder &builder) {
  if (auto ptr = dyn_cast<host::PtrType>(type);
      ptr && ptr.getAddressSpace() == 0)
    return builder.getI32Type();
  if (auto value = dyn_cast<async::ValueType>(type))
    return async::ValueType::get(lowerType(value.getValueType(), builder));
  return type;
}

Value constant(OpBuilder &builder, Location loc, uint32_t value) {
  return arith::ConstantIntOp::create(builder, loc, int32_t(value), 32);
}

func::CallOp call(OpBuilder &builder, Location loc, StringRef name,
                  TypeRange results, ValueRange args) {
  return func::CallOp::create(builder, loc, name, results, args);
}

LogicalResult declareRuntime(OpBuilder &builder, ModuleOp module,
                             StringRef name, TypeRange args,
                             TypeRange results) {
  if (module.lookupSymbol(name))
    return module.emitError()
           << "native Host runtime symbol collision: " << name;
  auto function = func::FuncOp::create(builder, module.getLoc(), name,
                                       builder.getFunctionType(args, results));
  function.setPrivate();
  return success();
}

Type bitType(Type type, Builder &builder) {
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth() <= 64 ? type : Type();
  if (auto real = dyn_cast<FloatType>(type))
    if (real.getWidth() <= 64)
      return builder.getIntegerType(real.getWidth());
  return {};
}

LogicalResult lowerLoadStore(IRRewriter &rewriter, Operation *op, bool load) {
  Location loc = op->getLoc();
  Type valueType =
      load ? op->getResult(0).getType() : op->getOperand(0).getType();
  Type bits = bitType(valueType, rewriter);
  auto alignment = op->getAttrOfType<IntegerAttr>("alignment");
  if (!bits || !alignment || alignment.getInt() > UINT32_MAX)
    return op->emitError("unsupported native Host memory access");
  unsigned width = cast<IntegerType>(bits).getWidth();
  Value pointer = op->getOperand(load ? 0 : 1);
  Value size = constant(rewriter, loc, llvm::divideCeil(width, 8u));
  Value align = constant(rewriter, loc, alignment.getInt());
  if (load) {
    Value value = call(rewriter, loc, loadName, rewriter.getI64Type(),
                       {pointer, size, align})
                      .getResult(0);
    if (width < 64)
      value = arith::TruncIOp::create(rewriter, loc, bits, value);
    if (bits != valueType)
      value = arith::BitcastOp::create(rewriter, loc, valueType, value);
    rewriter.replaceOp(op, value);
    return success();
  }
  Value value = op->getOperand(0);
  if (bits != valueType)
    value = arith::BitcastOp::create(rewriter, loc, bits, value);
  if (width < 64)
    value = arith::ExtUIOp::create(rewriter, loc, rewriter.getI64Type(), value);
  call(rewriter, loc, storeName, {}, {pointer, value, size, align});
  rewriter.eraseOp(op);
  return success();
}

LogicalResult lowerMemory(ModuleOp module, const GlobalImage &image) {
  IRRewriter rewriter(module.getContext());
  module->walk([&](Block *block) {
    for (BlockArgument argument : block->getArguments())
      argument.setType(lowerType(argument.getType(), rewriter));
  });
  module->walk([&](Operation *op) {
    if (auto function = op->getAttrOfType<TypeAttr>("function_type")) {
      if (auto type = dyn_cast<FunctionType>(function.getValue())) {
        SmallVector<Type> inputs, results;
        for (Type input : type.getInputs())
          inputs.push_back(lowerType(input, rewriter));
        for (Type result : type.getResults())
          results.push_back(lowerType(result, rewriter));
        op->setAttr("function_type",
                    TypeAttr::get(rewriter.getFunctionType(inputs, results)));
      }
    }
    for (Value result : op->getResults())
      result.setType(lowerType(result.getType(), rewriter));
  });

  SmallVector<Operation *> operations;
  module.walk([&](Operation *op) {
    if (isa<host::UdonHLDialect>(op->getDialect()))
      operations.push_back(op);
  });
  llvm::DenseMap<Operation *, Value> frames;
  for (Operation *op : operations) {
    rewriter.setInsertionPoint(op);
    Location loc = op->getLoc();
    if (isa<host::GlobalOp>(op)) {
      rewriter.eraseOp(op);
    } else if (auto address = dyn_cast<host::AddressOfOp>(op)) {
      auto offset = image.offsets.find(address.getGlobal());
      if (offset == image.offsets.end())
        return op->emitError("native Host address has no global byte object");
      rewriter.replaceOp(op, constant(rewriter, loc, offset->second));
    } else if (isa<host::PtrAddOp>(op)) {
      rewriter.replaceOpWithNewOp<arith::AddIOp>(op, op->getOperands()[0],
                                                 op->getOperands()[1]);
    } else if (isa<host::PtrToIntOp, host::IntToPtrOp>(op)) {
      if (op->getOperand(0).getType() != rewriter.getI32Type() ||
          op->getResult(0).getType() != rewriter.getI32Type())
        return op->emitError("native Host pointer conversion requires logical "
                             "address space zero");
      rewriter.replaceOp(op, op->getOperand(0));
    } else if (isa<host::LoadOp, host::StoreOp>(op)) {
      if (failed(lowerLoadStore(rewriter, op, isa<host::LoadOp>(op))))
        return failure();
    } else if (auto allocation = dyn_cast<host::AllocaOp>(op)) {
      auto function = op->getParentOfType<FunctionOpInterface>();
      if (!function || allocation.getAlignment() > UINT32_MAX)
        return op->emitError("invalid native Host automatic allocation");
      auto [entry, inserted] = frames.try_emplace(function, Value{});
      if (inserted) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&function.getFunctionBody().front());
        entry->second =
            call(rewriter, loc, enterName, rewriter.getI32Type(), {})
                .getResult(0);
        function->walk([&](Operation *ret) {
          if (isa<func::ReturnOp, async::ReturnOp>(ret)) {
            rewriter.setInsertionPoint(ret);
            call(rewriter, ret->getLoc(), releaseName, {}, entry->second);
          }
        });
      }
      Value alignment = constant(rewriter, loc, allocation.getAlignment());
      Value pointer = call(rewriter, loc, allocaName, rewriter.getI32Type(),
                           {entry->second, op->getOperand(0), alignment})
                          .getResult(0);
      rewriter.replaceOp(op, pointer);
    } else if (isa<host::MemcpyOp, host::MemmoveOp, host::MemsetOp>(op)) {
      StringRef callee = copyName;
      if (isa<host::MemmoveOp>(op))
        callee = moveName;
      else if (isa<host::MemsetOp>(op))
        callee = fillName;
      SmallVector<Value> args(op->getOperands());
      if (isa<host::MemsetOp>(op) && !args[1].getType().isInteger(32))
        args[1] = arith::ExtUIOp::create(rewriter, loc, rewriter.getI32Type(),
                                         args[1]);
      call(rewriter, loc, callee, {}, args);
      rewriter.eraseOp(op);
    } else if (auto dispatch = dyn_cast<host::CallOp>(op)) {
      if (dispatch.getCallPolicy() != host::CallPolicy::Normal)
        return op->emitError("unsupported native Host call policy");
      rewriter.replaceOpWithNewOp<func::CallOp>(
          op, dispatch.getCallee(), op->getResultTypes(), op->getOperands());
    } else {
      return op->emitError("unsupported operation in native Host lowering");
    }
  }
  return success();
}

LogicalResult lower(ModuleOp module) {
  GlobalImage image;
  for (host::GlobalOp global : module.getOps<host::GlobalOp>())
    if (failed(image.add(global)))
      return failure();
  for (host::GlobalOp global : module.getOps<host::GlobalOp>())
    if (failed(image.relocate(global)))
      return failure();

  OpBuilder builder = OpBuilder::atBlockEnd(module.getBody());
  Location loc = module.getLoc();
  Type i32 = builder.getI32Type();
  Type i64 = builder.getI64Type();
  Type ptr = LLVM::LLVMPointerType::get(module.getContext());
  if (module.lookupSymbol(imageName) || module.lookupSymbol(initializeName))
    return module.emitError("native Host image symbol already exists");
  if (failed(declareRuntime(builder, module, resetName, {ptr, i32}, {i32})) ||
      failed(declareRuntime(builder, module, enterName, {}, {i32})) ||
      failed(declareRuntime(builder, module, allocaName, {i32, i32, i32},
                            {i32})) ||
      failed(declareRuntime(builder, module, releaseName, {i32}, {})) ||
      failed(
          declareRuntime(builder, module, loadName, {i32, i32, i32}, {i64})) ||
      failed(declareRuntime(builder, module, storeName, {i32, i64, i32, i32},
                            {})) ||
      failed(declareRuntime(builder, module, copyName, {i32, i32, i32}, {})) ||
      failed(declareRuntime(builder, module, moveName, {i32, i32, i32}, {})) ||
      failed(declareRuntime(builder, module, fillName, {i32, i32, i32}, {})))
    return failure();
  auto data = LLVM::GlobalOp::create(
      builder, loc,
      LLVM::LLVMArrayType::get(builder.getI8Type(), image.bytes.size()), true,
      LLVM::Linkage::Internal, imageName,
      builder.getStringAttr(StringRef(image.bytes.data(), image.bytes.size())));
  auto initialize = func::FuncOp::create(builder, loc, initializeName,
                                         builder.getFunctionType({}, {i32}));
  builder.setInsertionPointToStart(initialize.addEntryBlock());
  Value address = LLVM::AddressOfOp::create(builder, loc, data);
  Value size = constant(builder, loc, image.bytes.size());
  Value result =
      call(builder, loc, resetName, i32, {address, size}).getResult(0);
  func::ReturnOp::create(builder, loc, result);
  if (failed(lowerMemory(module, image)))
    return failure();
  for (StringRef attr : {"dlti.dl_spec", "llvm.target_triple",
                         "llvm.data_layout", "vrc.llvm_data_layout"})
    module->removeAttr(attr);
  return success();
}

struct LowerHostToNativePass
    : PassWrapper<LowerHostToNativePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerHostToNativePass)

  StringRef getArgument() const override { return "vrc-lower-host-to-native"; }
  StringRef getDescription() const override {
    return "Lower recovered Host memory to an explicit 32-bit native arena";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, async::AsyncDialect, func::FuncDialect,
                    LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    if (failed(lower(getOperation())))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createLowerHostToNativePass() {
  return std::make_unique<LowerHostToNativePass>();
}

void registerNativeHostPasses() {
  PassRegistration<LowerHostToNativePass>();
  registerPass([] { return createLowerHostDeviceToNativePass(); });
}

} // namespace vrc
