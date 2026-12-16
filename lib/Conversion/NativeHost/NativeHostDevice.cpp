#include "VRC/Conversion/NativeHost.h"
#include "VRC/Conversion/OpenCLDispatchSequence.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace vrc {
namespace {
namespace runtime = ::vrc::vrc;

struct NativeDeviceLowering {
  ModuleOp module;
  IRRewriter rewriter;
  Type i32;
  Type pointer;

  explicit NativeDeviceLowering(ModuleOp module)
      : module(module), rewriter(module.getContext()),
        i32(rewriter.getI32Type()),
        pointer(LLVM::LLVMPointerType::get(module.getContext())) {}

  Type convert(Type type) const {
    return isa<runtime::BufferType, runtime::EventType>(type) ? i32 : type;
  }

  FailureOr<Value> call(Location loc, StringRef name, Type result,
                        ValueRange operands) {
    auto signature =
        rewriter.getFunctionType(operands.getTypes(), TypeRange{result});
    auto existing = module.lookupSymbol(name);
    if (existing) {
      auto function = dyn_cast<func::FuncOp>(existing);
      if (!function || !function.isExternal() ||
          function.getFunctionType() != signature)
        return existing->emitError("native Device runtime symbol collision");
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(module.getBody());
      auto decl = func::FuncOp::create(rewriter, loc, name, signature);
      decl.setPrivate();
    }
    return func::CallOp::create(rewriter, loc, name, TypeRange{result},
                                operands)
        .getResult(0);
  }

  Value word(Location loc, int32_t value) {
    return arith::ConstantIntOp::create(rewriter, loc, value, 32);
  }

  LogicalResult replaceWithCall(Operation *op, StringRef name) {
    auto result = call(op->getLoc(), name, i32, op->getOperands());
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

  LogicalResult lowerAwait(Operation *op, bool async) {
    Location loc = op->getLoc();
    Value ticket = op->getOperand(0);
    if (op->hasAttr("vrc.cooperative_checkpoint")) {
      StringRef command = op->hasAttr("vrc.device_work_budget_checkpoint")
                              ? "__vrc_native_device_checkpoint"
                              : "__vrc_native_device_flush";
      auto checkpoint = call(loc, command, i32, {});
      if (failed(checkpoint))
        return failure();
      ticket = *checkpoint;
    }
    if (!async) {
      auto status = call(loc, "__vrc_native_device_wait", i32, ticket);
      if (failed(status))
        return failure();
      rewriter.replaceOp(op, *status);
      return success();
    }
    auto completion = call(loc, "__vrc_native_device_async", pointer, ticket);
    if (failed(completion))
      return failure();
    auto value = UnrealizedConversionCastOp::create(
        rewriter, loc, op->getResultTypes(), *completion);
    rewriter.replaceOp(op, value.getResults());
    return success();
  }

  LogicalResult lowerDispatch(runtime::DispatchOp dispatch, Value packet) {
    auto descriptor =
        dispatch.getDesc().getDefiningOp<runtime::DispatchDescCreateOp>();
    if (!descriptor || !dispatch.getStaticResourceIndices().empty() ||
        dispatch->hasAttr("vrc.opencl_in_place"))
      return dispatch.emitError("native Device dispatch requires a local "
                                "descriptor and staged resource tokens");
    Location loc = dispatch.getLoc();
    unsigned resource = 0;
    unsigned scalar = 0;
    auto resources = dispatch.getResources();
    auto scalars = descriptor.getScalars();
    for (auto [index, kind] : llvm::enumerate(dispatch.getArgumentKinds())) {
      Value argument;
      auto type = cast<StringAttr>(kind).getValue();
      if (type == "buffer" && resource < resources.size())
        argument = resources[resource++];
      else if (type == "i32" && scalar < scalars.size())
        argument = scalars[scalar++];
      else if (type == "f32" && scalar < scalars.size())
        argument =
            arith::BitcastOp::create(rewriter, loc, i32, scalars[scalar++]);
      if (!argument || argument.getType() != i32)
        return dispatch.emitError("invalid native Device dispatch argument");
      auto slot = LLVM::GEPOp::create(rewriter, loc, pointer, i32, packet,
                                      ArrayRef<LLVM::GEPArg>{int32_t(index)});
      LLVM::StoreOp::create(rewriter, loc, argument, slot);
    }
    if (resource != resources.size() || scalar != scalars.size())
      return dispatch.emitError(
          "native Device descriptor arguments do not match");
    Value kernel = word(loc, dispatch.getKernelId());
    Value count = word(loc, dispatch.getArgumentKinds().size());
    auto ticket =
        call(loc, "__vrc_native_device_dispatch", i32, {kernel, packet, count});
    if (failed(ticket))
      return failure();
    rewriter.replaceOp(dispatch, *ticket);
    return success();
  }

  LogicalResult run() {
    SmallVector<Operation *> ops;
    module->walk([&](Block *block) {
      for (BlockArgument argument : block->getArguments())
        argument.setType(convert(argument.getType()));
    });
    module.walk([&](Operation *op) {
      if (auto function = op->getAttrOfType<TypeAttr>("function_type"))
        if (auto type = dyn_cast<FunctionType>(function.getValue())) {
          SmallVector<Type> inputs, results;
          for (Type input : type.getInputs())
            inputs.push_back(convert(input));
          for (Type result : type.getResults())
            results.push_back(convert(result));
          op->setAttr("function_type",
                      TypeAttr::get(rewriter.getFunctionType(inputs, results)));
        }
      for (Value result : op->getResults())
        result.setType(convert(result.getType()));
      if (isa<runtime::VRCDialect>(op->getDialect()) ||
          isa<UnrealizedConversionCastOp>(op))
        ops.push_back(op);
    });

    llvm::DenseMap<Operation *, unsigned> packetSizes;
    for (Operation *op : ops)
      if (auto dispatch = dyn_cast<runtime::DispatchOp>(op)) {
        auto function = op->getParentOfType<FunctionOpInterface>();
        if (!function)
          return dispatch.emitError(
              "native Device packet requires a Host function");
        auto &size = packetSizes[function];
        size = std::max<unsigned>(size, dispatch.getArgumentKinds().size());
      }
    llvm::DenseMap<Operation *, Value> packets;
    for (auto [parent, size] : packetSizes) {
      auto function = cast<FunctionOpInterface>(parent);
      rewriter.setInsertionPointToStart(&function.getFunctionBody().front());
      Location loc = parent->getLoc();
      packets[parent] = LLVM::AllocaOp::create(rewriter, loc, pointer, i32,
                                               word(loc, size), 4);
    }

    SmallVector<runtime::DispatchDescCreateOp> descriptors;
    for (Operation *op : ops) {
      rewriter.setInsertionPoint(op);
      Location loc = op->getLoc();
      if (auto descriptor = dyn_cast<runtime::DispatchDescCreateOp>(op))
        descriptors.push_back(descriptor);
      else if (auto dispatch = dyn_cast<runtime::DispatchOp>(op)) {
        if (failed(lowerDispatch(
                dispatch,
                packets.lookup(op->getParentOfType<FunctionOpInterface>()))))
          return failure();
      } else if (auto buffer = dyn_cast<runtime::StaticBufferOp>(op)) {
        if (buffer.getResourceId() >= INT32_MAX)
          return buffer.emitError(
              "native immutable Device token exceeds 32-bit range");
        rewriter.replaceOp(buffer,
                           word(loc, -1 - int32_t(buffer.getResourceId())));
      } else if (auto scratch = dyn_cast<runtime::AssignedBufferOp>(op);
                 scratch &&
                 scratch->getAttrOfType<UnitAttr>(kOpenCLDispatchScratchAttr)) {
        const int64_t id = scratch.getResourceIdAttr().getInt();
        const int64_t bytes = scratch.getCapacityBytesAttr().getInt();
        if (id < 0 || id >= INT32_MAX || bytes <= 0 || bytes > INT32_MAX)
          return scratch.emitError(
              "invalid Native Device dispatch scratch extent");
        auto token = call(loc, "__vrc_native_device_sequence_scratch", i32,
                          {word(loc, id), word(loc, bytes)});
        if (failed(token))
          return failure();
        rewriter.replaceOp(scratch, *token);
      } else if (isa<runtime::BufferAllocOp>(op)) {
        auto token =
            call(loc, "__vrc_native_device_allocate", i32, op->getOperands());
        if (failed(token))
          return failure();
        Value zero = word(loc, 0);
        Value valid = arith::CmpIOp::create(
            rewriter, loc, arith::CmpIPredicate::ne, *token, zero);
        Value status =
            arith::SelectOp::create(rewriter, loc, valid, zero, word(loc, -4));
        rewriter.replaceOp(op, {*token, status});
      } else if (isa<runtime::BufferReleaseOp>(op)) {
        auto ticket =
            call(loc, "__vrc_native_device_release", i32, op->getOperands());
        if (failed(ticket))
          return failure();
        auto status = call(loc, "__vrc_native_device_wait", i32, *ticket);
        if (failed(status))
          return failure();
        rewriter.replaceOp(op, *status);
      } else if (isa<runtime::AwaitOp, runtime::EventAsAsyncOp>(op)) {
        if (failed(lowerAwait(op, isa<runtime::EventAsAsyncOp>(op))))
          return failure();
      } else if (auto cast = dyn_cast<UnrealizedConversionCastOp>(op)) {
        if (cast.getInputs().getTypes() == cast.getResultTypes())
          rewriter.replaceOp(cast, cast.getInputs());
      } else {
        StringRef name = llvm::TypeSwitch<Operation *, StringRef>(op)
                             .Case<runtime::BufferUploadOp>([](auto) {
                               return "__vrc_native_device_upload";
                             })
                             .Case<runtime::BufferReadbackOp>([](auto) {
                               return "__vrc_native_device_readback";
                             })
                             .Case<runtime::BufferCopyOp>([](auto) {
                               return "__vrc_native_device_copy";
                             })
                             .Case<runtime::BufferFillOp>([](auto) {
                               return "__vrc_native_device_fill";
                             })
                             .Default([](auto) { return StringRef{}; });
        if (name.empty())
          return op->emitError("unsupported Native Host Device operation");
        if (failed(replaceWithCall(op, name)))
          return failure();
      }
    }
    for (auto descriptor : descriptors) {
      if (!descriptor.use_empty())
        return descriptor.emitError(
            "native Device descriptor escapes its issue site");
      rewriter.eraseOp(descriptor);
    }
    return success();
  }
};

struct LowerHostDeviceToNativePass
    : PassWrapper<LowerHostDeviceToNativePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerHostDeviceToNativePass)

  StringRef getArgument() const override {
    return "vrc-lower-host-device-to-native";
  }
  StringRef getDescription() const override {
    return "Lower Host Device operations to the native command ABI";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, func::FuncDialect, LLVM::LLVMDialect>();
  }
  void runOnOperation() override {
    if (failed(NativeDeviceLowering(getOperation()).run()))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createLowerHostDeviceToNativePass() {
  return std::make_unique<LowerHostDeviceToNativePass>();
}

} // namespace vrc
