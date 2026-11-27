#include "LegalizeHostArith.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "udoncl/array.h"
#include "udoncl/string.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseSet.h"
using namespace mlir;
namespace vrc {
#define GEN_PASS_DEF_LOWERHOSTTOUDONHLPASS
#include "VRC/Conversion/Passes.h.inc"
namespace {
namespace host = ::vrc::udonhl;
namespace runtime = ::vrc::vrc;
bool scalar(Type type) { return type.isInteger(32) || type.isF32(); }
bool internalScalar(Type type) {
  return scalar(type) || type.isInteger(1) || type.isInteger(8) ||
         type.isInteger(16) || type.isInteger(64) || type.isIndex();
}
bool supportedIndexCast(arith::IndexCastOp cast) {
  Type input = cast.getOperand().getType();
  Type output = cast.getResult().getType();
  return (input.isInteger(32) && output.isIndex()) ||
         (input.isIndex() && output.isInteger(32));
}
bool publicArray(Type type) {
  auto memref = dyn_cast<MemRefType>(type);
  return memref && memref.getRank() == 1 && memref.getLayout().isIdentity() &&
         (memref.getElementType().isInteger(32) ||
          memref.getElementType().isF32());
}
bool publicString(Type type) {
  auto pointer = dyn_cast<host::PtrType>(type);
  return pointer && pointer.getAddressSpace() == UDONCL_STRING_ADDRESS_SPACE;
}
bool publicInt32ArrayReference(Type type) {
  auto pointer = dyn_cast<host::PtrType>(type);
  return pointer &&
         pointer.getAddressSpace() == UDONCL_INT32_ARRAY_ADDRESS_SPACE;
}
bool publicType(Type type) {
  return scalar(type) || publicArray(type) || publicString(type) ||
         publicInt32ArrayReference(type);
}
bool internalType(Type type) {
  return internalScalar(type) || publicArray(type) ||
         isa<runtime::BufferType, runtime::DispatchDescType, runtime::EventType,
             host::PtrType, host::FrameType>(type);
}
struct CallPattern : OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    OperationState state(op.getLoc(), host::CallOp::getOperationName());
    state.addOperands(adaptor.getOperands());
    state.addTypes(op.getResultTypes());
    state.addAttribute("callee", op.getCalleeAttr());
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getCalleeAttr());
    auto effect = callee ? callee->getAttrOfType<StringAttr>("vrc.async_effect")
                         : StringAttr();
    state.addAttribute("call_policy",
                       host::CallPolicyAttr::get(
                           getContext(), effect && effect == "may_suspend"
                                             ? host::CallPolicy::MaySuspend
                                             : host::CallPolicy::Normal));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};
struct LowerHostToUdonHLPass
    : impl::LowerHostToUdonHLPassBase<LowerHostToUdonHLPass> {
  void runOnOperation() override {
    auto module = getOperation();
    {
      ConversionTarget target(getContext());
      target.addIllegalDialect<scf::SCFDialect>();
      target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
      RewritePatternSet patterns(&getContext());
      populateSCFToControlFlowConversionPatterns(patterns);
      if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
        module.emitError(
            "failed to lower recovered structured Host control flow");
        signalPassFailure();
        return;
      }
    }
    SmallVector<ub::PoisonOp> poisonValues;
    module.walk([&](ub::PoisonOp poison) { poisonValues.push_back(poison); });
    for (ub::PoisonOp poison : poisonValues) {
      Type type = poison.getType();
      if (!internalScalar(type)) {
        poison.emitError("unsupported poison type in recovered Host code");
        signalPassFailure();
        return;
      }
      // Udon has no poison value. A zero realization is valid for the
      // undefined C executions represented by LLVM poison and keeps valid C
      // paths deterministic; public ABI validation below still rejects types
      // that cannot be represented by the target.
      OpBuilder builder(poison);
      auto zero = arith::ConstantOp::create(builder, poison.getLoc(), type,
                                            builder.getZeroAttr(type));
      poison.replaceAllUsesWith(zero.getResult());
      poison.erase();
    }
    // Udon has the signed extrema of i32 values only. The unsigned extrema
    // and the signed extrema of i8 and i16 values become a comparison, which
    // legalizeHostArith widens when it is narrow, and a select.
    SmallVector<Operation *> extrema;
    module.walk([&](Operation *op) {
      if (isa<arith::MaxUIOp, arith::MinUIOp>(op) ||
          (isa<arith::MaxSIOp, arith::MinSIOp>(op) &&
           (op->getResult(0).getType().isInteger(8) ||
            op->getResult(0).getType().isInteger(16))))
        extrema.push_back(op);
    });
    for (Operation *op : extrema) {
      OpBuilder builder(op);
      Value lhs = op->getOperand(0);
      Value rhs = op->getOperand(1);
      arith::CmpIPredicate predicate =
          isa<arith::MaxUIOp>(op)   ? arith::CmpIPredicate::ugt
          : isa<arith::MinUIOp>(op) ? arith::CmpIPredicate::ult
          : isa<arith::MaxSIOp>(op) ? arith::CmpIPredicate::sgt
                                    : arith::CmpIPredicate::slt;
      auto comparison =
          arith::CmpIOp::create(builder, op->getLoc(), predicate, lhs, rhs);
      auto selected =
          arith::SelectOp::create(builder, op->getLoc(), comparison, lhs, rhs);
      op->getResult(0).replaceAllUsesWith(selected.getResult());
      op->erase();
    }
    legalizeHostArith(module);
    if (auto abi = module->getAttrOfType<IntegerAttr>("vrc.abi_version"))
      if (abi.getInt() != 1) {
        module.emitError("unsupported Host/Device ABI version");
        signalPassFailure();
        return;
      }
    if (auto target = module->getAttrOfType<StringAttr>("vrc.target"))
      if (target != "vrc-pc") {
        module.emitError("initial boundary target is vrc-pc");
        signalPassFailure();
        return;
      }
    SmallVector<func::FuncOp> functions;
    llvm::SmallDenseSet<int64_t> exportIds;
    for (auto function : module.getOps<func::FuncOp>()) {
      functions.push_back(function);
      auto fail = [&](StringRef message) {
        function.emitError(message);
        signalPassFailure();
      };
      if (function->hasAttr("vrc.export_id") &&
          !function->getAttrOfType<IntegerAttr>("vrc.export_id")) {
        fail("vrc.export_id must be an integer");
        return;
      }
      auto effect = function->getAttrOfType<StringAttr>("vrc.async_effect");
      if (effect && effect != "none" && effect != "may_suspend") {
        fail("unsupported Host async effect");
        return;
      }
      if (function.isExternal()) {
        auto intrinsic = function->getAttrOfType<StringAttr>("vrc.intrinsic");
        if (!intrinsic ||
            (intrinsic != "dispatch" && intrinsic != "buffer_alloc" &&
             intrinsic != "static_buffer" && intrinsic != "buffer_release" &&
             intrinsic != "buffer_copy" && intrinsic != "buffer_upload" &&
             intrinsic != "buffer_readback" && intrinsic != "await" &&
             intrinsic != "event_status") ||
            function->hasAttr("vrc.export_id")) {
          fail("external Host calls require a recognized internal runtime "
               "intrinsic");
          return;
        }
        continue;
      }
      if (!llvm::all_of(function.getArgumentTypes(), internalType) ||
          !llvm::all_of(function.getResultTypes(), internalType)) {
        fail("unsupported Host ABI type; pointers, memory and aggregate "
             "lowering remain pending");
        return;
      }
      if (auto id = function->getAttrOfType<IntegerAttr>("vrc.export_id")) {
        if (id.getInt() <= 0 || id.getInt() > INT32_MAX ||
            !exportIds.insert(id.getInt()).second ||
            !llvm::all_of(function.getArgumentTypes(), publicType) ||
            !llvm::all_of(function.getResultTypes(), publicType) ||
            function.getFunctionType().getNumResults() > 1 ||
            function.isPrivate()) {
          fail("export id/signature must be unique and use public scalar or "
               "one-dimensional array types; opaque resources are internal "
               "only");
          return;
        }
      }
      for (Block &block : function.getBody()) {
        if (!llvm::all_of(block.getArgumentTypes(), internalType)) {
          fail("unsupported Host block argument type");
          return;
        }
        for (Operation &op : block) {
          if (auto cast = dyn_cast<arith::IndexCastOp>(op))
            if (!supportedIndexCast(cast)) {
              cast.emitError(
                  "vrc-pc Host index casts support only i32 and index");
              signalPassFailure();
              return;
            }
          bool udonHL = op.getName().getDialectNamespace() == "udonhl";
          if (!udonHL &&
              !isa<func::CallOp, func::ReturnOp, cf::BranchOp, cf::CondBranchOp,
                   cf::SwitchOp, UnrealizedConversionCastOp,
                   runtime::DispatchDescCreateOp, runtime::DispatchOp,
                   runtime::BufferAllocOp, runtime::StaticBufferOp,
                   runtime::AssignedBufferOp, runtime::BufferReleaseOp,
                   runtime::BufferCopyOp, runtime::BufferFillOp,
                   runtime::BufferUploadOp, runtime::BufferReadbackOp,
                   runtime::AwaitOp, runtime::EventStatusOp, memref::LoadOp,
                   memref::StoreOp, memref::AllocaOp, memref::GetGlobalOp,
                   arith::ConstantOp, arith::AddIOp, arith::SubIOp,
                   arith::MulIOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
                   arith::DivSIOp, arith::DivUIOp, arith::RemSIOp,
                   arith::RemUIOp, arith::DivFOp, arith::CmpIOp, arith::CmpFOp>(
                  op) &&
              !isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
                   arith::ShRSIOp, arith::ShRUIOp, arith::SelectOp,
                   arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp,
                   arith::TruncIOp, arith::SIToFPOp, arith::UIToFPOp,
                   arith::FPToSIOp, arith::BitcastOp, arith::MaxSIOp,
                   arith::MinSIOp>(op)) {
            op.emitError() << "operation " << op.getName()
                           << " is outside the initial Host lowering pattern";
            signalPassFailure();
            return;
          }
          if (!llvm::all_of(op.getResultTypes(), internalType)) {
            op.emitError("unsupported Host intermediate type");
            signalPassFailure();
            return;
          }
        }
      }
    }
    // Direct calls may carry a proven may_suspend effect, but recursive SCCs
    // still require explicit frame lowering before conversion.
    llvm::DenseSet<Operation *> active, done;
    auto visit = [&](auto &&self, func::FuncOp function) -> LogicalResult {
      if (done.contains(function))
        return success();
      if (!active.insert(function).second)
        return function.emitError(
            "recursive call graph needs SCC/frame lowering");
      for (auto call : function.getOps<func::CallOp>()) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee || callee->getParentOp() != module)
          return call.emitError(
              "Host callee must resolve within the same module");
        if (failed(self(self, callee)))
          return failure();
      }
      active.erase(function);
      done.insert(function);
      return success();
    };
    for (auto function : functions)
      if (failed(visit(visit, function))) {
        signalPassFailure();
        return;
      }
    ConversionTarget target(getContext());
    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp call) {
      auto function = call->getParentOfType<func::FuncOp>();
      return !function || function->getParentOp() != module;
    });
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    RewritePatternSet patterns(&getContext());
    patterns.add<CallPattern>(&getContext());
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    module->setAttr("vrc.host_stage", StringAttr::get(&getContext(), "udonhl"));
    module->setAttr("vrc.abi_version",
                    IntegerAttr::get(IntegerType::get(&getContext(), 32), 1));
  }
};
} // namespace
} // namespace vrc
