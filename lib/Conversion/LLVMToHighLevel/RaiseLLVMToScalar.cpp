#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/Support/KnownBits.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_RAISELLVMTOSCALARPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {
bool isScalar(Type type) {
  return isa<IntegerType, ::vrc::udonhl::PtrType>(type) || type.isF32() ||
         type.isF64();
}

// Match operation names explicitly. Unknown LLVM operations are never legal.
StringRef raisedName(StringRef name) {
  return llvm::StringSwitch<StringRef>(name)
      .Case("llvm.add", "arith.addi")
      .Case("llvm.sub", "arith.subi")
      .Case("llvm.mul", "arith.muli")
      .Case("llvm.sdiv", "arith.divsi")
      .Case("llvm.udiv", "arith.divui")
      .Case("llvm.srem", "arith.remsi")
      .Case("llvm.urem", "arith.remui")
      .Case("llvm.and", "arith.andi")
      .Case("llvm.or", "arith.ori")
      .Case("llvm.xor", "arith.xori")
      .Case("llvm.shl", "arith.shli")
      .Case("llvm.lshr", "arith.shrui")
      .Case("llvm.ashr", "arith.shrsi")
      .Case("llvm.zext", "arith.extui")
      .Case("llvm.sext", "arith.extsi")
      .Case("llvm.trunc", "arith.trunci")
      .Case("llvm.fadd", "arith.addf")
      .Case("llvm.fsub", "arith.subf")
      .Case("llvm.fmul", "arith.mulf")
      .Case("llvm.fneg", "arith.negf")
      .Case("llvm.fdiv", "arith.divf")
      .Case("llvm.uitofp", "arith.uitofp")
      .Case("llvm.sitofp", "arith.sitofp")
      .Case("llvm.fptosi", "arith.fptosi")
      .Case("llvm.fptoui", "arith.fptoui")
      .Case("llvm.intr.smin", "arith.minsi")
      .Case("llvm.intr.smax", "arith.maxsi")
      .Case("llvm.intr.umin", "arith.minui")
      .Case("llvm.intr.umax", "arith.maxui")
      .Case("llvm.bitcast", "arith.bitcast")
      .Case("llvm.select", "arith.select")
      .Default("");
}

LogicalResult reject(Operation *op, StringRef reason) {
  return op->emitError() << "cannot raise " << op->getName() << ": " << reason;
}

LogicalResult checkArgumentAttrs(Operation *op, ArrayAttr attributes,
                                 bool allowResultRange = false) {
  if (!attributes)
    return success();
  for (Attribute value : attributes)
    for (NamedAttribute attr : cast<DictionaryAttr>(value))
      if (attr.getName() != "llvm.noundef" &&
          !(allowResultRange && attr.getName() == "llvm.range"))
        return reject(
            op, "ABI argument/result attributes require explicit recovery");
  return success();
}

LogicalResult checkPortableI32BitwiseLeaf(LLVM::LLVMFuncOp function) {
  auto rejectLeaf = [&] {
    return reject(function,
                  "portable i32 bitwise mode requires a single-block i32 leaf");
  };
  auto isI32 = [](Type type) { return type.isInteger(32); };
  if (!llvm::hasSingleElement(function.getBody()) ||
      !llvm::all_of(function.getArgumentTypes(), isI32) ||
      !llvm::hasSingleElement(function.getResultTypes()) ||
      !isI32(function.getResultTypes().front()))
    return rejectLeaf();

  Block &block = function.getBody().front();
  auto returned = dyn_cast<LLVM::ReturnOp>(block.getTerminator());
  if (!returned || returned.getNumOperands() != 1)
    return rejectLeaf();
  llvm::DenseMap<Value, llvm::KnownBits> known;
  for (BlockArgument arg : block.getArguments())
    known.try_emplace(arg, 32);
  for (Operation &op : block.without_terminator()) {
    if (op.getNumResults() != 1 || !isI32(op.getResult(0).getType()) ||
        !llvm::all_of(op.getOperandTypes(), isI32))
      return rejectLeaf();
    if (auto constant = dyn_cast<LLVM::ConstantOp>(op)) {
      auto literal = dyn_cast<IntegerAttr>(constant.getValue());
      if (!literal || !isI32(literal.getType()))
        return rejectLeaf();
      known.try_emplace(constant.getResult(),
                        llvm::KnownBits::makeConstant(literal.getValue()));
      continue;
    }
    if (!isa<LLVM::AndOp, LLVM::OrOp, LLVM::XOrOp>(op))
      return rejectLeaf();
    const llvm::KnownBits &left = known.find(op.getOperand(0))->second;
    const llvm::KnownBits &right = known.find(op.getOperand(1))->second;
    llvm::KnownBits result = left;
    if (isa<LLVM::AndOp>(op))
      result &= right;
    else if (isa<LLVM::OrOp>(op))
      result |= right;
    else
      result ^= right;
    known.try_emplace(op.getResult(0), std::move(result));
  }
  Attribute resultRange = function.getResultAttr(0, "llvm.range");
  if (!resultRange)
    return success();
  auto range = dyn_cast<LLVM::ConstantRangeAttr>(resultRange);
  if (range && range.getLower().getBitWidth() == 32 &&
      range.getUpper().getBitWidth() == 32 &&
      range.getLower() != range.getUpper()) {
    auto bits = known.find(returned.getOperand(0))->second;
    auto proven = llvm::ConstantRange::fromKnownBits(bits, /*IsSigned=*/false);
    if (llvm::ConstantRange(range.getLower(), range.getUpper())
            .contains(proven))
      return success();
  }
  return reject(function, "cannot prove portable i32 bitwise result range");
}

LogicalResult checkFunction(LLVM::LLVMFuncOp function,
                            bool portableI32Bitwise) {
  if (function.getCConv() != LLVM::cconv::CConv::C)
    return reject(function, "only C calling convention is proven; OpenCL "
                            "GPU/ABI recovery is pending");
  if (function.isVarArg())
    return reject(function, "variadic ABI recovery is pending");
  if (function.getLinkage() != LLVM::Linkage::External &&
      function.getLinkage() != LLVM::Linkage::Internal &&
      function.getLinkage() != LLVM::Linkage::Private)
    return reject(function, "linkage recovery is pending for this linkage");
  if (!llvm::all_of(function.getArgumentTypes(), isScalar) ||
      !llvm::all_of(function.getResultTypes(), isScalar))
    return reject(function,
                  "pointer/aggregate ABI requires memory/provenance recovery");
  if (portableI32Bitwise && failed(checkPortableI32BitwiseLeaf(function)))
    return failure();
  for (NamedAttribute attr : function->getAttrs()) {
    auto name = attr.getName().getValue();
    if (name.starts_with("vrc."))
      continue;
    if (portableI32Bitwise &&
        (name == "target_cpu" || name == "target_features" ||
         name == "uwtable_kind"))
      continue;
    bool known =
        llvm::StringSwitch<bool>(name)
            .Cases({"CConv", "function_type", "linkage", "sym_name"}, true)
            .Cases({"arg_attrs", "res_attrs", "unnamed_addr", "visibility_"},
                   true)
            .Cases({"sym_visibility", "dso_local", "frame_pointer"}, true)
            .Cases({"no_inline", "always_inline", "no_unwind", "optimize_none"},
                   true)
            .Cases({"optimize_for_size", "min_size", "will_return",
                    "memory_effects"},
                   true)
            .Case("passthrough", true)
            .Default(false);
    if (!known)
      return function.emitError()
             << "cannot raise llvm.func: unproven function attribute '" << name
             << "'";
  }
  // Unknown target attributes may change arithmetic or ABI semantics. Accept
  // only the default C frontend attributes that have no effect on this subset.
  if (auto passthrough = function->getAttrOfType<ArrayAttr>("passthrough")) {
    for (auto attr : passthrough) {
      if (auto string = dyn_cast<StringAttr>(attr)) {
        if (string.getValue() == "norecurse" ||
            string.getValue() == "mustprogress" ||
            string.getValue() == "nofree" || string.getValue() == "nosync")
          continue;
      }
      if (auto pair = dyn_cast<ArrayAttr>(attr)) {
        // These frontend tuning attributes do not change the accepted scalar
        // operations. Stack-protector enablement itself is not accepted.
        if (pair.size() == 2 && isa<StringAttr>(pair[0]) &&
            isa<StringAttr>(pair[1])) {
          auto key = cast<StringAttr>(pair[0]).getValue();
          auto value = cast<StringAttr>(pair[1]).getValue();
          if ((key == "no-trapping-math" && value == "true") ||
              key == "stack-protector-buffer-size")
            continue;
          // The LLVM importer may also put the CPU in passthrough. Require
          // it to agree with the typed attribute archived with this leaf.
          if (portableI32Bitwise && key == "target-cpu" &&
              function.getTargetCpuAttr() &&
              value == function.getTargetCpuAttr().getValue())
            continue;
        }
      }
      return reject(function,
                    "target/passthrough function attributes are not proven");
    }
  }
  if (failed(checkArgumentAttrs(function, function.getArgAttrsAttr())) ||
      failed(checkArgumentAttrs(function, function.getResAttrsAttr(),
                                /*allowResultRange=*/portableI32Bitwise)))
    return failure();
  return success();
}

LogicalResult checkOperation(Operation *op, bool portableI32Bitwise) {
  if (auto function = dyn_cast<LLVM::LLVMFuncOp>(op))
    return checkFunction(function, portableI32Bitwise);
  for (Type type : op->getOperandTypes())
    if (!isScalar(type))
      return reject(op,
                    "non-scalar operand requires memory/provenance recovery");
  for (Type type : op->getResultTypes())
    if (!isScalar(type))
      return reject(op,
                    "non-scalar result requires memory/provenance recovery");
  if (auto fastmath = dyn_cast<LLVM::FastmathFlagsInterface>(op))
    if (fastmath.getFastmathAttr().getValue() != LLVM::FastmathFlags::none)
      return reject(op, "fast-math recovery is pending");
  // `exact` on a right shift only makes the result poison when a shifted-out
  // bit is set. The unflagged arith shift is defined for every such input and
  // equal for all others, so raising to it refines the LLVM operation. Clang
  // emits the flag for `1 << (31 - n)`-style bit scans.
  bool exactShift = isa<LLVM::LShrOp, LLVM::AShrOp>(op);
  // The remaining flags have no implemented mapping.
  for (StringRef name : {"isExact", "nonNeg", "isDisjoint", "samesign"})
    if (op->hasAttr(name) && !(exactShift && name == "isExact"))
      return reject(op, "poison-generating flag has no implemented mapping");
  if (auto call = dyn_cast<LLVM::CallOp>(op)) {
    if (!call.getCallee() || call.getCConv() != LLVM::cconv::CConv::C ||
        !call.getOpBundleSizes().empty() || call.getVarCalleeType())
      return reject(op,
                    "only direct nonvariadic C calls without operand bundles "
                    "are proven");
    if (failed(checkArgumentAttrs(op, call.getArgAttrsAttr())) ||
        failed(checkArgumentAttrs(op, call.getResAttrsAttr())))
      return failure();
    for (NamedAttribute attr : op->getAttrs()) {
      auto name = attr.getName().getValue();
      if (!llvm::StringSwitch<bool>(name)
               // Tail position, no-unwind, and read/write summaries only
               // constrain optimization; lowering the call as an ordinary C
               // call preserves all observable behavior.
               .Cases({"callee", "CConv", "TailCallKind", "fastmathFlags",
                       "memory_effects", "no_unwind"},
                      true)
               .Cases({"arg_attrs", "res_attrs", "operandSegmentSizes",
                       "op_bundle_sizes"},
                      true)
               .Default(false))
        return reject(op, "unproven instruction attribute on scalar call");
    }
    return success();
  }
  for (NamedAttribute attr : op->getAttrs()) {
    auto name = attr.getName().getValue();
    if (name.starts_with("vrc.") || (exactShift && name == "isExact"))
      continue;
    if (!llvm::StringSwitch<bool>(name)
             .Cases({"value", "predicate", "overflowFlags", "fastmathFlags"},
                    true)
             .Cases({"operandSegmentSizes", "case_operand_segments",
                     "case_values", "branch_weights", "loop_annotation"},
                    true)
             .Default(false))
      return op->emitError()
             << "cannot raise " << op->getName()
             << ": unproven instruction attribute '" << name << "'";
  }
  if (auto constant = dyn_cast<LLVM::ConstantOp>(op)) {
    if (!isa<IntegerAttr, FloatAttr>(constant.getValue()))
      return reject(op, "only scalar integer/float constants are supported");
    return success();
  }
  // Picking zero is a valid refinement of LLVM undef. This is especially
  // useful for optimized loop-carried values whose initial value is never
  // observed on a defined execution.
  if (isa<LLVM::UndefOp>(op))
    return success();
  if (isa<LLVM::BitcastOp>(op)) {
    Type source = op->getOperand(0).getType();
    Type target = op->getResult(0).getType();
    bool proven = (source.isF32() && target.isInteger(32)) ||
                  (source.isInteger(32) && target.isF32());
    if (!proven)
      return reject(op, "only bit-exact f32/i32 scalar casts are proven");
    return success();
  }
  if (!raisedName(op->getName().getStringRef()).empty() ||
      isa<LLVM::FCmpOp, LLVM::ICmpOp, LLVM::BrOp, LLVM::CondBrOp,
          LLVM::SwitchOp, LLVM::ReturnOp>(op))
    return success();
  return reject(op, "unsupported semantics; memory, calls, poison and GPU "
                    "recovery are pending");
}

struct FunctionPattern : OpConversionPattern<LLVM::LLVMFuncOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::LLVMFuncOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type =
        rewriter.getFunctionType(op.getArgumentTypes(), op.getResultTypes());
    auto function =
        func::FuncOp::create(rewriter, op.getLoc(), op.getSymName(), type);
    if (op.isExternal() || op.getLinkage() != LLVM::Linkage::External)
      function.setPrivate();
    // Keep the source contract for later ABI/debug work, without pretending
    // LLVM attributes automatically have func-dialect semantics.
    function->setAttr("vrc.llvm_function",
                      rewriter.getDictionaryAttr(op->getAttrs()));
    for (NamedAttribute attr : op->getAttrs())
      if (attr.getName().getValue().starts_with("vrc."))
        function->setAttr(attr.getName(), attr.getValue());
    rewriter.inlineRegionBefore(op.getBody(), function.getBody(),
                                function.end());
    rewriter.eraseOp(op);
    return success();
  }
};

struct ScalarPattern : ConversionPattern {
  ScalarPattern(StringRef source, StringRef target, MLIRContext *context)
      : ConversionPattern(source, 1, context), target(target) {}
  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    OperationState state(op->getLoc(), target);
    state.addOperands(operands);
    state.addTypes(op->getResultTypes());
    if (auto flags = dyn_cast<LLVM::IntegerOverflowFlagsInterface>(op)) {
      auto mapped = arith::IntegerOverflowFlags::none;
      auto source = flags.getOverflowFlags();
      if (LLVM::bitEnumContainsAll(source, LLVM::IntegerOverflowFlags::nsw))
        mapped = mapped | arith::IntegerOverflowFlags::nsw;
      if (LLVM::bitEnumContainsAll(source, LLVM::IntegerOverflowFlags::nuw))
        mapped = mapped | arith::IntegerOverflowFlags::nuw;
      state.addAttribute("overflowFlags", arith::IntegerOverflowFlagsAttr::get(
                                              getContext(), mapped));
    }
    auto *raised = rewriter.create(state);
    rewriter.replaceOp(op, raised->getResults());
    return success();
  }
  StringRef target;
};
struct CallPattern : OpConversionPattern<LLVM::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::CallOp>(
        op, *op.getCallee(), op.getResultTypes(), adaptor.getOperands());
    return success();
  }
};
struct ConstantPattern : OpConversionPattern<LLVM::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::ConstantOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(
        op, op.getType(), cast<TypedAttr>(op.getValue()));
    return success();
  }
};
struct UndefPattern : OpConversionPattern<LLVM::UndefOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::UndefOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    TypedAttr zero = rewriter.getZeroAttr(op.getType());
    if (!zero)
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, op.getType(), zero);
    return success();
  }
};
struct ComparePattern : OpConversionPattern<LLVM::ICmpOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::ICmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto predicate = arith::symbolizeCmpIPredicate(
        LLVM::stringifyICmpPredicate(op.getPredicate()));
    if (!predicate)
      return failure();
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, *predicate, adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};
struct FloatComparePattern : OpConversionPattern<LLVM::FCmpOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::FCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto predicate = arith::symbolizeCmpFPredicate(
        LLVM::stringifyFCmpPredicate(op.getPredicate()));
    if (!predicate)
      return failure();
    rewriter.replaceOpWithNewOp<arith::CmpFOp>(op, *predicate, adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};
struct BranchPattern : OpConversionPattern<LLVM::BrOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::BrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::BranchOp>(op, op.getDest(),
                                              adaptor.getDestOperands());
    return success();
  }
};
struct CondBranchPattern : OpConversionPattern<LLVM::CondBrOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::CondBrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), op.getTrueDest(),
        adaptor.getTrueDestOperands(), op.getFalseDest(),
        adaptor.getFalseDestOperands());
    return success();
  }
};
struct SwitchPattern : OpConversionPattern<LLVM::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::SwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<SmallVector<Value>> caseOperandStorage;
    SmallVector<ValueRange> caseOperands;
    for (ValueRange operands : adaptor.getCaseOperands())
      caseOperandStorage.emplace_back(operands.begin(), operands.end());
    for (const SmallVector<Value> &operands : caseOperandStorage)
      caseOperands.emplace_back(operands);
    // The Udon backend compares switch flags as SystemInt32. A narrower
    // integer flag is widened with zero extension together with its case
    // values, which preserves equality of the bit patterns.
    Value flag = adaptor.getValue();
    DenseIntElementsAttr caseValues = op.getCaseValuesAttr();
    auto flagType = dyn_cast<IntegerType>(flag.getType());
    if (flagType && flagType.getWidth() < 32) {
      flag = arith::ExtUIOp::create(rewriter, op.getLoc(),
                                    rewriter.getI32Type(), flag);
      if (caseValues) {
        SmallVector<int32_t> widened;
        for (const APInt &value : caseValues.getValues<APInt>())
          widened.push_back(static_cast<int32_t>(value.getZExtValue()));
        caseValues = rewriter.getI32VectorAttr(widened);
      }
    }
    cf::SwitchOp::create(rewriter, op.getLoc(), flag,
                         op.getDefaultDestination(),
                         adaptor.getDefaultOperands(), caseValues,
                         op.getCaseDestinations(), caseOperands);
    rewriter.eraseOp(op);
    return success();
  }
};
struct ReturnPattern : OpConversionPattern<LLVM::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(LLVM::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

struct RaiseLLVMToScalarPass
    : impl::RaiseLLVMToScalarPassBase<RaiseLLVMToScalarPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Preflight before rewriting: diagnose at the original operation/location.
    if (module
            .walk([this](Operation *op) {
              if (op->getName().getDialectNamespace() == "llvm" &&
                  failed(checkOperation(op, portableI32Bitwise)))
                return WalkResult::interrupt();
              return WalkResult::advance();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }
    ConversionTarget target(getContext());
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<
        func::FuncDialect, arith::ArithDialect, cf::ControlFlowDialect,
        memref::MemRefDialect, math::MathDialect, gpu::GPUDialect,
        ::vrc::vrc::VRCDialect, ::vrc::udonhl::UdonHLDialect>();
    target.addIllegalDialect<LLVM::LLVMDialect>();
    RewritePatternSet patterns(&getContext());
    patterns.add<FunctionPattern, ConstantPattern, UndefPattern, ComparePattern,
                 FloatComparePattern, BranchPattern, CondBranchPattern,
                 SwitchPattern, ReturnPattern, CallPattern>(&getContext());
    for (auto source : {"llvm.add",       "llvm.sub",       "llvm.mul",
                        "llvm.sdiv",      "llvm.udiv",      "llvm.srem",
                        "llvm.urem",      "llvm.and",       "llvm.or",
                        "llvm.xor",       "llvm.shl",       "llvm.lshr",
                        "llvm.ashr",      "llvm.zext",      "llvm.sext",
                        "llvm.trunc",     "llvm.fadd",      "llvm.fsub",
                        "llvm.fmul",      "llvm.fneg",      "llvm.select",
                        "llvm.fdiv",      "llvm.uitofp",    "llvm.sitofp",
                        "llvm.fptosi",    "llvm.fptoui",    "llvm.intr.smin",
                        "llvm.intr.smax", "llvm.intr.umin", "llvm.intr.umax",
                        "llvm.bitcast"})
      patterns.add<ScalarPattern>(source, raisedName(source), &getContext());
    if (failed(applyFullConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

void registerHighLevelRecoveryPipeline() {
  PassPipelineRegistration<>(
      "vrc-recover-high-level",
      "Recover proven LLVM memory/scalars and structure the recovered CFG",
      [](OpPassManager &manager) {
        manager.addPass(createExpandScalarIntrinsicsPass());
        manager.addPass(mlir::createMem2Reg());
        RaiseLLVMMemoryPassOptions memoryOptions;
        memoryOptions.allowRawFallback = true;
        manager.addPass(createRaiseLLVMMemoryPass(memoryOptions));
        manager.addPass(createRaiseLLVMRawMemoryPass());
        manager.addPass(createRaiseLLVMToScalarPass());
        manager.addPass(mlir::createLiftControlFlowToSCFPass());
      });
}
} // namespace vrc
