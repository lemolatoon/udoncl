#include "LinalgGather.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace vrc {
namespace {

RankedTensorType matrixType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || tensor.getRank() != 2 ||
      tensor.getEncoding() || !tensor.getElementType().isF32() ||
      !llvm::all_of(tensor.getShape(), [](int64_t extent) {
        return extent > 0 && extent <= vrcgpu::gatherSurfaceExtent;
      }))
    return {};
  return tensor;
}

bool legalLaneOp(Operation &op) {
  return op.getNumResults() == 1 && op.getResult(0).getType().isF32() &&
         isa<arith::ConstantOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
             arith::DivFOp, arith::NegFOp>(op);
}

struct InputView {
  unsigned argument;
  AffineMap indexing;
  int64_t columns;
};

struct Plan {
  SmallVector<Type> buffers;
  SmallVector<InputView> views;
  SmallVector<arith::ConstantOp> constants;
  linalg::GenericOp generic;
  int64_t words;
  int64_t columns;
};

FailureOr<Plan> proveLayout(func::FuncOp source) {
  FunctionType signature = source.getFunctionType();
  if (!source.getBody().hasOneBlock() || signature.getNumResults() != 1 ||
      signature.getNumInputs() < 1 || signature.getNumInputs() > 13)
    return source.emitError("requires one tensor result and 1 to 13 inputs");
  auto target = matrixType(signature.getResult(0));
  if (!target || target.getNumElements() > vrcgpu::gatherSurfaceExtent)
    return source.emitError("requires a dense static FP32 matrix output within "
                            "the gather surface width");

  auto ret = dyn_cast<func::ReturnOp>(source.front().getTerminator());
  auto generic = ret ? ret.getOperand(0).getDefiningOp<linalg::GenericOp>()
                     : linalg::GenericOp();
  if (!generic || !generic.hasPureTensorSemantics() ||
      generic.getNumDpsInits() != 1 || generic.getNumResults() != 1 ||
      !generic.getIndexingMapsArray().back().isIdentity() ||
      generic.getNumLoops() != 2 || generic.getNumParallelLoops() != 2)
    return source.emitError("requires a fully covered parallel tensor output");

  Plan plan{{}, {}, {}, generic, target.getNumElements(), target.getDimSize(1)};
  for (Type type : signature.getInputs()) {
    auto tensor = matrixType(type);
    if (!tensor || tensor.getNumElements() > vrcgpu::gatherMaxWords)
      return source.emitError("requires static FP32 matrix inputs");
    plan.buffers.push_back(
        MemRefType::get({tensor.getNumElements()}, tensor.getElementType()));
  }
  plan.buffers.push_back(
      MemRefType::get({plan.words}, target.getElementType()));

  SmallVector<AffineMap> maps = generic.getIndexingMapsArray();
  for (auto [index, input] : llvm::enumerate(generic.getDpsInputs())) {
    auto argument = dyn_cast<BlockArgument>(input);
    AffineMap indexing = maps[index];
    if (!argument || argument.getOwner() != &source.front() ||
        !indexing.isPermutation())
      return generic.emitError("requires a fused matrix input with a proven "
                               "permutation indexing map");
    auto tensor = cast<RankedTensorType>(input.getType());
    for (auto [dimension, expression] : llvm::enumerate(indexing.getResults()))
      if (tensor.getDimSize(dimension) !=
          target.getDimSize(cast<AffineDimExpr>(expression).getPosition()))
        return generic.emitError("input permutation does not match the output "
                                 "iteration domain");
    plan.views.push_back(
        {argument.getArgNumber(), indexing, tensor.getDimSize(1)});
  }
  Block &body = generic.getRegion().front();
  if (!body.getArguments().back().use_empty() ||
      !llvm::all_of(body.without_terminator(), legalLaneOp))
    return generic.emitError("requires pure pointwise FP32 arithmetic that "
                             "does not read an output accumulator");
  for (Operation &op : body)
    for (Value operand : op.getOperands()) {
      if (operand.getParentBlock() == &body)
        continue;
      auto constant = operand.getDefiningOp<arith::ConstantOp>();
      if (!constant || !constant.getType().isF32())
        return op.emitError("tensor layout captures a nonconstant lane value");
      if (!llvm::is_contained(plan.constants, constant))
        plan.constants.push_back(constant);
    }
  return plan;
}

Value indexConstant(OpBuilder &builder, Location loc, int64_t value) {
  return arith::ConstantIndexOp::create(builder, loc, value);
}

void emitGather(func::FuncOp source, StringRef entryName, Plan &plan,
                bool tritonLaunch) {
  OpBuilder builder(source);
  Location loc = source.getLoc();
  auto device =
      gpu::GPUModuleOp::create(builder, loc, (entryName + "_device").str());
  builder.setInsertionPointToStart(device.getBody());
  auto kernel = gpu::GPUFuncOp::create(
      builder, loc, entryName, builder.getFunctionType(plan.buffers, {}));
  kernel->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                  builder.getUnitAttr());
  kernel->setAttr("known_block_size", builder.getDenseI32ArrayAttr({1, 1, 1}));
  kernel->setAttr("known_grid_size",
                  builder.getDenseI32ArrayAttr({int32_t(plan.words), 1, 1}));
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(plan.words));
  if (tritonLaunch) {
    kernel->setAttr("vrc.triton_program_grid",
                    builder.getDenseI32ArrayAttr({1, 1, 1}));
    kernel->setAttr("vrc.triton_program_size",
                    builder.getI32IntegerAttr(plan.words));
  }

  builder.setInsertionPointToStart(&kernel.getBody().front());
  Value lane = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value pitch = indexConstant(builder, loc, plan.columns);
  Value axes[] = {arith::DivUIOp::create(builder, loc, lane, pitch),
                  arith::RemUIOp::create(builder, loc, lane, pitch)};
  IRMapping scalars;
  for (arith::ConstantOp constant : plan.constants)
    builder.clone(*constant, scalars);
  Block &body = plan.generic.getRegion().front();
  for (auto [index, input] : llvm::enumerate(plan.views)) {
    auto axis = [&](unsigned dimension) {
      return axes[cast<AffineDimExpr>(input.indexing.getResult(dimension))
                      .getPosition()];
    };
    Value address = lane;
    if (!input.indexing.isIdentity()) {
      Value base = arith::MulIOp::create(
          builder, loc, axis(0), indexConstant(builder, loc, input.columns));
      address = arith::AddIOp::create(builder, loc, base, axis(1));
    }
    Value value = memref::LoadOp::create(
        builder, loc, kernel.getArgument(input.argument), address);
    scalars.map(body.getArgument(index), value);
  }
  for (Operation &op : body.without_terminator())
    builder.clone(op, scalars);
  auto yield = cast<linalg::YieldOp>(body.getTerminator());
  memref::StoreOp::create(builder, loc, scalars.lookup(yield.getOperand(0)),
                          kernel.getArguments().back(), lane);
  gpu::ReturnOp::create(builder, loc);
}

class LowerLinalgGatherPass
    : public PassWrapper<LowerLinalgGatherPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgGatherPass)

  StringRef getArgument() const override { return "vrc-lower-linalg-gather"; }
  StringRef getDescription() const override {
    return "Fuse and lower a proven tensor layout into one gather kernel";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                    linalg::LinalgDialect, memref::MemRefDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<func::FuncOp>(module.getBody()->front())) {
      module.emitError("requires one tensor layout function");
      return signalPassFailure();
    }
    auto source = cast<func::FuncOp>(module.getBody()->front());
    if (failed(lowerLinalgGather(source, source.getName(), false)))
      return signalPassFailure();
    source.erase();
  }
};

} // namespace

LogicalResult lowerLinalgGather(func::FuncOp source, StringRef entryName,
                                bool tritonLaunch) {
  if (!source.getBody().hasOneBlock() ||
      !llvm::all_of(source.front(), [](Operation &op) {
        auto map = dyn_cast<linalg::GenericOp>(op);
        return isa<tensor::EmptyOp, func::ReturnOp, arith::ConstantOp>(op) ||
               (map && map.hasPureTensorSemantics() &&
                map.getRegion().hasOneBlock() &&
                llvm::all_of(map.getRegion().front().without_terminator(),
                             legalLaneOp));
      }))
    return source.emitError(
        "requires side-effect-free tensor layout operations");
  RewritePatternSet patterns(source.getContext());
  linalg::populateElementwiseOpsFusionPatterns(
      patterns, [](OpOperand *input) { return input->get().hasOneUse(); });
  if (failed(applyPatternsGreedily(source, std::move(patterns))))
    return source.emitError("could not fuse the tensor layout");
  FailureOr<Plan> plan = proveLayout(source);
  if (failed(plan))
    return failure();
  emitGather(source, entryName, *plan, tritonLaunch);
  return success();
}

void registerLinalgGatherPass() { PassRegistration<LowerLinalgGatherPass>(); }

} // namespace vrc
