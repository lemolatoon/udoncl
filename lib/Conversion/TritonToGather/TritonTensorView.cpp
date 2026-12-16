#include "TritonTensorView.h"
#include "LinalgGather.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;

namespace vrc {
namespace {

FloatAttr uniformF32(Value value) {
  Attribute attribute;
  if (!matchPattern(value, m_Constant(&attribute)))
    return {};
  if (auto splat = dyn_cast<SplatElementsAttr>(attribute))
    attribute = splat.getSplatValue<Attribute>();
  auto number = dyn_cast<FloatAttr>(attribute);
  return number && number.getType().isF32() ? number : FloatAttr();
}

bool isPointwise(Operation *op) {
  return isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::NegFOp>(op);
}

// Prove only the value DAG reaching the unique store. Every tensor operation
// is cloned as scalar arithmetic in the Linalg consumer before fusion.
LogicalResult collectPointwise(Value value, Value input, RankedTensorType type,
                               llvm::SetVector<Value> &values) {
  if (value == input || values.contains(value))
    return success();
  Operation *op = value.getDefiningOp();
  if (!op || value.getType() != type)
    return failure();
  if (!uniformF32(value)) {
    if (!isPointwise(op))
      return failure();
    for (Value operand : op->getOperands())
      if (failed(collectPointwise(operand, input, type, values)))
        return failure();
  }
  values.insert(value);
  return success();
}

struct View {
  triton::TransOp transpose;
  triton::StoreOp store;
  RankedTensorType inputType;
  RankedTensorType outputType;
  llvm::SetVector<Value> pointwise;
};

FailureOr<View> planView(triton::FuncOp source, ArrayRef<int64_t> bufferSizes,
                         ArrayRef<int64_t> grid) {
  if (!source.isPublic() || !source.getBody().hasOneBlock() ||
      source.getNumArguments() != 2 ||
      source.getFunctionType().getNumResults() ||
      grid != ArrayRef<int64_t>{1, 1, 1} || bufferSizes.size() != 2)
    return source.emitError("tensor view requires two global FP32 buffers and "
                            "one Triton program");
  for (BlockArgument argument : source.getArguments()) {
    auto pointer = dyn_cast<triton::PointerType>(argument.getType());
    if (!pointer || pointer.getAddressSpace() != triton::PtrAddrSpace::Global ||
        !pointer.getPointeeType().isF32())
      return source.emitError("tensor view requires global FP32 buffers");
  }
  Block &body = source.getBody().front();
  auto transposes = body.getOps<triton::TransOp>();
  auto stores = body.getOps<triton::StoreOp>();
  auto loads = body.getOps<triton::LoadOp>();
  if (!llvm::hasSingleElement(transposes) || !llvm::hasSingleElement(stores) ||
      !llvm::hasSingleElement(loads))
    return source.emitError(
        "tensor view requires one transpose, load and store");
  auto trans = *transposes.begin();
  auto load = *loads.begin();
  auto store = *stores.begin();
  if (trans.getOrder() != ArrayRef<int32_t>{1, 0} || trans.getSrc() != load ||
      store.getMask() || load.getMask() || load.getIsVolatile())
    return source.emitError("tensor view requires one unmasked transpose, "
                            "nonvolatile load and unmasked store");
  auto input = dyn_cast<RankedTensorType>(load.getType());
  auto output = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!input || !output || input.getRank() != 2 || output.getRank() != 2 ||
      !input.hasStaticShape() || !output.hasStaticShape() ||
      input.getEncoding() || output.getEncoding() ||
      output != trans.getType() ||
      !llvm::all_of(input.getShape(),
                    [](int64_t extent) {
                      return extent > 0 &&
                             extent <= vrcgpu::gatherSurfaceExtent;
                    }) ||
      input.getNumElements() > vrcgpu::gatherSurfaceExtent ||
      bufferSizes[0] < input.getNumElements() ||
      bufferSizes[0] > vrcgpu::gatherMaxWords ||
      bufferSizes[1] != output.getNumElements())
    return store.emitError("tensor view must cover the dense output and fit "
                           "within the declared buffers");
  if (!isDenseTritonTilePointer(load.getPtr(), source.getArgument(0)) ||
      !isDenseTritonTilePointer(store.getPtr(), source.getArgument(1)))
    return store.emitError(
        "tensor view requires dense row-major loads and stores");
  for (Operation &op : body)
    if (!op.getRegions().empty() ||
        !(isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp,
              triton::MakeRangeOp, triton::ExpandDimsOp, triton::BroadcastOp,
              triton::SplatOp, triton::AddPtrOp, triton::LoadOp,
              triton::TransOp, triton::StoreOp, triton::ReturnOp>(op) ||
          isPointwise(&op)))
      return op.emitError("unsupported operation in tensor view");

  View view{trans, store, input, output, {}};
  if (failed(collectPointwise(store.getValue(), trans, output, view.pointwise)))
    return store.emitError("tensor view requires pure FP32 arithmetic after "
                           "the transpose");
  return view;
}

func::FuncOp buildTensorPlan(triton::FuncOp source, View &plan) {
  OpBuilder builder(source);
  Location loc = source.getLoc();
  auto function = func::FuncOp::create(
      builder, loc, (source.getName() + "__layout").str(),
      builder.getFunctionType({plan.inputType}, {plan.outputType}));
  Block *body = function.addEntryBlock();
  builder.setInsertionPointToStart(body);
  auto empty = [&]() -> Value {
    return tensor::EmptyOp::create(builder, loc, plan.outputType.getShape(),
                                   plan.outputType.getElementType());
  };
  AffineMap natural = builder.getMultiDimIdentityMap(2);
  AffineMap transpose = AffineMap::getPermutationMap(ArrayRef<unsigned>{1, 0},
                                                     builder.getContext());
  constexpr utils::IteratorType parallel[] = {utils::IteratorType::parallel,
                                              utils::IteratorType::parallel};
  auto view = linalg::GenericOp::create(
      builder, loc, TypeRange{plan.outputType}, body->getArgument(0), empty(),
      ArrayRef<AffineMap>{transpose, natural}, parallel,
      [](OpBuilder &lane, Location loc, ValueRange inputs) {
        linalg::YieldOp::create(lane, loc, inputs.front());
      });
  Value result = view.getResult(0);
  if (!plan.pointwise.empty()) {
    auto consumer = linalg::GenericOp::create(
        builder, loc, TypeRange{plan.outputType}, result, empty(),
        ArrayRef<AffineMap>{natural, natural}, parallel,
        [&](OpBuilder &lane, Location loc, ValueRange inputs) {
          IRMapping values;
          values.map(plan.transpose.getResult(), inputs.front());
          for (Value value : plan.pointwise) {
            if (auto constant = uniformF32(value)) {
              values.map(value, arith::ConstantOp::create(lane, loc, constant));
              continue;
            }
            Operation *original = value.getDefiningOp();
            OperationState scalar(loc, original->getName());
            scalar.addTypes(lane.getF32Type());
            scalar.addAttributes(original->getAttrs());
            for (Value operand : original->getOperands())
              scalar.addOperands(values.lookup(operand));
            values.map(value, lane.create(scalar)->getResult(0));
          }
          linalg::YieldOp::create(lane, loc,
                                  values.lookup(plan.store.getValue()));
        });
    result = consumer.getResult(0);
  }
  func::ReturnOp::create(builder, loc, result);
  return function;
}

} // namespace

void registerTensorViewDialects(DialectRegistry &registry) {
  registry.insert<func::FuncDialect, linalg::LinalgDialect,
                  tensor::TensorDialect>();
}

LogicalResult lowerTritonTensorView(triton::FuncOp source,
                                    ArrayRef<int64_t> bufferSizes,
                                    ArrayRef<int64_t> grid) {
  FailureOr<View> plan = planView(source, bufferSizes, grid);
  if (failed(plan))
    return failure();
  auto function = buildTensorPlan(source, *plan);
  if (failed(lowerLinalgGather(function, source.getName(), true)))
    return failure();
  function.erase();
  source.erase();
  return success();
}

} // namespace vrc
