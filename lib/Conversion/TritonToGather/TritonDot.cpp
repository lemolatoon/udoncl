#include "TritonDot.h"
#include "TritonTensorView.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include <array>
#include <limits>

using namespace mlir;

namespace vrc {
namespace {

struct TileOffset {
  int64_t base;
  int64_t row;
  int64_t column;

  bool isUniform() const { return row == 0 && column == 0; }
  TileOffset add(TileOffset other) const {
    return {base + other.base, row + other.row, column + other.column};
  }
  TileOffset scale(int64_t factor) const {
    return {base * factor, row * factor, column * factor};
  }
  int64_t last(ArrayRef<int64_t> shape) const {
    return base + (shape.empty() ? 0 : row * (shape[0] - 1)) +
           (shape.size() < 2 ? 0 : column * (shape[1] - 1));
  }
  bool fitsI32(ArrayRef<int64_t> shape) const {
    constexpr int64_t max = std::numeric_limits<int32_t>::max();
    return base >= 0 && row >= 0 && column >= 0 && base <= max && row <= max &&
           column <= max && last(shape) <= max;
  }
};

ArrayRef<int64_t> rankedShape(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  return tensor ? tensor.getShape() : ArrayRef<int64_t>();
}

bool supportedShape(ArrayRef<int64_t> shape) {
  return shape.size() <= 2 && llvm::all_of(shape, [](int64_t extent) {
           return extent > 0 && extent <= vrcgpu::gatherSurfaceExtent;
         });
}

TileOffset expandOffset(TileOffset offset, int32_t axis) {
  return axis == 0 ? TileOffset{offset.base, 0, offset.row}
                   : TileOffset{offset.base, offset.row, 0};
}

TileOffset broadcastOffset(TileOffset offset, ArrayRef<int64_t> shape) {
  if (!shape.empty() && shape[0] == 1)
    offset.row = 0;
  if (shape.size() == 2 && shape[1] == 1)
    offset.column = 0;
  return offset;
}

struct OffsetCache {
  OffsetCache(ArrayRef<int64_t> grid, std::array<int64_t, 3> program,
              Value induction = {}, int64_t iteration = 0)
      : grid(grid), program(program), induction(induction),
        iteration(iteration) {}

  ArrayRef<int64_t> grid;
  std::array<int64_t, 3> program;
  Value induction;
  int64_t iteration;
  llvm::DenseMap<Value, std::optional<TileOffset>> values;
};

std::optional<TileOffset> matchOffset(Value value, OffsetCache &cache);

std::optional<TileOffset> analyzeOffset(Value value, OffsetCache &cache) {
  auto shape = rankedShape(value);
  if (!supportedShape(shape))
    return std::nullopt;

  if (value == cache.induction)
    return TileOffset{cache.iteration, 0, 0};
  if (auto id = value.getDefiningOp<triton::GetProgramIdOp>())
    return TileOffset{cache.program[static_cast<unsigned>(id.getAxis())], 0, 0};
  if (auto count = value.getDefiningOp<triton::GetNumProgramsOp>())
    return TileOffset{cache.grid[static_cast<unsigned>(count.getAxis())], 0, 0};

  Attribute attribute;
  if (matchPattern(value, m_Constant(&attribute))) {
    if (auto splat = dyn_cast<SplatElementsAttr>(attribute))
      attribute = splat.getSplatValue<Attribute>();
    auto integer = dyn_cast<IntegerAttr>(attribute);
    if (integer && integer.getType().isInteger(32) && integer.getInt() >= 0)
      return TileOffset{integer.getInt(), 0, 0};
    return std::nullopt;
  }
  if (auto range = value.getDefiningOp<triton::MakeRangeOp>()) {
    TileOffset offset{range.getStart(), 1, 0};
    if (offset.fitsI32(shape))
      return offset;
    return std::nullopt;
  }
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return matchOffset(splat.getSrc(), cache);
  if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>()) {
    auto offset = matchOffset(expand.getSrc(), cache);
    if (offset)
      return expandOffset(*offset, expand.getAxis());
    return std::nullopt;
  }
  if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>()) {
    auto offset = matchOffset(broadcast.getSrc(), cache);
    if (offset)
      return broadcastOffset(*offset, rankedShape(broadcast.getSrc()));
    return std::nullopt;
  }
  auto *operation = value.getDefiningOp();
  if (!operation ||
      !isa<arith::AddIOp, arith::MulIOp, arith::SubIOp, arith::DivUIOp,
           arith::DivSIOp, arith::RemUIOp, arith::RemSIOp, arith::MinUIOp,
           arith::MinSIOp, arith::MaxUIOp, arith::MaxSIOp>(operation))
    return std::nullopt;
  auto left = matchOffset(operation->getOperand(0), cache);
  auto right = matchOffset(operation->getOperand(1), cache);
  if (!left || !right)
    return std::nullopt;

  TileOffset offset;
  if (isa<arith::AddIOp>(operation)) {
    offset = left->add(*right);
  } else if (isa<arith::MulIOp>(operation)) {
    if (right->isUniform())
      offset = left->scale(right->base);
    else if (left->isUniform())
      offset = right->scale(left->base);
    else
      return std::nullopt;
  } else if (left->isUniform() && right->isUniform()) {
    int64_t a = left->base, b = right->base;
    if (isa<arith::DivUIOp, arith::DivSIOp, arith::RemUIOp, arith::RemSIOp>(
            operation) &&
        b == 0)
      return std::nullopt;
    if (isa<arith::DivUIOp, arith::DivSIOp>(operation))
      offset = {a / b, 0, 0};
    else if (isa<arith::RemUIOp, arith::RemSIOp>(operation))
      offset = {a % b, 0, 0};
    else if (isa<arith::MinUIOp, arith::MinSIOp>(operation))
      offset = {std::min(a, b), 0, 0};
    else if (isa<arith::MaxUIOp, arith::MaxSIOp>(operation))
      offset = {std::max(a, b), 0, 0};
    else
      offset = {a - b, 0, 0};
  } else {
    return std::nullopt;
  }
  if (offset.fitsI32(shape))
    return offset;
  return std::nullopt;
}

std::optional<TileOffset> matchOffset(Value value, OffsetCache &cache) {
  if (auto existing = cache.values.find(value); existing != cache.values.end())
    return existing->second;
  auto result = analyzeOffset(value, cache);
  cache.values.try_emplace(value, result);
  return result;
}

struct TilePointer {
  BlockArgument buffer;
  TileOffset offset;
};

std::optional<TilePointer> matchPointer(Value value, OffsetCache &cache) {
  if (auto argument = dyn_cast<BlockArgument>(value))
    return TilePointer{argument, {0, 0, 0}};
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return matchPointer(splat.getSrc(), cache);
  if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>()) {
    auto pointer = matchPointer(broadcast.getSrc(), cache);
    if (pointer)
      pointer->offset =
          broadcastOffset(pointer->offset, rankedShape(broadcast.getSrc()));
    return pointer;
  }
  if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>()) {
    auto pointer = matchPointer(expand.getSrc(), cache);
    if (pointer)
      pointer->offset = expandOffset(pointer->offset, expand.getAxis());
    return pointer;
  }
  auto add = value.getDefiningOp<triton::AddPtrOp>();
  if (!add)
    return std::nullopt;
  auto pointer = matchPointer(add.getPtr(), cache);
  auto offset = matchOffset(add.getOffset(), cache);
  auto shape = rankedShape(value);
  if (!pointer || !offset || !supportedShape(shape))
    return std::nullopt;
  pointer->offset = pointer->offset.add(*offset);
  if (pointer->offset.fitsI32(shape))
    return pointer;
  return std::nullopt;
}

bool isF32Tile(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  return tensor && tensor.getRank() == 2 && !tensor.getEncoding() &&
         tensor.getElementType().isF32() && supportedShape(tensor.getShape());
}

struct DotPlan {
  std::array<TilePointer, 3> inputs;
  FloatAttr constantAccumulator;
  int64_t rows;
  int64_t columns;
  int64_t inner;
  int64_t paddedInner;
};

struct DotBody {
  triton::DotOp dot;
  Value initial;
  scf::ForOp loop;
  int64_t blocks;
};

FailureOr<DotBody> matchDotBody(triton::StoreOp store, ArrayRef<int64_t> grid) {
  if (auto dot = store.getValue().getDefiningOp<triton::DotOp>())
    return DotBody{dot, dot.getC(), {}, 1};
  auto loop = store.getValue().getDefiningOp<scf::ForOp>();
  if (!loop || loop.getNumResults() != 1 || loop.getInitArgs().size() != 1 ||
      !loop.getInductionVar().getType().isInteger(32))
    return store.emitError(
        "dot requires a stored contraction or a counted i32 accumulator loop");
  auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
  auto dot = yield && yield.getNumOperands() == 1
                 ? yield.getOperand(0).getDefiningOp<triton::DotOp>()
                 : triton::DotOp();
  if (!dot || dot->getBlock() != loop.getBody() ||
      dot.getC() != loop.getRegionIterArgs().front())
    return loop.emitError(
        "dot loop must yield the contraction of its carried accumulator");
  OffsetCache cache(grid, {0, 0, 0});
  auto lower = matchOffset(loop.getLowerBound(), cache);
  auto upper = matchOffset(loop.getUpperBound(), cache);
  auto step = matchOffset(loop.getStep(), cache);
  if (!matchPattern(loop.getLowerBound(), m_Constant()) ||
      !matchPattern(loop.getUpperBound(), m_Constant()) ||
      !matchPattern(loop.getStep(), m_Constant()) || !lower || !upper ||
      !step || lower->base != 0 || upper->base <= 0 || step->base != 1)
    return loop.emitError("dot loop needs a positive constant trip count with "
                          "start 0 and step 1");
  return DotBody{dot, loop.getInitArgs().front(), loop, upper->base};
}

FloatAttr uniformAccumulator(Value value) {
  if (!value)
    return {};
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr)))
    return {};
  if (auto splat = dyn_cast<SplatElementsAttr>(attr))
    attr = splat.getSplatValue<Attribute>();
  return dyn_cast<FloatAttr>(attr);
}

using MaskBounds = std::array<int64_t, 2>;
constexpr int64_t unbounded = std::numeric_limits<int32_t>::max();

std::optional<MaskBounds> matchMask(Value value, OffsetCache &cache) {
  if (!value)
    return MaskBounds{unbounded, unbounded};
  Attribute attr;
  if (matchPattern(value, m_Constant(&attr))) {
    if (auto splat = dyn_cast<SplatElementsAttr>(attr))
      attr = splat.getSplatValue<Attribute>();
    if (auto integer = dyn_cast<IntegerAttr>(attr);
        integer && integer.getType().isInteger(1))
      return integer.getValue().isZero() ? MaskBounds{0, 0}
                                         : MaskBounds{unbounded, unbounded};
    return std::nullopt;
  }
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return matchMask(splat.getSrc(), cache);
  if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>()) {
    auto bound = matchMask(expand.getSrc(), cache);
    if (!bound || (*bound)[0] == 0 || (*bound)[1] == 0)
      return bound;
    return expand.getAxis() == 0 ? MaskBounds{unbounded, (*bound)[0]}
                                 : MaskBounds{(*bound)[0], unbounded};
  }
  if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>()) {
    auto bound = matchMask(broadcast.getSrc(), cache);
    if (!bound || (*bound)[0] == 0 || (*bound)[1] == 0)
      return bound;
    for (auto [axis, extent] :
         llvm::enumerate(rankedShape(broadcast.getSrc()))) {
      if (extent == 1 && axis < 2)
        (*bound)[axis] = unbounded;
    }
    return bound;
  }
  if (auto both = value.getDefiningOp<arith::AndIOp>()) {
    auto left = matchMask(both.getLhs(), cache);
    auto right = matchMask(both.getRhs(), cache);
    if (left && right)
      return MaskBounds{std::min((*left)[0], (*right)[0]),
                        std::min((*left)[1], (*right)[1])};
    return std::nullopt;
  }
  auto compare = value.getDefiningOp<arith::CmpIOp>();
  if (!compare || (compare.getPredicate() != arith::CmpIPredicate::slt &&
                   compare.getPredicate() != arith::CmpIPredicate::ult))
    return std::nullopt;
  auto index = matchOffset(compare.getLhs(), cache);
  auto limit = matchOffset(compare.getRhs(), cache);
  if (!index || !limit || !limit->isUniform())
    return std::nullopt;
  int64_t count = std::max<int64_t>(0, limit->base - index->base);
  if (index->isUniform())
    return count == 0 ? MaskBounds{0, 0} : MaskBounds{unbounded, unbounded};
  if (index->row == 1 && index->column == 0)
    return MaskBounds{count, unbounded};
  if (index->row == 0 && index->column == 1)
    return MaskBounds{unbounded, count};
  return std::nullopt;
}

std::optional<MaskBounds> activeShape(Value mask, ArrayRef<int64_t> shape,
                                      OffsetCache &cache) {
  auto bounds = matchMask(mask, cache);
  if (!bounds)
    return std::nullopt;
  return MaskBounds{std::min((*bounds)[0], shape[0]),
                    std::min((*bounds)[1], shape[1])};
}

bool hasPositiveZeroFallback(triton::LoadOp load) {
  auto constant = uniformAccumulator(load.getOther());
  return constant && constant.getValue().isZero() &&
         !constant.getValue().isNegative();
}

LogicalResult proveTiles(DotPlan &plan, DotBody contraction,
                         triton::StoreOp store, ArrayRef<triton::LoadOp> loads,
                         Block &body, ArrayRef<int64_t> capacities,
                         ArrayRef<int64_t> grid, ArrayRef<int64_t> outShape) {
  const int64_t tileRows = outShape[0], tileColumns = outShape[1];
  const int64_t gridRows = llvm::divideCeil(plan.rows, tileRows);
  const int64_t gridColumns = llvm::divideCeil(plan.columns, tileColumns);
  const int64_t programs = grid[0] * grid[1];
  if (programs != gridRows * gridColumns)
    return store.emitError(
        "dot program-grid does not cover exactly the output tiles");

  const int64_t tileInner = plan.paddedInner / contraction.blocks;
  Value induction =
      contraction.loop ? contraction.loop.getInductionVar() : Value();
  // Interpret the scalar program and K-block coordinates. The affine maps
  // and rectangular masks then prove the entire tile at each launch point.
  llvm::SmallBitVector visited(gridRows * gridColumns);
  for (int64_t program = 0; program < programs; ++program) {
    std::array<int64_t, 3> coordinate{program % grid[0], program / grid[0], 0};
    OffsetCache offsets(grid, coordinate);
    auto output = matchPointer(store.getPtr(), offsets);
    if (!output ||
        output->buffer != body.getArgument(body.getNumArguments() - 1) ||
        (tileRows > 1 && output->offset.row != plan.columns) ||
        (tileColumns > 1 && output->offset.column != 1))
      return store.emitError(
          "dot requires a dense row-major store into the last buffer");
    int64_t row = output->offset.base / plan.columns;
    int64_t col = output->offset.base % plan.columns;
    if (row >= plan.rows || row % tileRows != 0 || col % tileColumns != 0)
      return store.emitError(
          "dot program-grid must map each program to an aligned output tile");
    int64_t tile = (row / tileRows) * gridColumns + (col / tileColumns);
    if (visited.test(tile))
      return store.emitError(
          "dot program-grid writes an output tile more than once");
    visited.set(tile);
    MaskBounds written{std::min(plan.rows - row, tileRows),
                       std::min(plan.columns - col, tileColumns)};
    if (activeShape(store.getMask(), outShape, offsets) != written)
      return store.emitError(
          "dot store mask must cover exactly the active output lanes");

    for (int64_t block = 0; block < contraction.blocks; ++block) {
      OffsetCache inputs(grid, coordinate, induction, block);
      const int64_t firstInner = block * tileInner;
      const bool lastBlock = block + 1 == contraction.blocks;
      std::array<MaskBounds, 3> masks{};
      for (auto [index, listed] : llvm::enumerate(loads)) {
        triton::LoadOp load = listed;
        auto active = activeShape(load.getMask(), rankedShape(load), inputs);
        if (!active)
          return load.emitError(
              "dot load mask must describe rectangular tile bounds");
        masks[index] = *active;
      }
      int64_t inner = masks[0][1];
      if (inner == 0 || masks[0][0] < written[0] || masks[1][0] != inner ||
          masks[1][1] < written[1] ||
          (loads.size() == 3 &&
           (masks[2][0] < written[0] || masks[2][1] < written[1])))
        return store.emitError("dot operand masks must cover every active "
                               "output and the same inner lanes");
      if (!lastBlock && inner != tileInner)
        return store.emitError(
            "dot only permits a partial inner tile in the last loop iteration");
      if (lastBlock) {
        if (plan.inner != 0 && plan.inner != firstInner + inner)
          return store.emitError(
              "dot programs must share the same inner dimension");
        plan.inner = firstInner + inner;
      }
      const MaskBounds origins[3]{
          {row, firstInner}, {firstInner, col}, {row, col}};
      for (auto [index, listed] : llvm::enumerate(loads)) {
        triton::LoadOp load = listed;
        auto pointer = matchPointer(load.getPtr(), inputs);
        if (!pointer || pointer->buffer != body.getArgument(index))
          return load.emitError(
              "dot matrix requires affine addressing into its input buffer");
        auto [activeRows, activeColumns] = masks[index];
        if (activeRows == 0 || activeColumns == 0 ||
            pointer->offset.last({activeRows, activeColumns}) >=
                capacities[index])
          return load.emitError(
              "dot matrix view exceeds its input buffer capacity");
        auto [originRow, originColumn] = origins[index];
        auto &offset = pointer->offset;
        offset.base -= originRow * offset.row + originColumn * offset.column;
        auto &prior = plan.inputs[index];
        if ((program != 0 || block != 0) &&
            (offset.base != prior.offset.base ||
             offset.row != prior.offset.row ||
             offset.column != prior.offset.column))
          return load.emitError("dot programs and inner blocks must address "
                                "one consistent matrix view");
        prior = *pointer;
      }
    }
  }

  const std::array<MaskBounds, 3> shapes{{{plan.rows, plan.inner},
                                          {plan.inner, plan.columns},
                                          {plan.rows, plan.columns}}};
  for (auto [index, listed] : llvm::enumerate(loads)) {
    triton::LoadOp load = listed;
    auto offset = plan.inputs[index].offset;
    auto shape = shapes[index];
    if (!offset.fitsI32(shape) || offset.last(shape) >= capacities[index] ||
        (shape[0] > 1 && offset.row == 0) ||
        (shape[1] > 1 && offset.column == 0))
      return load.emitError(
          "dot matrix view exceeds its input buffer capacity");
  }
  return success();
}

FailureOr<DotPlan> planDot(triton::FuncOp source, ArrayRef<int64_t> capacities,
                           ArrayRef<int64_t> grid) {
  const unsigned argumentCount = source.getNumArguments();
  if (!source.isPublic() || !source.getBody().hasOneBlock() ||
      source.getFunctionType().getNumResults() != 0 ||
      (argumentCount != 3 && argumentCount != 4))
    return source.emitError(
        "dot requires two matrix input buffers, an optional "
        "accumulator input, and one output buffer");
  if (grid.size() != 3 || grid[2] != 1 || grid[0] <= 0 || grid[1] <= 0 ||
      grid[0] > vrcgpu::gatherSurfaceExtent ||
      grid[1] > vrcgpu::gatherSurfaceExtent ||
      grid[0] * grid[1] > vrcgpu::gatherSurfaceExtent)
    return source.emitError(
        "dot program-grid must be a bounded one- or two-dimensional grid");
  for (Type type : source.getArgumentTypes()) {
    auto pointer = dyn_cast<triton::PointerType>(type);
    if (!pointer || pointer.getAddressSpace() != triton::PtrAddrSpace::Global ||
        !pointer.getPointeeType().isF32())
      return source.emitError("dot arguments must be global FP32 buffers");
  }
  if (capacities.size() != argumentCount ||
      !llvm::all_of(capacities, [](int64_t capacity) {
        return capacity > 0 && capacity <= vrcgpu::gatherMaxWords;
      }))
    return source.emitError("dot requires valid capacities for its buffers");

  Block &body = source.getBody().front();
  auto stores = body.getOps<triton::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return source.emitError("dot requires one output store");
  triton::StoreOp store = *stores.begin();
  auto contraction = matchDotBody(store, grid);
  if (failed(contraction))
    return failure();
  triton::DotOp dot = contraction->dot;
  if (dot.getInputPrecision() != triton::InputPrecision::IEEE ||
      dot.getMaxNumImpreciseAcc() != 0)
    return dot.emitError(
        "dot requires input_precision=\"ieee\" and precise accumulation");
  if (!llvm::all_of(dot->getOperands(), isF32Tile) ||
      !isF32Tile(dot.getResult()))
    return dot.emitError("dot requires static rank-two FP32 tiles");
  FloatAttr constant = uniformAccumulator(contraction->initial);
  if (static_cast<bool>(constant) != (argumentCount == 3))
    return dot.emitError(
        "dot accumulator needs a matrix input or a uniform FP32 constant");

  auto outShape = rankedShape(dot.getResult());
  OffsetCache first(grid, {0, 0, 0});
  auto firstOutput = matchPointer(store.getPtr(), first);
  int64_t columns = firstOutput ? firstOutput->offset.row : 0;
  if (outShape[0] == 1 && grid[0] * grid[1] == 1)
    columns = outShape[1];
  const int64_t words = capacities.back();
  if (columns == 0 || words % columns != 0 ||
      words > vrcgpu::gatherSurfaceExtent)
    return store.emitError(
        "dot requires a dense row-major store into the last buffer");

  int64_t paddedInner = rankedShape(dot.getA())[1] * contraction->blocks;
  if (paddedInner > vrcgpu::gatherMaxTripCount)
    return dot.emitError(
        "dot inner iteration count exceeds the gather loop limit");
  DotPlan plan{{}, constant, words / columns, columns, 0, paddedInner};
  SmallVector<triton::LoadOp, 3> loads;
  const Value operands[]{dot.getA(), dot.getB(), contraction->initial};
  for (auto [index, operand] : llvm::enumerate(
           ArrayRef<Value>(operands).take_front(argumentCount - 1))) {
    auto load = operand.getDefiningOp<triton::LoadOp>();
    if (!load || load.getIsVolatile())
      return dot.emitError("dot needs nonvolatile matrix loads");
    if (index != 2 && load.getMask() && !hasPositiveZeroFallback(load))
      return load.emitError(
          "dot masked operands require a positive FP32 zero fallback");
    loads.push_back(load);
  }

  auto checkBlock = [&](Block &operations) -> LogicalResult {
    for (Operation &operation : operations) {
      if (&operation == store || &operation == dot ||
          (contraction->loop && &operation == contraction->loop) ||
          llvm::any_of(
              loads, [&](triton::LoadOp load) { return load == &operation; }) ||
          isa<triton::ReturnOp, scf::YieldOp>(operation))
        continue;
      if (operation.getNumRegions() || !isMemoryEffectFree(&operation))
        return operation.emitError("unsupported operation in dot kernel");
    }
    return success();
  };
  if (failed(checkBlock(body)) ||
      (contraction->loop && failed(checkBlock(*contraction->loop.getBody()))) ||
      failed(proveTiles(plan, *contraction, store, loads, body, capacities,
                        grid, outShape)))
    return failure();
  return plan;
}

memref::ReinterpretCastOp createView(OpBuilder &builder, Location loc,
                                     Value buffer, ArrayRef<int64_t> shape,
                                     TileOffset offset) {
  const int64_t strides[]{std::max<int64_t>(1, offset.row),
                          std::max<int64_t>(1, offset.column)};
  auto layout =
      StridedLayoutAttr::get(builder.getContext(), offset.base, strides);
  auto type = MemRefType::get(shape, builder.getF32Type(), layout);
  return memref::ReinterpretCastOp::create(builder, loc, type, buffer,
                                           offset.base, shape, strides);
}

vector::TransferWriteOp
buildVectorDot(OpBuilder &builder, gpu::GPUFuncOp kernel, const DotPlan &plan) {
  Location loc = kernel.getLoc();
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value padding = arith::ConstantFloatOp::create(
      builder, loc, builder.getF32Type(), APFloat(0.0f));
  const bool inBounds[]{true, true};
  auto read = [&](TilePointer input, ArrayRef<int64_t> shape,
                  ArrayRef<int64_t> tile) -> Value {
    auto view = createView(builder, loc,
                           kernel.getArgument(input.buffer.getArgNumber()),
                           shape, input.offset);
    const bool readBounds[]{shape[0] == tile[0], shape[1] == tile[1]};
    return vector::TransferReadOp::create(
        builder, loc, VectorType::get(tile, builder.getF32Type()), view,
        ValueRange{zero, zero}, std::optional<Value>(padding),
        ArrayRef<bool>(readBounds));
  };
  Value lhs = read(plan.inputs[0], {plan.rows, plan.inner},
                   {plan.rows, plan.paddedInner});
  Value rhs = read(plan.inputs[1], {plan.inner, plan.columns},
                   {plan.paddedInner, plan.columns});
  Value accumulator;
  if (plan.constantAccumulator) {
    auto type =
        VectorType::get({plan.rows, plan.columns}, builder.getF32Type());
    auto dense = DenseElementsAttr::get(type, plan.constantAccumulator);
    accumulator = arith::ConstantOp::create(builder, loc, type, dense);
  } else {
    accumulator = read(plan.inputs[2], {plan.rows, plan.columns},
                       {plan.rows, plan.columns});
  }
  AffineExpr m, n, k;
  bindDims(builder.getContext(), m, n, k);
  const AffineExpr lhsMap[]{m, k}, rhsMap[]{k, n}, resultMap[]{m, n};
  auto contract = vector::ContractionOp::create(
      builder, loc, lhs, rhs, accumulator,
      ArrayRef<ArrayRef<AffineExpr>>{lhsMap, rhsMap, resultMap},
      {vector::IteratorType::parallel, vector::IteratorType::parallel,
       vector::IteratorType::reduction});
  auto view =
      createView(builder, loc, kernel.getArgument(kernel.getNumArguments() - 1),
                 {plan.rows, plan.columns}, {0, plan.columns, 1});
  auto write = vector::TransferWriteOp::create(builder, loc, contract, view,
                                               ValueRange{zero, zero},
                                               ArrayRef<bool>(inBounds));
  gpu::ReturnOp::create(builder, loc);
  return write;
}

void scalarizeDot(OpBuilder &builder, vector::TransferWriteOp write) {
  auto contract = write.getVector().getDefiningOp<vector::ContractionOp>();
  auto output = write.getBase().getDefiningOp<memref::ReinterpretCastOp>();
  Location loc = contract.getLoc();
  SmallVector<vector::TransferReadOp, 3> reads;
  SmallVector<memref::ReinterpretCastOp, 3> inputs;
  for (Value value : contract->getOperands()) {
    auto read = value.getDefiningOp<vector::TransferReadOp>();
    if (!read)
      continue;
    reads.push_back(read);
    inputs.push_back(read.getBase().getDefiningOp<memref::ReinterpretCastOp>());
  }

  builder.setInsertionPoint(write);
  auto index = [&](OpBuilder &nested, int64_t value) -> Value {
    return arith::ConstantIndexOp::create(nested, loc, value);
  };
  auto baseAddress = [&](memref::ReinterpretCastOp view, Value coordinate,
                         unsigned axis) -> Value {
    Value scaled =
        arith::MulIOp::create(builder, loc, coordinate,
                              index(builder, view.getStaticStrides()[axis]));
    return arith::AddIOp::create(builder, loc, scaled,
                                 index(builder, view.getStaticOffsets()[0]));
  };
  auto scalarLoad = [&](OpBuilder &nested, memref::ReinterpretCastOp view,
                        Value base, Value coordinate, unsigned axis) -> Value {
    Value scaled = arith::MulIOp::create(
        nested, loc, coordinate, index(nested, view.getStaticStrides()[axis]));
    Value offset = arith::AddIOp::create(nested, loc, base, scaled);
    return memref::LoadOp::create(nested, loc, view.getSource(), offset);
  };
  Value linear = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value columns = index(builder, output.getStaticSizes()[1]);
  Value row = arith::DivUIOp::create(builder, loc, linear, columns);
  Value column = arith::RemUIOp::create(builder, loc, linear, columns);
  // These addresses depend only on the output fragment and stay out of the K
  // loop. Adjacent output columns reuse the same A row and address its texels
  // in the same order.
  Value lhsBase = baseAddress(inputs[0], row, 0);
  Value rhsBase = baseAddress(inputs[1], column, 1);
  Value accumulator;
  auto constant = contract.getAcc().getDefiningOp<arith::ConstantOp>();
  if (constant) {
    auto dense = cast<SplatElementsAttr>(constant.getValue());
    accumulator = arith::ConstantOp::create(builder, loc,
                                            dense.getSplatValue<FloatAttr>());
  } else {
    accumulator = scalarLoad(builder, inputs[2], baseAddress(inputs[2], row, 0),
                             column, 1);
  }
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  Value one = arith::ConstantIntOp::create(builder, loc, 1, 32);
  int64_t logicalInner = inputs[0].getStaticSizes()[1];
  int64_t paddedInner = reads[0].getVectorType().getDimSize(1);
  Value inner = arith::ConstantIntOp::create(builder, loc, paddedInner, 32);
  Value activeInner;
  if (paddedInner != logicalInner)
    activeInner = arith::ConstantIntOp::create(builder, loc, logicalInner, 32);
  auto loop = scf::WhileOp::create(
      builder, loc, TypeRange{zero.getType(), accumulator.getType()},
      ValueRange{zero, accumulator},
      [&](OpBuilder &nested, Location, ValueRange args) {
        Value cont = arith::CmpIOp::create(
            nested, loc, arith::CmpIPredicate::slt, args[0], inner);
        scf::ConditionOp::create(nested, loc, cont, args);
      },
      [&](OpBuilder &nested, Location, ValueRange args) {
        auto multiply = [&]() -> Value {
          Value k = arith::IndexCastOp::create(nested, loc,
                                               nested.getIndexType(), args[0]);
          Value lhs = scalarLoad(nested, inputs[0], lhsBase, k, 1);
          Value rhs = scalarLoad(nested, inputs[1], rhsBase, k, 0);
          return arith::MulFOp::create(nested, loc, lhs, rhs);
        };
        Value product;
        if (activeInner) {
          Value inBounds = arith::CmpIOp::create(
              nested, loc, arith::CmpIPredicate::slt, args[0], activeInner);
          auto branch = scf::IfOp::create(
              nested, loc, TypeRange{accumulator.getType()}, inBounds, true);
          OpBuilder::InsertionGuard guard(nested);
          nested.setInsertionPointToStart(branch.thenBlock());
          scf::YieldOp::create(nested, loc, multiply());
          nested.setInsertionPointToStart(branch.elseBlock());
          // Both inactive operands are positive zero. Keep the source addition
          // for each padded lane, including its effect on signed zero.
          scf::YieldOp::create(nested, loc, reads[0].getPadding());
          product = branch.getResult(0);
        } else {
          product = multiply();
        }
        Value sum = arith::AddFOp::create(nested, loc, args[1], product);
        Value next = arith::AddIOp::create(nested, loc, args[0], one);
        scf::YieldOp::create(nested, loc, ValueRange{next, sum});
      });
  memref::StoreOp::create(builder, loc, loop.getResult(1), output.getSource(),
                          linear);
  write.erase();
  contract.erase();
  if (constant)
    constant.erase();
  for (auto read : reads)
    read.erase();
  for (auto view : inputs)
    view.erase();
  output.erase();
}

} // namespace

bool isDenseTritonTilePointer(Value value, BlockArgument argument) {
  ArrayRef<int64_t> shape = rankedShape(value);
  if (shape.size() != 2 || !supportedShape(shape))
    return false;
  const std::array<int64_t, 3> grid{1, 1, 1};
  OffsetCache cache(grid, {0, 0, 0});
  auto pointer = matchPointer(value, cache);
  return pointer && pointer->buffer == argument && pointer->offset.base == 0 &&
         pointer->offset.row == shape[1] && pointer->offset.column == 1;
}

LogicalResult lowerTritonDot(triton::FuncOp source,
                             ArrayRef<int64_t> bufferSizes,
                             ArrayRef<int64_t> grid) {
  auto plan = planDot(source, bufferSizes, grid);
  if (failed(plan))
    return failure();

  OpBuilder builder(source);
  Location loc = source.getLoc();
  auto device = gpu::GPUModuleOp::create(builder, loc,
                                         (source.getName() + "_device").str());
  builder.setInsertionPointToStart(device.getBody());
  SmallVector<Type> arguments;
  for (int64_t words : bufferSizes)
    arguments.push_back(MemRefType::get({words}, builder.getF32Type()));
  auto kernel = gpu::GPUFuncOp::create(builder, loc, source.getName(),
                                       builder.getFunctionType(arguments, {}));
  kernel.setKernel(true);
  kernel.setKnownBlockSizeAttr(builder.getDenseI32ArrayAttr({1, 1, 1}));
  int32_t words = plan->rows * plan->columns;
  kernel.setKnownGridSizeAttr(builder.getDenseI32ArrayAttr({words, 1, 1}));
  kernel->setAttr(
      "vrc.triton_program_grid",
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(grid[0]),
                                    static_cast<int32_t>(grid[1]),
                                    static_cast<int32_t>(grid[2])}));
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(words));

  builder.setInsertionPointToStart(&kernel.getBody().front());
  auto result = buildVectorDot(builder, kernel, *plan);
  if (failed(verify(kernel)))
    return failure();
  scalarizeDot(builder, result);
  source.erase();
  return success();
}

} // namespace vrc
