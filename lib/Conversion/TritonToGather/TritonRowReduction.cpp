#include "TritonRowReduction.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

using namespace mlir;

namespace vrc {
namespace {

struct RowSumPlan {
  int64_t rows;
  int64_t tile;
  int64_t stride;
  int64_t columnCapacity;
  FloatAttr other;
  bool square;
};

bool isFloatBuffer(Type type) {
  auto pointer = dyn_cast<triton::PointerType>(type);
  return pointer && pointer.getAddressSpace() == triton::PtrAddrSpace::Global &&
         pointer.getPointeeType().isF32();
}

template <typename Attr> Attr constant(Value value) {
  if (!value)
    return {};
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr)))
    return {};
  if (auto splat = dyn_cast<SplatElementsAttr>(attr))
    attr = splat.getSplatValue<Attribute>();
  return dyn_cast<Attr>(attr);
}

IntegerAttr getStride(Value offset, Value row) {
  if (offset == row)
    return IntegerAttr::get(row.getType(), 1);
  auto product = offset.getDefiningOp<arith::MulIOp>();
  if (!product ||
      product.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return {};
  if (product.getLhs() == row)
    return constant<IntegerAttr>(product.getRhs());
  if (product.getRhs() == row)
    return constant<IntegerAttr>(product.getLhs());
  return {};
}

struct RowAddress {
  triton::MakeRangeOp lanes;
  IntegerAttr stride;
};

RowAddress matchRowAddress(Value address, Value input, Value row) {
  auto pointer = address.getDefiningOp<triton::AddPtrOp>();
  if (!pointer)
    return {};
  auto base = pointer.getPtr().getDefiningOp<triton::SplatOp>();
  if (!base)
    return {};

  Value offset = pointer.getOffset();
  if (base.getSrc() == input) {
    auto add = offset.getDefiningOp<arith::AddIOp>();
    if (!add || add.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return {};
    Value range = add.getRhs(), rowOffset = add.getLhs();
    if (!range.getDefiningOp<triton::MakeRangeOp>())
      std::swap(range, rowOffset);
    auto splat = rowOffset.getDefiningOp<triton::SplatOp>();
    if (!splat)
      return {};
    return {range.getDefiningOp<triton::MakeRangeOp>(),
            getStride(splat.getSrc(), row)};
  }

  auto rowPointer = base.getSrc().getDefiningOp<triton::AddPtrOp>();
  if (!rowPointer || rowPointer.getPtr() != input)
    return {};
  return {offset.getDefiningOp<triton::MakeRangeOp>(),
          getStride(rowPointer.getOffset(), row)};
}

FailureOr<RowSumPlan> planRowSum(triton::FuncOp source,
                                 ArrayRef<int64_t> bufferSizes,
                                 ArrayRef<int64_t> grid) {
  auto type = source.getFunctionType();
  const bool hasColumnCount = type.getNumInputs() == 3;
  if (!source.isPublic() || !source.getBody().hasOneBlock() ||
      type.getNumResults() != 0 ||
      (type.getNumInputs() != 2 && !hasColumnCount) ||
      !isFloatBuffer(type.getInput(0)) || !isFloatBuffer(type.getInput(1)) ||
      (hasColumnCount && !type.getInput(2).isInteger(32)))
    return source.emitError("row sum requires two FP32 buffers and an optional "
                            "i32 column count in a public kernel");
  if (bufferSizes.size() != 2 || bufferSizes[0] <= 0 ||
      bufferSizes[0] > vrcgpu::gatherMaxWords || bufferSizes[1] <= 0 ||
      bufferSizes[1] > vrcgpu::gatherSurfaceExtent)
    return source.emitError(
        "row sum requires valid input and output capacities");
  const int64_t rows = bufferSizes[1];
  if (grid.size() != 3 || grid[0] != rows || grid[1] != 1 || grid[2] != 1)
    return source.emitError("row sum program-grid must be [output rows, 1, 1]");

  Block &body = source.getBody().front();
  auto stores = body.getOps<triton::StoreOp>();
  if (!llvm::hasSingleElement(stores))
    return source.emitError("row sum requires one scalar output store");
  triton::StoreOp store = *stores.begin();
  auto output = store.getPtr().getDefiningOp<triton::AddPtrOp>();
  auto row = output ? output.getOffset().getDefiningOp<triton::GetProgramIdOp>()
                    : triton::GetProgramIdOp();
  if (store.getMask() || !row || row.getAxis() != triton::ProgramIDDim::X ||
      output.getPtr() != body.getArgument(1))
    return store.emitError("row sum must store to output + program_id(0)");

  auto reduction = store.getValue().getDefiningOp<triton::ReduceOp>();
  if (!reduction || reduction.getNumOperands() != 1 ||
      reduction.getNumResults() != 1 || reduction.getAxis() != 0 ||
      !store.getValue().getType().isF32())
    return store.emitError(
        "row sum requires a single FP32 reduction on axis 0");
  auto combiner =
      dyn_cast_or_null<arith::AddFOp>(reduction.getSingleCombiner());
  if (!combiner || combiner.getFastmath() != arith::FastMathFlags::none ||
      reduction.getCombineOp().front().getOperations().size() != 2)
    return reduction.emitError("row sum requires plain FP32 addition");

  Value values = reduction.getOperand(0);
  auto square = values.getDefiningOp<arith::MulFOp>();
  if (square) {
    if (square.getLhs() != square.getRhs() ||
        square.getFastmath() != arith::FastMathFlags::none)
      return square.emitError("row sum map only supports plain FP32 squaring");
    values = square.getLhs();
  }
  auto load = values.getDefiningOp<triton::LoadOp>();
  if (!load || load.getIsVolatile())
    return reduction.emitError("row sum requires a nonvolatile input load");
  auto tileType = dyn_cast<RankedTensorType>(load.getType());
  if (!tileType || tileType.getRank() != 1 || tileType.getEncoding() ||
      tileType.getDimSize(0) <= 0 ||
      tileType.getDimSize(0) > vrcgpu::gatherMaxWords)
    return load.emitError("row sum requires one static rank-one tile");
  const int64_t tile = tileType.getDimSize(0);

  auto [lanes, stride] =
      matchRowAddress(load.getPtr(), body.getArgument(0), row);
  if (!lanes || lanes.getStart() != 0 || lanes.getEnd() != tile)
    return load.emitError("row sum requires input + row * stride + lane");
  if (!stride || stride.getInt() <= 0 || stride.getInt() > bufferSizes[0])
    return load.emitError("row sum requires a positive static row stride");
  const int64_t remaining = bufferSizes[0] - (rows - 1) * stride.getInt();
  if (remaining <= 0)
    return load.emitError("input capacity does not cover every row");

  FloatAttr other;
  if (Value mask = load.getMask()) {
    auto compare = mask.getDefiningOp<arith::CmpIOp>();
    auto limit = compare ? compare.getRhs().getDefiningOp<triton::SplatOp>()
                         : triton::SplatOp();
    if (!hasColumnCount || !compare ||
        compare.getPredicate() != arith::CmpIPredicate::slt ||
        compare.getLhs() != lanes || !limit ||
        limit.getSrc() != body.getArgument(2))
      return load.emitError("row sum input mask must be lane < column count");
    other = constant<FloatAttr>(load.getOther());
    if (!other || !other.getType().isF32())
      return load.emitError(
          "row sum requires an explicit uniform FP32 fallback");
  } else if (hasColumnCount || tile > remaining) {
    return load.emitError(
        "unmasked row sum requires input capacity for every lane");
  }

  for (Operation &operation : body) {
    if (&operation != store && &operation != load && &operation != reduction &&
        !isa<triton::ReturnOp>(operation) &&
        (operation.getNumRegions() || !isMemoryEffectFree(&operation)))
      return operation.emitError("unsupported operation in row sum kernel");
  }
  return RowSumPlan{rows,
                    tile,
                    stride.getInt(),
                    std::min(tile, remaining),
                    other,
                    static_cast<bool>(square)};
}

// Vector IR keeps the contiguous access, lane map and combiner explicit.
vector::ReductionOp buildVectorRow(OpBuilder &builder, gpu::GPUFuncOp kernel,
                                   const RowSumPlan &plan) {
  Location loc = kernel.getLoc();
  Value row = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value stride = arith::ConstantIndexOp::create(builder, loc, plan.stride);
  Value base = arith::MulIOp::create(builder, loc, row, stride);
  auto tileType = VectorType::get({plan.tile}, builder.getF32Type());
  Value values;
  if (plan.other) {
    Value bound = arith::IndexCastOp::create(
        builder, loc, builder.getIndexType(), kernel.getArgument(2));
    auto maskType = VectorType::get({plan.tile}, builder.getI1Type());
    auto mask = vector::CreateMaskOp::create(builder, loc, maskType, bound);
    Value other = arith::ConstantOp::create(
        builder, loc, tileType, DenseElementsAttr::get(tileType, plan.other));
    values = vector::MaskedLoadOp::create(
        builder, loc, tileType, kernel.getArgument(0), base, mask, other);
  } else {
    values = vector::LoadOp::create(builder, loc, tileType,
                                    kernel.getArgument(0), base);
  }
  if (plan.square)
    values = arith::MulFOp::create(builder, loc, values, values);
  auto sum = vector::ReductionOp::create(builder, loc,
                                         vector::CombiningKind::ADD, values);
  memref::StoreOp::create(builder, loc, sum, kernel.getArgument(1), row);
  gpu::ReturnOp::create(builder, loc);
  return sum;
}

// Seed each nonempty fold with its first lane. This avoids an extra floating
// point addition and keeps the sign of an all-negative-zero interval.
Value foldSum(OpBuilder &builder, Location loc, Value end,
              llvm::function_ref<Value(OpBuilder &, Value)> contribution,
              Value initial = {}) {
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  APInt width;
  if (matchPattern(end, m_ConstantInt(&width)) && width == 1) {
    Value term = contribution(builder, zero);
    if (initial)
      return arith::AddFOp::create(builder, loc, initial, term);
    return term;
  }
  Value one = arith::ConstantIntOp::create(builder, loc, 1, 32);
  Value first = initial ? initial : contribution(builder, zero);
  auto loop = scf::WhileOp::create(
      builder, loc, TypeRange{one.getType(), first.getType()},
      ValueRange{initial ? zero : one, first},
      [&](OpBuilder &nested, Location, ValueRange args) {
        Value cont = arith::CmpIOp::create(
            nested, loc, arith::CmpIPredicate::slt, args[0], end);
        scf::ConditionOp::create(nested, loc, cont, args);
      },
      [&](OpBuilder &nested, Location, ValueRange args) {
        Value value = contribution(nested, args[0]);
        Value next = arith::AddIOp::create(nested, loc, args[0], one);
        Value sum = arith::AddFOp::create(nested, loc, args[1], value);
        scf::YieldOp::create(nested, loc, ValueRange{next, sum});
      });
  return loop.getResult(1);
}

// Keep every masked load inside its guard.
Value loadContribution(OpBuilder &builder, Location loc, Value buffer,
                       Value base, Value column, Value columnLimit,
                       Value inactive, bool square) {
  auto read = [&](OpBuilder &nested) -> Value {
    Value address = arith::AddIOp::create(nested, loc, base, column);
    return memref::LoadOp::create(nested, loc, buffer, address);
  };
  Value value;
  if (columnLimit) {
    Value active = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::slt, column, columnLimit);
    auto branch = scf::IfOp::create(builder, loc, TypeRange{inactive.getType()},
                                    active, true);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(branch.thenBlock());
    scf::YieldOp::create(builder, loc, read(builder));
    builder.setInsertionPointToStart(branch.elseBlock());
    scf::YieldOp::create(builder, loc, inactive);
    value = branch.getResult(0);
  } else {
    value = read(builder);
  }
  if (square)
    return arith::MulFOp::create(builder, loc, value, value);
  return value;
}

// Gather emits a scalar fragment per row.
void scalarizeVectorRow(OpBuilder &builder, vector::ReductionOp reduction) {
  Value values = reduction.getVector();
  auto square = values.getDefiningOp<arith::MulFOp>();
  if (square)
    values = square.getLhs();
  Operation *load = values.getDefiningOp();
  int64_t width = cast<VectorType>(values.getType()).getDimSize(0);
  Location loc = reduction.getLoc();
  builder.setInsertionPoint(load);
  Value buffer, base, columnLimit, inactive;
  vector::CreateMaskOp mask;
  arith::ConstantOp fallback;
  if (auto masked = dyn_cast<vector::MaskedLoadOp>(load)) {
    buffer = masked.getBase();
    base = masked.getIndices().front();
    mask = masked.getMask().getDefiningOp<vector::CreateMaskOp>();
    columnLimit = mask.getOperands().front();
    fallback = masked.getPassThru().getDefiningOp<arith::ConstantOp>();
    auto passthrough = cast<SplatElementsAttr>(fallback.getValue());
    inactive = arith::ConstantOp::create(
        builder, loc, passthrough.getSplatValue<FloatAttr>());
  } else {
    auto unmasked = cast<vector::LoadOp>(load);
    buffer = unmasked.getBase();
    base = unmasked.getIndices().front();
  }
  Value end = arith::ConstantIntOp::create(builder, loc, width, 32);
  auto contribution = [&](OpBuilder &nested, Value column) -> Value {
    Value lane =
        arith::IndexCastOp::create(nested, loc, nested.getIndexType(), column);
    return loadContribution(nested, loc, buffer, base, lane, columnLimit,
                            inactive, static_cast<bool>(square));
  };
  reduction.getResult().replaceAllUsesWith(
      foldSum(builder, loc, end, contribution));
  reduction.erase();
  if (square)
    square.erase();
  load->erase();
  if (mask) {
    fallback.erase();
    mask.erase();
  }
}

gpu::GPUFuncOp createRowKernel(OpBuilder &builder, Location loc, StringRef name,
                               ArrayRef<Type> arguments, int64_t width,
                               int64_t height, int64_t loads) {
  auto kernel = gpu::GPUFuncOp::create(builder, loc, name,
                                       builder.getFunctionType(arguments, {}));
  kernel.setKernel(true);
  kernel.setKnownBlockSizeAttr(builder.getDenseI32ArrayAttr({1, 1, 1}));
  kernel.setKnownGridSizeAttr(builder.getDenseI32ArrayAttr(
      {static_cast<int32_t>(width), static_cast<int32_t>(height), 1}));
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(width * height));
  kernel->setAttr(
      "vrc.fragment_cost",
      builder.getDictionaryAttr({
          builder.getNamedAttr("loads", builder.getI64IntegerAttr(loads)),
      }));
  return kernel;
}

void setColumnBound(OpBuilder &builder, gpu::GPUFuncOp kernel,
                    const RowSumPlan &plan) {
  if (!plan.other)
    return;
  auto bound = builder.getDictionaryAttr({
      builder.getNamedAttr("index", builder.getI32IntegerAttr(2)),
      builder.getNamedAttr("min", builder.getI32IntegerAttr(0)),
      builder.getNamedAttr("max",
                           builder.getI32IntegerAttr(plan.columnCapacity)),
  });
  kernel->setAttr("vrc.argument_bounds", builder.getArrayAttr({bound}));
}

struct SplitRowSum {
  int64_t length;
  int64_t count;
  int64_t bankSize;
};

FailureOr<SplitRowSum> planSplit(triton::FuncOp source, const RowSumPlan &plan,
                                 int64_t drawBudget, int64_t fragmentWeight) {
  int64_t length = vrcgpu::gatherSurfaceExtent;
  int64_t bankSize = vrcgpu::gatherSurfaceExtent;
  if (drawBudget) {
    // One row's share of a draw must cover the worst-case input loads and
    // the raster/output cost of each fragment.
    int64_t budgetPerRow = drawBudget / plan.rows;
    length = std::min(length, budgetPerRow - fragmentWeight);
    if (length < 1)
      return source.emitError("row sum cannot fit the draw budget");
    bankSize = std::min(bankSize, budgetPerRow / (length + fragmentWeight));
  }
  int64_t count = llvm::divideCeil(plan.tile, length);
  if (drawBudget && count > drawBudget / plan.rows - fragmentWeight)
    return source.emitError(
        "row sum cannot fit the draw budget for completion");
  if (count > vrcgpu::gatherMaxTripCount ||
      llvm::divideCeil(count, bankSize) >= kMaxOpenCLDispatchSequenceParts)
    return source.emitError(
        "row sum needs more partial draws than one launch can bind");
  return SplitRowSum{length, count, bankSize};
}

// Partial index p owns exactly [p*length, min(tile, (p+1)*length)).
gpu::GPUFuncOp buildPartialRowSum(triton::FuncOp source, const RowSumPlan &plan,
                                  ArrayRef<Type> arguments, StringRef name,
                                  int64_t length, int64_t first, int64_t size) {
  Location loc = source.getLoc();
  OpBuilder builder(source);
  Type scratch = MemRefType::get({plan.rows * size}, builder.getF32Type());
  auto device =
      gpu::GPUModuleOp::create(builder, loc, (name + "_device").str());
  builder.setInsertionPointToStart(device.getBody());
  SmallVector<Type> partialArguments(arguments);
  partialArguments[1] = scratch;
  bool inactiveBank = plan.other && first * length >= plan.columnCapacity;
  auto partial = createRowKernel(builder, loc, name, partialArguments,
                                 plan.rows, size, inactiveBank ? 0 : length);
  setColumnBound(builder, partial, plan);

  builder.setInsertionPointToStart(&partial.getBody().front());
  Value row = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value group = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::y);
  Value block = arith::ConstantIndexOp::create(builder, loc, length);
  Value firstColumn = arith::MulIOp::create(builder, loc, group, block);
  if (first) {
    Value offset = arith::ConstantIndexOp::create(builder, loc, first * length);
    firstColumn = arith::AddIOp::create(builder, loc, firstColumn, offset);
  }
  Value stride = arith::ConstantIndexOp::create(builder, loc, plan.stride);
  Value base = arith::MulIOp::create(builder, loc, row, stride);
  Value end = arith::ConstantIntOp::create(builder, loc, length, 32);
  if ((first + size) * length > plan.tile) {
    Value tile = arith::ConstantIndexOp::create(builder, loc, plan.tile);
    Value remaining = arith::SubIOp::create(builder, loc, tile, firstColumn);
    Value localEnd = arith::MinUIOp::create(builder, loc, block, remaining);
    end = arith::IndexCastOp::create(builder, loc, builder.getI32Type(),
                                     localEnd);
  }
  Value columnLimit, inactive;
  if (plan.other) {
    columnLimit = arith::IndexCastOp::create(
        builder, loc, builder.getIndexType(), partial.getArgument(2));
    inactive = arith::ConstantOp::create(builder, loc, plan.other);
  }
  auto contribution = [&](OpBuilder &nested, Value lane) -> Value {
    if (inactiveBank) {
      if (plan.square)
        return arith::MulFOp::create(nested, loc, inactive, inactive);
      return inactive;
    }
    Value local =
        arith::IndexCastOp::create(nested, loc, nested.getIndexType(), lane);
    Value column = arith::AddIOp::create(nested, loc, firstColumn, local);
    return loadContribution(nested, loc, partial.getArgument(0), base, column,
                            columnLimit, inactive, plan.square);
  };
  Value sum = foldSum(builder, loc, end, contribution);
  Value rows = arith::ConstantIndexOp::create(builder, loc, plan.rows);
  Value plane = arith::MulIOp::create(builder, loc, group, rows);
  Value output = arith::AddIOp::create(builder, loc, plane, row);
  memref::StoreOp::create(builder, loc, sum, partial.getArgument(1), output);
  gpu::ReturnOp::create(builder, loc);
  return partial;
}

LogicalResult lowerSplitRowSum(triton::FuncOp source, const RowSumPlan &plan,
                               ArrayRef<Type> arguments, int64_t drawBudget,
                               int64_t fragmentWeight) {
  FailureOr<SplitRowSum> split =
      planSplit(source, plan, drawBudget, fragmentWeight);
  if (failed(split))
    return failure();
  Location loc = source.getLoc();
  OpBuilder builder(source);
  SmallVector<Type> completeArguments;
  SmallVector<Attribute> partialSymbols;
  SmallVector<int64_t> bankSizes;
  std::string prefix = (source.getName() + "__udoncl_partial").str();
  for (int64_t first = 0; first < split->count; first += split->bankSize) {
    int64_t size = std::min(split->bankSize, split->count - first);
    std::string name = split->count <= split->bankSize
                           ? prefix
                           : prefix + "_" + std::to_string(bankSizes.size());
    auto partial = buildPartialRowSum(source, plan, arguments, name,
                                      split->length, first, size);
    completeArguments.push_back(partial.getArgument(1).getType());
    partialSymbols.push_back(FlatSymbolRefAttr::get(partial.getNameAttr()));
    bankSizes.push_back(size);
  }
  completeArguments.push_back(arguments[1]);
  auto device = gpu::GPUModuleOp::create(
      builder, loc, (source.getName() + "_complete_device").str());
  builder.setInsertionPointToStart(device.getBody());
  auto complete = createRowKernel(
      builder, loc, (source.getName() + "__udoncl_complete").str(),
      completeArguments, plan.rows, 1, split->count);
  complete->setAttr("vrc.triton_program_grid", complete.getKnownGridSizeAttr());
  builder.setInsertionPointToStart(&complete.getBody().front());
  Value row = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value rows = arith::ConstantIndexOp::create(builder, loc, plan.rows);
  Value sum;
  // Continue the same scalar fold across banks in increasing column order.
  for (auto [bank, size] : llvm::enumerate(bankSizes)) {
    Value end = arith::ConstantIntOp::create(builder, loc, size, 32);
    auto read = [&](OpBuilder &nested, Value part) -> Value {
      Value index =
          arith::IndexCastOp::create(nested, loc, nested.getIndexType(), part);
      Value plane = arith::MulIOp::create(nested, loc, index, rows);
      Value address = arith::AddIOp::create(nested, loc, plane, row);
      return memref::LoadOp::create(nested, loc, complete.getArgument(bank),
                                    address);
    };
    sum = foldSum(builder, loc, end, read, sum);
  }
  memref::StoreOp::create(builder, loc, sum,
                          complete.getArgument(bankSizes.size()), row);
  gpu::ReturnOp::create(builder, loc);

  auto module = source->getParentOfType<ModuleOp>();
  module->setAttr(
      "vrc.opencl_reduction_entry",
      builder.getDictionaryAttr({
          builder.getNamedAttr("name", source.getSymNameAttr()),
          builder.getNamedAttr(
              "signature",
              TypeAttr::get(builder.getFunctionType(arguments, {}))),
          builder.getNamedAttr("partials",
                               builder.getArrayAttr(partialSymbols)),
          builder.getNamedAttr("complete",
                               FlatSymbolRefAttr::get(complete.getNameAttr())),
      }));
  source.erase();
  return success();
}

} // namespace

LogicalResult lowerTritonRowReduction(triton::FuncOp source,
                                      ArrayRef<int64_t> bufferSizes,
                                      ArrayRef<int64_t> grid,
                                      int64_t drawBudget,
                                      int64_t fragmentWeight) {
  auto plan = planRowSum(source, bufferSizes, grid);
  if (failed(plan))
    return failure();

  OpBuilder builder(source);
  Location loc = source.getLoc();
  SmallVector<Type> arguments{
      MemRefType::get({bufferSizes[0]}, builder.getF32Type()),
      MemRefType::get({plan->rows}, builder.getF32Type())};
  if (plan->other)
    arguments.push_back(builder.getI32Type());
  if (drawBudget < 0 || fragmentWeight < 0)
    return source.emitError(
        "reduction draw budget and fragment weight must be nonnegative");
  if (plan->tile > vrcgpu::gatherSurfaceExtent ||
      (drawBudget && plan->tile > drawBudget / plan->rows - fragmentWeight))
    return lowerSplitRowSum(source, *plan, arguments, drawBudget,
                            fragmentWeight);

  auto device = gpu::GPUModuleOp::create(builder, loc,
                                         (source.getName() + "_device").str());
  builder.setInsertionPointToStart(device.getBody());
  auto kernel = createRowKernel(builder, loc, source.getName(), arguments,
                                plan->rows, 1, plan->tile);
  kernel->setAttr("vrc.triton_program_grid", kernel.getKnownGridSizeAttr());
  kernel->setAttr("vrc.triton_program_size",
                  builder.getI32IntegerAttr(plan->tile));
  setColumnBound(builder, kernel, *plan);

  builder.setInsertionPointToStart(&kernel.getBody().front());
  auto reduction = buildVectorRow(builder, kernel, *plan);
  scalarizeVectorRow(builder, reduction);
  source.erase();
  return success();
}

} // namespace vrc
