#include "VRC/Conversion/TritonToGather.h"
#include "LinalgGather.h"
#include "TritonTensorView.h"
#include "TritonDot.h"
#include "TritonRowReduction.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace vrc {
namespace {

Type laneType(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.getElementType();
  return type;
}

bool isScalar(Type type) {
  return type.isF32() || type.isInteger(32) || type.isInteger(1) ||
         type.isIndex();
}

std::optional<int64_t> uniformInteger(Value value) {
  Attribute constant;
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    value = splat.getSrc();
  if (!matchPattern(value, m_Constant(&constant)))
    return std::nullopt;
  if (auto splat = dyn_cast<SplatElementsAttr>(constant))
    constant = splat.getSplatValue<Attribute>();
  if (auto integer = dyn_cast<IntegerAttr>(constant))
    return integer.getInt();
  return std::nullopt;
}

bool isProgramIdX(Value value) {
  auto id = value.getDefiningOp<triton::GetProgramIdOp>();
  return id && id.getAxis() == triton::ProgramIDDim::X;
}

bool isContiguousTileIndex(Value value, int64_t tile) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto match = [&](Value base, Value lane) {
    auto range = lane.getDefiningOp<triton::MakeRangeOp>();
    auto splat = base.getDefiningOp<triton::SplatOp>();
    if (!range || range.getStartAttr().getInt() != 0 ||
        range.getEndAttr().getInt() != tile || !splat)
      return false;
    auto product = splat.getSrc().getDefiningOp<arith::MulIOp>();
    return product && ((isProgramIdX(product.getLhs()) &&
                        uniformInteger(product.getRhs()) == tile) ||
                       (isProgramIdX(product.getRhs()) &&
                        uniformInteger(product.getLhs()) == tile));
  };
  return match(add.getLhs(), add.getRhs()) || match(add.getRhs(), add.getLhs());
}

struct LaunchPlan {
  SmallVector<Type> argumentTypes;
  int64_t words;
  int64_t tile = 1;
  int64_t programs;
  unsigned outputArgument;
  std::optional<unsigned> programCountArgument;
  bool usesProgramCount = false;
  bool reversesOutput = false;
  bool inPlace = false;
  triton::StoreOp store;
};

LogicalResult planTile(triton::FuncOp function, LaunchPlan &plan) {
  // The gather mapping visits one lane of a homogeneous one-dimensional tile.
  std::optional<int64_t> extent;
  auto result = function.walk([&](Operation *op) {
    for (Type type : op->getResultTypes()) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (!tensor)
        continue;
      if (tensor.getRank() != 1 || tensor.getDimSize(0) <= 0 ||
          tensor.getDimSize(0) > vrcgpu::gatherSurfaceExtent ||
          tensor.getEncoding() || (extent && *extent != tensor.getDimSize(0))) {
        op->emitError("requires one common static rank-one Triton tile");
        return WalkResult::interrupt();
      }
      extent = tensor.getDimSize(0);
    }
    if (auto store = dyn_cast<triton::StoreOp>(op)) {
      if (plan.store || store->getBlock() != &function.getBody().front()) {
        store.emitError("requires one top-level output store");
        return WalkResult::interrupt();
      }
      plan.store = store;
    }
    if (auto count = dyn_cast<triton::GetNumProgramsOp>(op);
        count && count.getAxis() == triton::ProgramIDDim::X)
      plan.usesProgramCount = true;
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  plan.tile = extent.value_or(1);
  if (!plan.store)
    return function.emitError("requires one top-level output store");
  return success();
}

LogicalResult planStore(triton::FuncOp function, LaunchPlan &plan) {
  Value base = plan.store.getPtr(), offset;
  if (auto pointer = base.getDefiningOp<triton::AddPtrOp>()) {
    base = pointer.getPtr();
    offset = pointer.getOffset();
  }
  if (auto splat = base.getDefiningOp<triton::SplatOp>())
    base = splat.getSrc();

  bool tileStore = isa<RankedTensorType>(plan.store.getPtr().getType());
  bool contiguous =
      tileStore ? offset && isContiguousTileIndex(offset, plan.tile)
      : plan.words == 1 && !offset
          ? true
          : offset && (isProgramIdX(offset) ||
                       (plan.words == 1 && uniformInteger(offset) == 0));
  if (tileStore && offset && plan.words % plan.tile == 0) {
    if (auto reverse = offset.getDefiningOp<arith::SubIOp>())
      plan.reversesOutput =
          uniformInteger(reverse.getLhs()) == plan.words - 1 &&
          isContiguousTileIndex(reverse.getRhs(), plan.tile);
  }
  if ((!tileStore && plan.tile != 1) || (!contiguous && !plan.reversesOutput) ||
      base != function.getArgument(plan.outputArgument))
    return plan.store.emitError("requires a contiguous or reversed output "
                                "store into the last buffer argument");
  if (plan.reversesOutput)
    return success();

  // Record a count contract only when the mask proves the write behavior and
  // computing with a static number of programs cannot affect the result.
  Value mask = plan.store.getMask();
  auto compare = mask ? mask.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
  if (compare && compare.getLhs() == offset &&
      (compare.getPredicate() == arith::CmpIPredicate::slt ||
       compare.getPredicate() == arith::CmpIPredicate::ult)) {
    Value bound = compare.getRhs();
    if (auto constant = uniformInteger(bound);
        constant && *constant >= 0 && *constant <= plan.words)
      return success();
    if (auto splat = bound.getDefiningOp<triton::SplatOp>())
      if (auto argument = dyn_cast<BlockArgument>(splat.getSrc());
          argument && argument.getOwner() == &function.getBody().front()) {
        if (!plan.usesProgramCount) {
          plan.programCountArgument = argument.getArgNumber();
          return success();
        }
      }
  }
  if (plan.words % plan.tile == 0)
    return success();
  // An incomplete final program draws only within the declared output buffer.
  // The source must mask the omitted lanes under the same count contract.
  return plan.store.emitError("an incomplete Triton tile requires a store mask "
                              "of index < count bounded by the output size");
}

FailureOr<LaunchPlan> planLaunch(triton::FuncOp function,
                                 ArrayRef<int64_t> bufferSizes,
                                 ArrayRef<int64_t> grid) {
  if (!function.getBody().hasOneBlock() ||
      function.getFunctionType().getNumResults() || !function.isPublic())
    return function.emitError("requires a public kernel with one block and no "
                              "results");
  if (grid.size() != 3 || grid[0] < 1 || grid[1] != 1 || grid[2] != 1)
    return function.emitError("program-grid must be [positive x, 1, 1]");
  if (bufferSizes.empty() || bufferSizes.size() > 14 ||
      llvm::any_of(bufferSizes, [](int64_t size) {
        return size < 1 || size > vrcgpu::gatherMaxWords;
      }))
    return function.emitError("buffer-sizes requires 1 to 14 positive buffer "
                              "word counts within the gather limits");
  if (bufferSizes.back() > vrcgpu::gatherSurfaceExtent)
    return function.emitError("one-dimensional output exceeds the gather "
                              "surface width");
  LaunchPlan plan{{},
                  bufferSizes.back(),
                  1,
                  grid[0],
                  static_cast<unsigned>(bufferSizes.size() - 1),
                  {},
                  false,
                  false,
                  bufferSizes.size() == 1,
                  {}};
  unsigned count = function.getNumArguments();
  if (count < bufferSizes.size() || count + unsigned(plan.inPlace) > 16)
    return function.emitError("argument count disagrees with buffer-sizes or "
                              "exceeds the gather limit");
  for (unsigned index = 0; index < count; ++index) {
    Type type = function.getArgument(index).getType();
    if (index < bufferSizes.size()) {
      auto pointer = dyn_cast<triton::PointerType>(type);
      if (!pointer ||
          pointer.getAddressSpace() != triton::PtrAddrSpace::Global ||
          (!pointer.getPointeeType().isF32() &&
           !pointer.getPointeeType().isInteger(32)))
        return function.emitError("leading buffer arguments must be global "
                                  "f32/i32 pointers");
      type = MemRefType::get({bufferSizes[index]}, pointer.getPointeeType());
    } else if (!type.isF32() && !type.isInteger(32)) {
      return function.emitError("only f32/i32 scalar arguments can follow the "
                                "buffers");
    }
    plan.argumentTypes.push_back(type);
  }
  if (failed(planTile(function, plan)))
    return failure();
  if (uint64_t(plan.programs) != llvm::divideCeil(plan.words, plan.tile))
    return function.emitError("program-grid does not cover exactly the tiles "
                              "of the output buffer");
  if (failed(planStore(function, plan)))
    return failure();
  if (plan.inPlace) {
    if (plan.store.getMask() || plan.reversesOutput)
      return plan.store.emitError(
          "in-place Triton requires a full output store");
    bool readsOutput = false;
    WalkResult loads = function.walk([&](triton::LoadOp load) {
      if (load.getPtr() != plan.store.getPtr() || load.getMask() ||
          load->getBlock() != plan.store->getBlock()) {
        load.emitError("in-place Triton requires unmasked same-address loads");
        return WalkResult::interrupt();
      }
      readsOutput = true;
      return WalkResult::advance();
    });
    if (loads.wasInterrupted())
      return failure();
    if (!readsOutput)
      return function.emitError("a single pointer requires an in-place read");
    Type buffer = plan.argumentTypes.front();
    plan.argumentTypes.insert(plan.argumentTypes.begin() + 1, buffer);
    plan.outputArgument = 1;
  }
  return plan;
}

struct Address {
  Value buffer;
  Value offset;
};

class KernelLowering {
public:
  KernelLowering(OpBuilder &builder, gpu::GPUFuncOp kernel,
                 const LaunchPlan &plan)
      : builder(builder), kernel(kernel), plan(plan) {}

  LogicalResult lower(triton::FuncOp function);

private:
  LogicalResult lowerBlock(Block &source, Block &target);
  LogicalResult lowerOp(Operation &op);
  LogicalResult lowerWhile(scf::WhileOp op);
  LogicalResult lowerLoad(triton::LoadOp op);
  LogicalResult lowerStore(triton::StoreOp op);
  LogicalResult lowerArithmetic(Operation &op);
  Value asIndex(Value offset, Location loc);
  Value integer(Location loc, int64_t value) {
    return arith::ConstantIntOp::create(builder, loc, value, 32);
  }

  OpBuilder &builder;
  gpu::GPUFuncOp kernel;
  const LaunchPlan &plan;
  llvm::DenseMap<Value, Value> scalar;
  llvm::DenseMap<Value, Address> addresses;
  Value linear, linearI32, program, lane;
};

Value KernelLowering::asIndex(Value offset, Location loc) {
  if (!offset)
    return arith::ConstantIndexOp::create(builder, loc, 0);
  return arith::IndexCastOp::create(builder, loc, builder.getIndexType(),
                                    offset);
}

LogicalResult KernelLowering::lower(triton::FuncOp function) {
  Block &target = kernel.getBody().front();
  Location loc = function.getLoc();
  builder.setInsertionPointToStart(&target);
  linear = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  linearI32 =
      arith::IndexCastOp::create(builder, loc, builder.getI32Type(), linear);
  // Evaluate each original Triton lane by inverting its output address.
  if (plan.reversesOutput)
    linearI32 = arith::SubIOp::create(builder, loc,
                                      integer(loc, plan.words - 1), linearI32);
  program = linearI32;
  if (plan.tile > 1) {
    Value tile = integer(loc, plan.tile);
    program = arith::DivUIOp::create(builder, loc, linearI32, tile);
    lane = arith::RemUIOp::create(builder, loc, linearI32, tile);
  }
  for (auto [index, source] : llvm::enumerate(function.getArguments())) {
    Value argument = target.getArgument(index + (plan.inPlace && index != 0));
    if (isa<MemRefType>(argument.getType()))
      addresses.try_emplace(source, Address{argument, {}});
    else
      scalar.try_emplace(source, argument);
  }
  return lowerBlock(function.getBody().front(), target);
}

LogicalResult KernelLowering::lowerBlock(Block &source, Block &target) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(&target);
  for (Operation &op : source)
    if (failed(lowerOp(op)))
      return failure();
  return success();
}

LogicalResult KernelLowering::lowerWhile(scf::WhileOp op) {
  if (!op.getBefore().hasOneBlock() || !op.getAfter().hasOneBlock())
    return op.emitError("requires single-block Triton while regions");
  SmallVector<Value> inits;
  for (Value init : op.getInits()) {
    if (Value mapped = scalar.lookup(init))
      inits.push_back(mapped);
    else
      return op.emitError("cannot carry pointers through Triton while");
  }
  SmallVector<Type> results;
  for (Type original : op.getResultTypes()) {
    Type type = laneType(original);
    if (!isScalar(type))
      return op.emitError("cannot carry this type through Triton while");
    results.push_back(type);
  }
  OperationState state(op.getLoc(), scf::WhileOp::getOperationName());
  state.addTypes(results);
  state.addOperands(inits);
  state.addRegion();
  state.addRegion();
  auto loop = cast<scf::WhileOp>(builder.create(state));
  for (auto [inputRegion, outputRegion] :
       {std::pair{&op.getBefore(), &loop.getBefore()},
        std::pair{&op.getAfter(), &loop.getAfter()}}) {
    Block &input = inputRegion->front();
    auto *output = new Block;
    outputRegion->push_back(output);
    for (BlockArgument argument : input.getArguments())
      scalar.try_emplace(
          argument,
          output->addArgument(laneType(argument.getType()), argument.getLoc()));
    if (failed(lowerBlock(input, *output)))
      return failure();
  }
  for (auto [source, target] :
       llvm::zip_equal(op.getResults(), loop.getResults()))
    scalar.try_emplace(source, target);
  return success();
}

LogicalResult KernelLowering::lowerLoad(triton::LoadOp op) {
  if (op.getIsVolatile())
    return op.emitError("volatile Triton loads are unsupported");
  Address address = addresses.lookup(op.getPtr());
  if (!address.buffer ||
      address.buffer == kernel.getArgument(plan.outputArgument))
    return op.emitError("load must read from a mapped input buffer");
  Location loc = op.getLoc();
  auto load = [&]() {
    return memref::LoadOp::create(builder, loc, address.buffer,
                                  asIndex(address.offset, loc))
        .getResult();
  };
  if (!op.getMask()) {
    scalar.try_emplace(op, load());
    return success();
  }
  Value mask = scalar.lookup(op.getMask());
  Value other = op.getOther() ? scalar.lookup(op.getOther()) : Value();
  if (!mask || (op.getOther() && !other))
    return op.emitError("load mask or fallback value is unsupported");
  Type type = laneType(op.getType());
  auto branch = scf::IfOp::create(builder, loc, TypeRange{type}, mask, true);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(branch.thenBlock());
  scf::YieldOp::create(builder, loc, load());
  builder.setInsertionPointToStart(branch.elseBlock());
  // Triton leaves masked elements undefined when no fallback is supplied.
  if (!other)
    other = arith::ConstantOp::create(
        builder, loc, type, cast<TypedAttr>(builder.getZeroAttr(type)));
  scf::YieldOp::create(builder, loc, other);
  scalar.try_emplace(op, branch.getResult(0));
  return success();
}

LogicalResult KernelLowering::lowerStore(triton::StoreOp op) {
  Address address = addresses.lookup(op.getPtr());
  Value value = scalar.lookup(op.getValue());
  Value output = kernel.getArgument(plan.outputArgument);
  Value mappedOutput = plan.inPlace ? kernel.getArgument(0) : output;
  if (address.buffer != mappedOutput || !value)
    return op.emitError("store requires a mapped output buffer and value");
  Location loc = op.getLoc();
  OpBuilder::InsertionGuard guard(builder);
  if (op.getMask()) {
    Value mask = scalar.lookup(op.getMask());
    if (!mask)
      return op.emitError("unsupported store mask");
    kernel->setAttr("vrc.output_granule", builder.getI32IntegerAttr(1));
    auto branch = scf::IfOp::create(builder, loc, mask, false);
    builder.setInsertionPointToStart(branch.thenBlock());
  }
  // planStore proved that source stores are to the owning output lane.
  memref::StoreOp::create(builder, loc, value, output, linear);
  return success();
}

LogicalResult KernelLowering::lowerArithmetic(Operation &op) {
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    Attribute value = constant.getValue();
    if (auto splat = dyn_cast<SplatElementsAttr>(value))
      value = splat.getSplatValue<Attribute>();
    else if (isa<ElementsAttr>(value))
      return op.emitError("Triton tensor constants must be splats");
    if (!isScalar(laneType(constant.getType())))
      return op.emitError("unsupported Triton constant type");
    scalar.try_emplace(constant,
                       arith::ConstantOp::create(builder, op.getLoc(),
                                                 cast<TypedAttr>(value)));
    return success();
  }
  if (op.getNumRegions() || op.getNumSuccessors() || op.getNumResults() != 1 ||
      !isScalar(laneType(op.getResult(0).getType())))
    return op.emitError("unsupported Triton scalar or elementwise operation");
  if (plan.tile > 1 && isContiguousTileIndex(op.getResult(0), plan.tile)) {
    scalar.try_emplace(op.getResult(0), linearI32);
    return success();
  }
  StringRef name = op.getName().getStringRef();
  if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
    Value numerator = op.getOperand(0);
    auto divisor = uniformInteger(op.getOperand(1));
    // The validated launch covers a bounded nonnegative program/tile ID.
    // Signed and unsigned division and remainder agree on those operands.
    if (!divisor || *divisor <= 0 ||
        (!isProgramIdX(numerator) &&
         !isContiguousTileIndex(numerator, plan.tile)))
      return op.emitError(
          "Triton index division requires a nonnegative logical "
          "index and positive constant divisor");
    name = isa<arith::DivSIOp>(op) ? arith::DivUIOp::getOperationName()
                                   : arith::RemUIOp::getOperationName();
  }
  OperationState state(op.getLoc(), name);
  state.addAttributes(op.getAttrs());
  state.addTypes(laneType(op.getResult(0).getType()));
  for (Value input : op.getOperands()) {
    Value mapped = scalar.lookup(input);
    if (!mapped)
      return op.emitError("requires scalar or lane operands");
    state.addOperands(mapped);
  }
  Operation *replacement = builder.create(state);
  if (!vrcgpu::isGatherLegalArithmetic(replacement))
    return op.emitError("unsupported Triton arithmetic for the gather profile");
  scalar.try_emplace(op.getResult(0), replacement->getResult(0));
  return success();
}

LogicalResult KernelLowering::lowerOp(Operation &op) {
  Location loc = op.getLoc();
  if (auto id = dyn_cast<triton::GetProgramIdOp>(op)) {
    scalar.try_emplace(id, id.getAxis() == triton::ProgramIDDim::X
                               ? program
                               : integer(loc, 0));
    return success();
  }
  if (auto count = dyn_cast<triton::GetNumProgramsOp>(op)) {
    scalar.try_emplace(count,
                       integer(loc, count.getAxis() == triton::ProgramIDDim::X
                                        ? plan.programs
                                        : 1));
    return success();
  }
  if (auto range = dyn_cast<triton::MakeRangeOp>(op)) {
    int64_t start = range.getStartAttr().getInt();
    Value offset = plan.tile == 1 ? integer(loc, 0) : lane;
    if (start)
      offset = arith::AddIOp::create(builder, loc, offset, integer(loc, start));
    scalar.try_emplace(range, offset);
    return success();
  }
  if (auto splat = dyn_cast<triton::SplatOp>(op)) {
    if (Value value = scalar.lookup(splat.getSrc()))
      scalar.try_emplace(splat, value);
    else if (Address address = addresses.lookup(splat.getSrc()); address.buffer)
      addresses.try_emplace(splat, address);
    else
      return splat.emitError("unsupported Triton splat source");
    return success();
  }
  if (auto pointer = dyn_cast<triton::AddPtrOp>(op)) {
    Address address = addresses.lookup(pointer.getPtr());
    Value offset = scalar.lookup(pointer.getOffset());
    if (!address.buffer || !offset || !offset.getType().isInteger(32))
      return pointer.emitError(
          "requires a mapped buffer and an i32 element offset");
    if (address.offset) {
      std::optional<int64_t> baseDelta = uniformInteger(address.offset);
      std::optional<int64_t> nextDelta = uniformInteger(offset);
      // tt.addptr applies each signed offset to the pointer, so combining the
      // offsets in i32 is legal only when the sum cannot wrap.
      if (nextDelta == 0)
        offset = address.offset;
      else if (baseDelta != 0) {
        if (!baseDelta || !nextDelta ||
            !llvm::isInt<32>(*baseDelta + *nextDelta))
          return pointer.emitError("nested Triton pointer offset does not have "
                                   "a provably bounded i32 sum");
        offset = integer(loc, *baseDelta + *nextDelta);
      }
    }
    addresses.try_emplace(pointer, Address{address.buffer, offset});
    return success();
  }
  if (auto load = dyn_cast<triton::LoadOp>(op))
    return lowerLoad(load);
  if (auto store = dyn_cast<triton::StoreOp>(op))
    return lowerStore(store);
  if (auto loop = dyn_cast<scf::WhileOp>(op))
    return lowerWhile(loop);
  if (isa<scf::ConditionOp, scf::YieldOp>(op)) {
    OperationState state(loc, op.getName());
    for (Value value : op.getOperands()) {
      Value operand = scalar.lookup(value);
      if (!operand)
        return op.emitError("requires a mapped scalar or lane value");
      state.addOperands(operand);
    }
    builder.create(state);
    return success();
  }
  if (auto ret = dyn_cast<triton::ReturnOp>(op)) {
    if (ret->getNumOperands())
      return ret.emitError("kernel must return without values");
    gpu::ReturnOp::create(builder, loc);
    return success();
  }
  if (op.getName().getDialectNamespace() == "arith" ||
      op.getName().getDialectNamespace() == "math")
    return lowerArithmetic(op);
  return op.emitError("operation is unsupported by Triton-to-gather lowering");
}

LogicalResult emitGatherKernel(triton::FuncOp source, const LaunchPlan &plan,
                               StringRef name, Operation *insertBefore) {
  OpBuilder builder(insertBefore);
  Location loc = source.getLoc();
  auto device =
      gpu::GPUModuleOp::create(builder, loc, (name + "_device").str());
  builder.setInsertionPointToStart(device.getBody());
  auto kernel = gpu::GPUFuncOp::create(
      builder, loc, name, builder.getFunctionType(plan.argumentTypes, {}));
  kernel.setKernel(true);
  kernel.setKnownBlockSizeAttr(builder.getDenseI32ArrayAttr({1, 1, 1}));
  kernel.setKnownGridSizeAttr(
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(plan.words), 1, 1}));
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(plan.words));
  if (plan.inPlace)
    kernel->setAttr("vrc.opencl_in_place", builder.getUnitAttr());
  kernel->setAttr("vrc.triton_program_grid",
                  builder.getDenseI32ArrayAttr(
                      {static_cast<int32_t>(plan.programs), 1, 1}));
  kernel->setAttr("vrc.triton_program_size",
                  builder.getI32IntegerAttr(plan.tile));
  if (plan.programCountArgument) {
    kernel->setAttr("vrc.triton_program_count_arg",
                    builder.getI32IntegerAttr(*plan.programCountArgument));
    auto bound = builder.getDictionaryAttr({
        builder.getNamedAttr(
            "index", builder.getI32IntegerAttr(*plan.programCountArgument)),
        builder.getNamedAttr("min", builder.getI32IntegerAttr(0)),
        builder.getNamedAttr("max", builder.getI32IntegerAttr(plan.words)),
    });
    kernel->setAttr("vrc.argument_bounds", builder.getArrayAttr({bound}));
  }
  return KernelLowering(builder, kernel, plan).lower(source);
}

BlockArgument pointerArgument(Value pointer, Block &body) {
  while (true) {
    if (auto address = pointer.getDefiningOp<triton::AddPtrOp>())
      pointer = address.getPtr();
    else if (auto splat = pointer.getDefiningOp<triton::SplatOp>())
      pointer = splat.getSrc();
    else
      break;
  }
  auto argument = dyn_cast<BlockArgument>(pointer);
  return argument && argument.getOwner() == &body ? argument : BlockArgument();
}

FailureOr<FunctionType> getLogicalSignature(triton::FuncOp source,
                                            ArrayRef<int64_t> sizes) {
  SmallVector<Type> inputs;
  if (sizes.size() < 2 || sizes.size() > 14 ||
      sizes.size() > source.getNumArguments() || source.getNumArguments() > 16)
    return source.emitError("invalid multi-output Triton argument count");
  for (auto argument : source.getArguments()) {
    unsigned index = argument.getArgNumber();
    Type type = argument.getType();
    if (index < sizes.size()) {
      int64_t words = sizes[index];
      auto pointer = dyn_cast<triton::PointerType>(type);
      if (!pointer ||
          pointer.getAddressSpace() != triton::PtrAddrSpace::Global ||
          (!pointer.getPointeeType().isF32() &&
           !pointer.getPointeeType().isInteger(32)) ||
          words < 1 || words > vrcgpu::gatherMaxWords)
        return source.emitError("invalid multi-output Triton buffer argument");
      type = MemRefType::get({words}, pointer.getPointeeType());
    } else if (!type.isF32() && !type.isInteger(32)) {
      return source.emitError(
          "only f32/i32 scalar arguments can follow buffers");
    }
    inputs.push_back(type);
  }
  return FunctionType::get(source.getContext(), inputs, {});
}

/// Project the independent value and address computation of one output.
LogicalResult emitOutputSlice(triton::FuncOp source, triton::StoreOp store,
                              BlockArgument output, ArrayRef<int64_t> sizes,
                              ArrayRef<int64_t> grid, OpBuilder &builder,
                              SmallVectorImpl<Attribute> &parts) {
  Block &body = source.getBody().front();
  llvm::DenseSet<Value> needed;
  llvm::DenseSet<Operation *> included;
  included.insert(store);
  for (Value operand : store->getOperands())
    needed.insert(operand);
  for (Operation &op : llvm::reverse(body.without_terminator())) {
    if (!llvm::any_of(op.getResults(),
                      [&](Value value) { return needed.contains(value); }))
      continue;
    included.insert(&op);
    for (Value operand : op.getOperands())
      needed.insert(operand);
  }

  SmallVector<int32_t> positions;
  SmallVector<int64_t> bufferSizes;
  auto include = [&](BlockArgument argument) {
    positions.push_back(argument.getArgNumber());
    if (argument.getArgNumber() < sizes.size())
      bufferSizes.push_back(sizes[argument.getArgNumber()]);
  };
  for (BlockArgument argument : source.getArguments().take_front(sizes.size()))
    if (argument != output && needed.contains(argument))
      include(argument);
  include(output);
  for (BlockArgument argument : source.getArguments().drop_front(sizes.size()))
    include(argument);

  std::string name =
      (Twine(source.getName()) + "__udoncl_output_" + Twine(parts.size()))
          .str();
  SmallVector<Type> inputs;
  for (int32_t position : positions)
    inputs.push_back(source.getArgument(position).getType());

  OwningOpRef<ModuleOp> scratch = ModuleOp::create(source.getLoc());
  OpBuilder isolated = OpBuilder::atBlockEnd(scratch->getBody());
  auto projected = triton::FuncOp::create(isolated, source.getLoc(), name,
                                          builder.getFunctionType(inputs, {}));
  Block *slice = projected.addEntryBlock();
  IRMapping mapping;
  for (auto [position, argument] :
       llvm::zip_equal(positions, slice->getArguments()))
    mapping.map(source.getArgument(position), argument);
  isolated.setInsertionPointToStart(slice);
  for (Operation &op : body.without_terminator())
    if (included.contains(&op))
      isolated.clone(op, mapping);
  isolated.clone(*body.getTerminator(), mapping);

  auto plan = planLaunch(projected, bufferSizes, grid);
  if (failed(plan) || failed(emitGatherKernel(projected, *plan, name, source)))
    return failure();
  parts.push_back(builder.getDictionaryAttr({
      builder.getNamedAttr("kernel",
                           FlatSymbolRefAttr::get(builder.getContext(), name)),
      builder.getNamedAttr("arguments",
                           builder.getDenseI32ArrayAttr(positions)),
  }));
  return success();
}

LogicalResult lowerIndependentOutputs(triton::FuncOp source,
                                      ArrayRef<triton::StoreOp> stores,
                                      ArrayRef<int64_t> sizes,
                                      ArrayRef<int64_t> grid) {
  if (!source.getBody().hasOneBlock() || !source.isPublic() ||
      source.getFunctionType().getNumResults())
    return source.emitError(
        "requires a public kernel with one block and no results");
  Block &body = source.getBody().front();
  auto signature = getLogicalSignature(source, sizes);
  if (failed(signature))
    return failure();
  SmallVector<BlockArgument> outputs;
  for (triton::StoreOp store : stores) {
    auto output = pointerArgument(store.getPtr(), body);
    if (store->getBlock() != &body || store.getMask() || !output ||
        output.getArgNumber() >= sizes.size() ||
        llvm::is_contained(outputs, output))
      return store.emitError("requires distinct full-buffer top-level outputs");
    outputs.push_back(output);
  }
  for (Operation &op : body.without_terminator()) {
    if (auto load = dyn_cast<triton::LoadOp>(op)) {
      auto input = pointerArgument(load.getPtr(), body);
      if (load.getIsVolatile() || !input || llvm::is_contained(outputs, input))
        return load.emitError(
            "multi-output loads must read independent inputs");
    } else if (op.getNumRegions() ||
               (!isa<triton::StoreOp>(op) && !isMemoryEffectFree(&op))) {
      return op.emitError(
          "multi-output kernels require noncooperative pointwise computation");
    }
  }
  OpBuilder builder(source);
  SmallVector<Attribute> parts;
  for (auto [store, output] : llvm::zip_equal(stores, outputs))
    if (failed(emitOutputSlice(source, store, output, sizes, grid, builder,
                               parts)))
      return failure();
  auto module = source->getParentOfType<ModuleOp>();
  module->setAttr(
      "vrc.opencl_entry",
      builder.getDictionaryAttr({
          builder.getNamedAttr("name", builder.getStringAttr(source.getName())),
          builder.getNamedAttr("signature", TypeAttr::get(*signature)),
          builder.getNamedAttr("parts", builder.getArrayAttr(parts)),
      }));
  return success();
}
class LowerTritonToGatherPass
    : public PassWrapper<LowerTritonToGatherPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerTritonToGatherPass)

  LowerTritonToGatherPass() = default;
  LowerTritonToGatherPass(const LowerTritonToGatherPass &pass)
      : PassWrapper(pass) {}

  StringRef getArgument() const override {
    return "vrc-lower-triton-to-gather";
  }
  StringRef getDescription() const override {
    return "Lower a Triton TTIR kernel to structured UdonCL gather GPU IR";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, gpu::GPUDialect, memref::MemRefDialect,
                    scf::SCFDialect, triton::TritonDialect,
                    vector::VectorDialect>();
    registerTensorViewDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<triton::FuncOp>(module.getBody()->front())) {
      module.emitError("requires one Triton kernel");
      return signalPassFailure();
    }
    auto source = cast<triton::FuncOp>(module.getBody()->front());
    if (source.walk([](triton::DotOp) { return WalkResult::interrupt(); })
            .wasInterrupted()) {
      if (failed(lowerTritonDot(source, bufferSizes, programGrid)))
        signalPassFailure();
      return;
    }
    if (source.walk([](triton::ReduceOp) { return WalkResult::interrupt(); })
            .wasInterrupted()) {
      if (failed(lowerTritonRowReduction(source, bufferSizes, programGrid,
                                         reductionDrawBudget, fragmentWeight)))
        signalPassFailure();
      return;
    }
    if (source.walk([](triton::TransOp) { return WalkResult::interrupt(); })
            .wasInterrupted()) {
      if (failed(lowerTritonTensorView(source, bufferSizes, programGrid)))
        signalPassFailure();
      return;
    }
    SmallVector<triton::StoreOp> stores;
    source.walk([&](triton::StoreOp store) { stores.push_back(store); });
    if (stores.size() > 1) {
      if (failed(lowerIndependentOutputs(source, stores, bufferSizes,
                                         programGrid)))
        return signalPassFailure();
      source.erase();
      return;
    }
    auto plan = planLaunch(source, bufferSizes, programGrid);
    if (failed(plan))
      return signalPassFailure();

    if (failed(emitGatherKernel(source, *plan, source.getName(), source)))
      return signalPassFailure();
    source.erase();
  }

private:
  ListOption<int64_t> bufferSizes{
      *this, "buffer-sizes",
      llvm::cl::desc("Input and output buffer capacities in 32-bit words")};
  ListOption<int64_t> programGrid{
      *this, "program-grid",
      llvm::cl::desc("Exact Triton program grid (x,y,z)")};
  Option<int64_t> reductionDrawBudget{
      *this, "reduction-draw-budget", llvm::cl::init(0),
      llvm::cl::desc("Maximum cost of one row reduction draw, in texel loads")};
  Option<int64_t> fragmentWeight{
      *this, "fragment-weight", llvm::cl::init(16),
      llvm::cl::desc("Device cost units charged per launched fragment")};
};

} // namespace

void registerTritonToGatherPass() {
  PassRegistration<LowerTritonToGatherPass>();
  registerLinalgGatherPass();
}

} // namespace vrc
