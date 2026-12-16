#include "VRC/Conversion/DevicePartition.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/Conversion/DeviceWorkEstimate.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Conversion/StaticKernelBinding.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/ScopeExit.h"
#include <algorithm>
#include <limits>
#include <set>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_PLANDEVICEPARTITIONSPASS
#define GEN_PASS_DEF_MATERIALIZEDEVICEPARTITIONSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace runtime = ::vrc::vrc;
constexpr StringLiteral planAttr = "vrc.device_partition_plan";
constexpr StringLiteral shapeAttr = "vrc.device_partition_texture_shape";
constexpr StringLiteral pitchAttr = "vrc.device_partition_input_pitches";
constexpr StringLiteral layoutAttr = "vrc.static_unity_buffer_layout_plan";
constexpr StringLiteral readinessAttr =
    "vrc.static_unity_resource_lowering_readiness";
constexpr int64_t maxMergeInputs = 13;

struct Modules {
  ModuleOp host;
  ModuleOp device;
};

FailureOr<Modules> getModules(ModuleOp module) {
  Modules result{module.lookupSymbol<ModuleOp>("host"),
                 module.lookupSymbol<ModuleOp>("device")};
  if (!result.host || !result.device) {
    module.emitError("Device partitioning requires @host and @device modules");
    return failure();
  }
  return result;
}

ArrayAttr appliedLayout(ModuleOp host) {
  auto readiness = host->getAttrOfType<DictionaryAttr>(readinessAttr);
  auto applied = readiness ? readiness.getAs<BoolAttr>("applied") : BoolAttr();
  auto layout = host->getAttrOfType<DictionaryAttr>(layoutAttr);
  return applied && applied.getValue() && layout
             ? layout.getAs<ArrayAttr>("buffers")
             : ArrayAttr();
}

/// Compare an estimated product to the budget without overflowing.
bool fits(int64_t words, int64_t weight, int64_t loads, int64_t budget) {
  int64_t unitsPerWord = budget / words;
  return weight <= unitsPerWord && loads <= unitsPerWord - weight;
}

struct PartitionPlan {
  int32_t width;
  int32_t height;
  int32_t rowsPerTile;
  SmallVector<int32_t> inputPitches;

  int64_t tileCount() const {
    return llvm::divideCeil(int64_t{height}, int64_t{rowsPerTile});
  }

  int32_t tileHeight(int32_t start) const {
    return std::min(rowsPerTile, height - start);
  }
};

llvm::DenseMap<int32_t, gpu::GPUFuncOp> kernelsById(ModuleOp device) {
  llvm::DenseMap<int32_t, gpu::GPUFuncOp> kernels;
  device.walk([&](gpu::GPUFuncOp kernel) {
    if (auto id = kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id"))
      kernels.try_emplace(id.getInt(), kernel);
  });
  return kernels;
}

void warnFallback(runtime::DispatchOp dispatch, gpu::GPUFuncOp kernel,
                  int64_t estimated, int64_t budget, StringRef reason) {
  auto warning = dispatch.emitWarning(
      "cannot partition oversized Device dispatch for kernel ");
  warning << dispatch.getKernelId();
  if (kernel)
    warning << " (" << kernel.getName() << ")";
  warning << ": estimated " << estimated << " units, budget " << budget << "; "
          << reason << "; original dispatch retained";
}

bool staticallyDisjoint(runtime::DispatchOp dispatch, gpu::GPUFuncOp kernel) {
  auto resources = dispatch.getResources();
  if (resources.size() < 2 || !dispatch.getStaticResourceIndices().empty() ||
      dispatch.getResourceAccesses().size() != resources.size() ||
      kernel.getNumArguments() < resources.size())
    return false;
  auto output = resources.back().getDefiningOp<runtime::AssignedBufferOp>();
  if (!output || dispatch.getResourceAccesses().getValue().back() !=
                     StringAttr::get(dispatch.getContext(), "write"))
    return false;
  for (auto [index, resource] : llvm::enumerate(resources)) {
    auto type = dyn_cast<MemRefType>(kernel.getArgument(index).getType());
    auto assigned = resource.getDefiningOp<runtime::AssignedBufferOp>();
    if (!type || !type.hasStaticShape() || type.getRank() != 1 || !assigned ||
        type.getNumElements() > assigned.getCapacityBytes() / 4)
      return false;
    if (index + 1 != resources.size() &&
        (assigned.getTextureId() == output.getTextureId() ||
         dispatch.getResourceAccesses()[index] !=
             StringAttr::get(dispatch.getContext(), "read")))
      return false;
  }
  return true;
}

bool isIndependentFullOutput(gpu::GPUFuncOp kernel, unsigned outputIndex) {
  if (!kernel->hasAttr("vrc.gather_proven") ||
      kernel->hasAttr("vrc.output_granule") ||
      !kernel.getBody().hasOneBlock() ||
      outputIndex >= kernel.getNumArguments())
    return false;
  Value output = kernel.getArgument(outputIndex);
  if (!output.hasOneUse())
    return false;
  auto store = dyn_cast<memref::StoreOp>(*output.getUsers().begin());
  if (!store || store.getMemRef() != output ||
      store->getBlock() != &kernel.getBody().front())
    return false;
  return !kernel
              .walk([&](Operation *op) {
                if (op == kernel.getOperation() ||
                    isa<gpu::GlobalIdOp, gpu::ReturnOp, memref::LoadOp,
                        memref::StoreOp, scf::IfOp, scf::YieldOp>(op) ||
                    op->getDialect()->getNamespace() == "arith" ||
                    op->getDialect()->getNamespace() == "math")
                  return WalkResult::advance();
                return WalkResult::interrupt();
              })
              .wasInterrupted();
}

bool immediatelyAwaited(runtime::DispatchOp dispatch) {
  Value event = dispatch.getEvent();
  Operation *next = dispatch->getNextNode();
  // OpenCL lowering can round-trip the event through its i32 ABI token.
  // Retain the final await and its status, and refuse any separately used
  // event, unrelated operation or other representation change.
  while (auto cast = dyn_cast_or_null<UnrealizedConversionCastOp>(next)) {
    if (!event.hasOneUse() || cast->getNumOperands() != 1 ||
        cast->getNumResults() != 1 || cast->getOperand(0) != event)
      return false;
    Value converted = cast->getResult(0);
    bool sameToken = isa<runtime::EventType>(event.getType())
                         ? converted.getType().isInteger(32)
                         : event.getType().isInteger(32) &&
                               isa<runtime::EventType>(converted.getType());
    if (!sameToken)
      return false;
    event = converted;
    next = cast->getNextNode();
  }
  auto await = dyn_cast_or_null<runtime::AwaitOp>(next);
  return event.hasOneUse() && await && await.getEvent() == event;
}

std::optional<PartitionPlan> buildPlan(ModuleOp device,
                                       runtime::DispatchOp dispatch,
                                       gpu::GPUFuncOp kernel, int64_t cost,
                                       int64_t weight, int64_t loads) {
  auto grid = dispatch.getGlobalSize();
  auto owner = dispatch->getParentOfType<func::FuncOp>();
  auto effect = owner ? owner->getAttrOfType<StringAttr>("vrc.async_effect")
                      : StringAttr();
  if (!kernel || !effect || effect != "may_suspend" ||
      dispatch->getParentOp() != owner.getOperation() ||
      !immediatelyAwaited(dispatch) ||
      !dispatch.getDesc().getDefiningOp<runtime::DispatchDescCreateOp>() ||
      dispatch.getLocalSize() != ArrayRef<int32_t>{1, 1, 1} ||
      dispatch.getGlobalOffset() != ArrayRef<int32_t>{0, 0, 0} ||
      kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size") !=
          dispatch.getGlobalSizeAttr() ||
      !staticallyDisjoint(dispatch, kernel) ||
      !isIndependentFullOutput(kernel, dispatch.getResources().size() - 1))
    return std::nullopt;
  if (grid[2] != 1 || grid[0] <= 0 || grid[1] <= 1)
    return std::nullopt;

  int64_t words = int64_t{grid[0]} * grid[1];
  auto wordCount = kernel->getAttrOfType<IntegerAttr>("vrc.words");
  auto texelFormat = kernel->getAttrOfType<StringAttr>("vrc.texel_format");
  if (!texelFormat)
    texelFormat = device->getAttrOfType<StringAttr>("vrc.texel_format");
  unsigned texelWords = vrcgpu::gatherTexelWords(
      texelFormat ? texelFormat.getValue() : "rgba8_unorm");
  auto rootShape =
      device->getAttrOfType<DenseI32ArrayAttr>("vrc.texture_shape");
  auto rootPitch = device->getAttrOfType<IntegerAttr>("vrc.texture_row_pitch");
  if (!wordCount || wordCount.getInt() != words || !texelWords ||
      grid[0] % texelWords ||
      (rootShape && rootShape.asArrayRef() != grid.take_front(2)) ||
      (!rootShape && rootPitch && rootPitch.getInt() != grid[0]))
    return std::nullopt;

  if (!fits(grid[0], weight, loads, cost))
    return std::nullopt;
  int64_t maximumRows = cost / grid[0] / (weight + loads);
  int64_t tiles = llvm::divideCeil(int64_t{grid[1]}, maximumRows);
  if (tiles < 2 || tiles > maxMergeInputs || !fits(words, weight, tiles, cost))
    return std::nullopt;

  PartitionPlan result{
      grid[0],
      grid[1],
      static_cast<int32_t>(llvm::divideCeil(int64_t{grid[1]}, tiles)),
      {}};
  for (unsigned index = 0; index + 1 < dispatch.getResources().size();
       ++index) {
    int64_t inputWords =
        cast<MemRefType>(kernel.getArgument(index).getType()).getNumElements();
    int64_t pitch = rootPitch             ? rootPitch.getInt()
                    : inputWords == words ? grid[0]
                                          : std::min<int64_t>(inputWords, 8192);
    if (pitch < 1 || pitch > 8192 || pitch % texelWords)
      return std::nullopt;
    result.inputPitches.push_back(pitch);
  }
  return result;
}

struct PlanDevicePartitionsPass
    : impl::PlanDevicePartitionsPassBase<PlanDevicePartitionsPass> {
  using Base::Base;

  void runOnOperation() override {
    if (!deviceCost)
      return;
    FailureOr<Modules> modules = getModules(getOperation());
    if (failed(modules))
      return signalPassFailure();
    if (deviceCost < 0 || fragmentWeight < 0) {
      getOperation().emitError(
          "Device partition budget and fragment weight must be nonnegative");
      return signalPassFailure();
    }
    auto kernels = kernelsById(modules->device);
    bool assigned = static_cast<bool>(appliedLayout(modules->host));
    Builder builder(&getContext());
    std::set<int32_t> warned;
    modules->host.walk([&](runtime::DispatchOp dispatch) {
      // Partitioning can insert awaits between the parts of this enqueue.
      if (dispatch->hasAttr(kOpenCLDispatchSequenceAttr))
        return;
      auto estimated = estimateDeviceDispatchWork(dispatch, fragmentWeight);
      if (failed(estimated) || *estimated <= deviceCost)
        return;
      gpu::GPUFuncOp kernel = kernels.lookup(dispatch.getKernelId());
      auto cost = dispatch->getAttrOfType<DictionaryAttr>("vrc.fragment_cost");
      auto fixed = cost ? cost.getAs<IntegerAttr>("loads") : IntegerAttr();
      int64_t loads = fixed && fixed.getInt() >= 0
                          ? fixed.getInt()
                          : llvm::count(dispatch.getResourceAccesses(),
                                        builder.getStringAttr("read"));
      auto plan = !assigned || (cost && cost.size() != 1)
                      ? std::nullopt
                      : buildPlan(modules->device, dispatch, kernel, deviceCost,
                                  fragmentWeight, loads);
      if (!plan) {
        if (warned.insert(dispatch.getKernelId()).second)
          warnFallback(dispatch, kernel, *estimated, deviceCost,
                       "no proven compact tile and assembly plan under the "
                       "modeled budget");
        return;
      }
      dispatch->setAttr(
          planAttr,
          builder.getDictionaryAttr({
              builder.getNamedAttr("rows_per_tile", builder.getI32IntegerAttr(
                                                        plan->rowsPerTile)),
              builder.getNamedAttr(
                  "input_pitches",
                  builder.getDenseI32ArrayAttr(plan->inputPitches)),
              builder.getNamedAttr("loads", builder.getI64IntegerAttr(loads)),
              builder.getNamedAttr("estimated",
                                   builder.getI64IntegerAttr(*estimated)),
              builder.getNamedAttr("budget",
                                   builder.getI64IntegerAttr(deviceCost)),
          }));
    });
  }
};

void setKernelLayout(gpu::GPUFuncOp kernel, OpBuilder &builder, int32_t id,
                     int32_t width, int32_t height, ArrayRef<int32_t> pitches,
                     int64_t loads) {
  kernel->removeAttr("vrc.gather_proven");
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.kernel_id", builder.getI32IntegerAttr(id));
  kernel->setAttr("known_grid_size",
                  builder.getDenseI32ArrayAttr({width, height, 1}));
  kernel->setAttr("known_block_size", builder.getDenseI32ArrayAttr({1, 1, 1}));
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(width * height));
  kernel->setAttr(shapeAttr, builder.getDenseI32ArrayAttr({width, height}));
  kernel->setAttr(pitchAttr, builder.getDenseI32ArrayAttr(pitches));
  kernel->setAttr("vrc.fragment_cost",
                  builder.getDictionaryAttr({builder.getNamedAttr(
                      "loads", builder.getI64IntegerAttr(loads))}));
}

gpu::GPUModuleOp createCarrier(OpBuilder &builder, ModuleOp device,
                               Location loc, int32_t id) {
  builder.setInsertionPointToEnd(device.getBody());
  return gpu::GPUModuleOp::create(builder, loc,
                                  (Twine("device_gpu_") + Twine(id)).str());
}

Value createLinearId(OpBuilder &builder, Location loc, int32_t width) {
  Value x = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value y = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::y);
  Value pitch = arith::ConstantIndexOp::create(builder, loc, width);
  Value start = arith::MulIOp::create(builder, loc, y, pitch);
  return arith::AddIOp::create(builder, loc, x, start);
}

gpu::GPUFuncOp createTile(OpBuilder &builder, ModuleOp device,
                          gpu::GPUFuncOp kernel, unsigned outputIndex,
                          const PartitionPlan &plan, int32_t id, int32_t start,
                          int32_t tileIndex, int64_t loads) {
  Location loc = kernel.getLoc();
  auto carrier = createCarrier(builder, device, loc, id);
  builder.setInsertionPointToStart(carrier.getBody());
  auto tile = cast<gpu::GPUFuncOp>(builder.clone(*kernel));
  tile.setName((kernel.getName() + "_tile_" + Twine(tileIndex)).str());
  int32_t height = plan.tileHeight(start);
  setKernelLayout(tile, builder, id, plan.width, height, plan.inputPitches,
                  loads);
  SmallVector<Type> arguments(tile.getFunctionType().getInputs());
  Type component = cast<MemRefType>(arguments[outputIndex]).getElementType();
  arguments[outputIndex] =
      MemRefType::get({int64_t{plan.width} * height}, component);
  tile.setFunctionType(builder.getFunctionType(arguments, {}));
  BlockArgument output = tile.getArgument(outputIndex);
  output.setType(arguments[outputIndex]);
  auto store = cast<memref::StoreOp>(*output.getUsers().begin());
  if (start != 0) {
    SmallVector<gpu::GlobalIdOp> rows;
    tile.walk([&](gpu::GlobalIdOp id) {
      if (id.getDimension() == gpu::Dimension::y)
        rows.push_back(id);
    });
    for (gpu::GlobalIdOp row : rows) {
      builder.setInsertionPointAfter(row);
      Value base = arith::ConstantIndexOp::create(builder, loc, start);
      auto global = arith::AddIOp::create(builder, loc, row.getResult(), base);
      row.getResult().replaceAllUsesExcept(global.getResult(), global);
    }
  }
  builder.setInsertionPoint(store);
  store.getIndicesMutable().assign(createLinearId(builder, loc, plan.width));
  return tile;
}

Value selectTile(OpBuilder &builder, Location loc, Value linear, Value index,
                 ValueRange tiles, ArrayRef<int32_t> sizes, Type component,
                 int64_t start = 0) {
  auto load = [&]() -> Value {
    Value base = arith::ConstantIntOp::create(builder, loc, start, 32);
    Value length =
        arith::ConstantIntOp::create(builder, loc, sizes.front(), 32);
    Value relative = arith::SubIOp::create(builder, loc, index, base);
    // The word-texel emitter can evaluate an inactive lane of a selection.
    // Keep both paths in bounds, including on a shorter final tile.
    Value bounded = arith::RemUIOp::create(builder, loc, relative, length);
    Value address = arith::IndexCastOp::create(builder, loc,
                                               builder.getIndexType(), bounded);
    return memref::LoadOp::create(builder, loc, tiles.front(),
                                  ValueRange{address});
  };
  if (sizes.size() == 1)
    return load();

  int64_t end = start + sizes.front();
  Value limit = arith::ConstantIndexOp::create(builder, loc, end);
  Value matches = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult,
                                        linear, limit);
  auto branch = scf::IfOp::create(builder, loc, TypeRange{component}, matches,
                                  /*addThenBlock=*/true, /*addElseBlock=*/true);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(branch.thenBlock());
  scf::YieldOp::create(builder, loc, load());
  builder.setInsertionPointToStart(branch.elseBlock());
  scf::YieldOp::create(builder, loc,
                       selectTile(builder, loc, linear, index,
                                  tiles.drop_front(), sizes.drop_front(),
                                  component, end));
  return branch.getResult(0);
}

gpu::GPUFuncOp createMerge(OpBuilder &builder, ModuleOp device,
                           gpu::GPUFuncOp kernel, unsigned outputIndex,
                           const PartitionPlan &plan, int32_t id) {
  Location loc = kernel.getLoc();
  auto carrier = createCarrier(builder, device, loc, id);
  builder.setInsertionPointToStart(carrier.getBody());
  Type output = kernel.getArgument(outputIndex).getType();
  Type component = cast<MemRefType>(output).getElementType();
  SmallVector<int32_t> sizes;
  SmallVector<Type> arguments;
  for (int32_t start = 0; start < plan.height; start += plan.rowsPerTile) {
    int32_t words = plan.width * plan.tileHeight(start);
    sizes.push_back(words);
    arguments.push_back(MemRefType::get({words}, component));
  }
  arguments.push_back(output);
  auto merge =
      gpu::GPUFuncOp::create(builder, loc, (kernel.getName() + "_merge").str(),
                             builder.getFunctionType(arguments, {}));
  merge->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                 builder.getUnitAttr());
  SmallVector<int32_t> pitches(sizes.size(), plan.width);
  setKernelLayout(merge, builder, id, plan.width, plan.height, pitches,
                  sizes.size());
  if (Attribute format = kernel->getAttr("vrc.texel_format"))
    merge->setAttr("vrc.texel_format", format);
  builder.setInsertionPointToStart(&merge.getBody().front());
  Value linear = createLinearId(builder, loc, plan.width);
  Value index =
      arith::IndexCastOp::create(builder, loc, builder.getI32Type(), linear);
  auto buffers = merge.getBody().front().getArguments();
  Value value = selectTile(builder, loc, linear, index, buffers.drop_back(),
                           sizes, component);
  memref::StoreOp::create(builder, loc, value, buffers.back(),
                          ValueRange{linear});
  gpu::ReturnOp::create(builder, loc);
  return merge;
}

runtime::DispatchOp enqueue(OpBuilder &builder, runtime::DispatchOp original,
                            gpu::GPUFuncOp kernel, ValueRange resources,
                            bool merge) {
  auto oldDesc =
      original.getDesc().getDefiningOp<runtime::DispatchDescCreateOp>();
  auto loc = original.getLoc();
  auto id = kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id");
  ArrayAttr scalars =
      merge ? builder.getArrayAttr({}) : oldDesc.getScalarKindsAttr();
  ValueRange values = merge ? ValueRange{} : ValueRange(oldDesc.getScalars());
  Value desc = runtime::DispatchDescCreateOp::create(
      builder, loc, oldDesc.getType(), values, id, scalars);
  auto bufferKind = builder.getStringAttr("buffer");
  SmallVector<Attribute> kinds(resources.size(), bufferKind);
  llvm::append_range(kinds, scalars);
  SmallVector<Attribute> access(resources.size(),
                                builder.getStringAttr("read"));
  access.back() = builder.getStringAttr("write");
  auto dispatched = runtime::DispatchOp::create(
      builder, loc, original.getEvent().getType(), desc, resources,
      ValueRange{}, id, builder.getArrayAttr(kinds),
      builder.getArrayAttr(access), DenseI32ArrayAttr(),
      kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size"),
      original.getLocalSizeAttr(), original.getGlobalOffsetAttr());
  dispatched->setAttr("vrc.fragment_cost",
                      kernel->getAttr("vrc.fragment_cost"));
  SmallVector<Attribute> snapshots;
  for (auto [index, resource] : llvm::enumerate(resources))
    snapshots.push_back(describeAssignedDispatchResource(
        builder, index, cast<StringAttr>(access[index]),
        resource.getDefiningOp<runtime::AssignedBufferOp>()
            .getResourceIdAttr()));
  setTypedDispatchBindingSnapshot(dispatched, snapshots, values, builder);
  return dispatched;
}

void addToSummary(ModuleOp host, StringRef summary,
                  ArrayRef<std::pair<StringRef, int64_t>> changes,
                  Builder &builder) {
  auto previous = host->getAttrOfType<DictionaryAttr>(summary);
  if (!previous)
    return;
  NamedAttrList next(previous);
  for (auto [field, change] : changes)
    if (auto value = previous.getAs<IntegerAttr>(field))
      next.set(field, builder.getIntegerAttr(value.getType(),
                                             value.getInt() + change));
  host->setAttr(summary, next.getDictionary(builder.getContext()));
}

struct MaterializeDevicePartitionsPass
    : impl::MaterializeDevicePartitionsPassBase<
          MaterializeDevicePartitionsPass> {
  void runOnOperation() override {
    FailureOr<Modules> modules = getModules(getOperation());
    if (failed(modules))
      return signalPassFailure();
    OpBuilder builder(&getContext());
    auto kernels = kernelsById(modules->device);
    SmallVector<runtime::DispatchOp> planned;
    modules->host.walk([&](runtime::DispatchOp dispatch) {
      if (dispatch->hasAttr(planAttr))
        planned.push_back(dispatch);
    });
    if (planned.empty())
      return;

    int64_t nextKernel = 1;
    for (auto &[id, _] : kernels)
      nextKernel = std::max(nextKernel, int64_t{id} + 1);
    int64_t nextTexture = 1;
    int64_t nextResource = 0;
    modules->host.walk([&](runtime::AssignedBufferOp buffer) {
      nextTexture = std::max(nextTexture, int64_t{buffer.getTextureId()} + 1);
      nextResource =
          std::max(nextResource, int64_t{buffer.getResourceId()} + 1);
    });
    auto layout = modules->host->getAttrOfType<DictionaryAttr>(layoutAttr);
    auto entries = appliedLayout(modules->host);
    if (!entries) {
      modules->host.emitError(
          "Device partition plans require an applied Unity buffer layout");
      return signalPassFailure();
    }
    SmallVector<Attribute> buffers;
    if (entries) {
      llvm::append_range(buffers, entries);
      for (Attribute raw : entries) {
        auto entry = cast<DictionaryAttr>(raw);
        nextTexture = std::max(
            nextTexture, entry.getAs<IntegerAttr>("texture_id").getInt() + 1);
        nextResource = std::max(
            nextResource, entry.getAs<IntegerAttr>("resource_id").getInt() + 1);
      }
    }

    std::set<int32_t> warned;
    int64_t additionalDispatches = 0;
    int64_t additionalOperands = 0;
    for (runtime::DispatchOp dispatch : planned) {
      auto data = dispatch->getAttrOfType<DictionaryAttr>(planAttr);
      dispatch->removeAttr(planAttr);
      auto rows =
          data ? data.getAs<IntegerAttr>("rows_per_tile") : IntegerAttr();
      auto pitches = data ? data.getAs<DenseI32ArrayAttr>("input_pitches")
                          : DenseI32ArrayAttr();
      auto loads = data ? data.getAs<IntegerAttr>("loads") : IntegerAttr();
      auto estimated =
          data ? data.getAs<IntegerAttr>("estimated") : IntegerAttr();
      auto budget = data ? data.getAs<IntegerAttr>("budget") : IntegerAttr();
      gpu::GPUFuncOp kernel = kernels.lookup(dispatch.getKernelId());
      if (!rows || rows.getInt() <= 0 || !pitches || !loads || !estimated ||
          !budget || !kernel) {
        dispatch.emitError("invalid Device partition plan");
        return signalPassFailure();
      }
      auto grid = dispatch.getGlobalSize();
      PartitionPlan plan{grid[0], grid[1], static_cast<int32_t>(rows.getInt()),
                         SmallVector<int32_t>(pitches.asArrayRef())};
      int64_t count = plan.tileCount();
      auto warn = [&](StringRef reason) {
        if (warned.insert(dispatch.getKernelId()).second)
          warnFallback(dispatch, kernel, estimated.getInt(), budget.getInt(),
                       reason);
      };
      if (count < 2 || count > maxMergeInputs ||
          nextKernel + count > INT32_MAX ||
          nextTexture + count - 1 > INT32_MAX ||
          nextResource + count - 1 > INT32_MAX) {
        warn("candidate exceeds the available kernel IDs or buffer IDs");
        continue;
      }

      unsigned outputIndex = dispatch.getResources().size() - 1;
      OwningOpRef<ModuleOp> candidate = ModuleOp::create(dispatch.getLoc());
      SmallVector<gpu::GPUFuncOp> tiles;
      int32_t index = 0;
      for (int32_t start = 0; start < plan.height; start += plan.rowsPerTile) {
        tiles.push_back(createTile(builder, *candidate, kernel, outputIndex,
                                   plan, nextKernel + index, start, index,
                                   loads.getInt()));
        ++index;
      }
      auto merge = createMerge(builder, *candidate, kernel, outputIndex, plan,
                               nextKernel + count);
      std::string failureReason;
      auto prove = [&] {
        // A rejected candidate leaves the original dispatch and buffers
        // intact. The only public diagnostic is the fallback warning.
        ScopedDiagnosticHandler isolate(&getContext(),
                                        [&](Diagnostic &diagnostic) {
                                          if (failureReason.empty())
                                            failureReason = diagnostic.str();
                                          return success();
                                        });
        PassManager proof(&getContext());
        proof.addPass(createProveSynthesizedGatherKernelsPass());
        return proof.run(*candidate);
      };
      if (failed(prove())) {
        warn(failureReason.empty() ? "candidate shader proof failed"
                                   : failureReason);
        continue;
      }

      for (Operation &carrier :
           llvm::make_early_inc_range(candidate->getBody()->getOperations()))
        carrier.moveBefore(modules->device.getBody(),
                           modules->device.getBody()->end());
      nextKernel += count + 1;
      builder.setInsertionPoint(dispatch);
      SmallVector<Value> mergeResources;
      SmallVector<Value> tileResources(dispatch.getResources().drop_back());
      for (auto tile : tiles) {
        auto shape = tile->getAttrOfType<DenseI32ArrayAttr>(shapeAttr);
        auto texture = builder.getI32IntegerAttr(nextTexture++);
        auto resource = builder.getI32IntegerAttr(nextResource++);
        auto bytes =
            builder.getI64IntegerAttr(int64_t{shape[0]} * shape[1] * 4);
        auto format = builder.getStringAttr("rgba8_unorm");
        auto temporary = runtime::AssignedBufferOp::create(
            builder, dispatch.getLoc(),
            dispatch.getResources().back().getType(), resource, texture, bytes,
            format);
        buffers.push_back(builder.getDictionaryAttr({
            builder.getNamedAttr("buffer_id", texture),
            builder.getNamedAttr("capacity_bytes", bytes),
            builder.getNamedAttr("format", format),
            builder.getNamedAttr(
                "heap_slot", builder.getStringAttr((Twine("__udoncl_buffer_") +
                                                    Twine(texture.getInt()))
                                                       .str())),
            builder.getNamedAttr("persistent", builder.getBoolAttr(true)),
            builder.getNamedAttr("public", builder.getBoolAttr(false)),
            builder.getNamedAttr("resource_id", resource),
            builder.getNamedAttr("texture_id", texture),
            builder.getNamedAttr("texture_width",
                                 builder.getI32IntegerAttr(shape[0])),
            builder.getNamedAttr("texture_height",
                                 builder.getI32IntegerAttr(shape[1])),
        }));
        mergeResources.push_back(temporary.getResult());
        tileResources.push_back(temporary.getResult());
        auto submitted = enqueue(builder, dispatch, tile, tileResources, false);
        runtime::AwaitOp::create(builder, dispatch.getLoc(),
                                 builder.getI32Type(), submitted.getEvent());
        tileResources.pop_back();
      }
      mergeResources.push_back(dispatch.getResources().back());
      auto finished = enqueue(builder, dispatch, merge, mergeResources, true);
      additionalDispatches += count;
      additionalOperands +=
          (count - 1) * static_cast<int64_t>(dispatch.getResources().size()) +
          mergeResources.size();
      dispatch.getEvent().replaceAllUsesWith(finished.getEvent());
      dispatch.erase();
    }
    if (entries && buffers.size() != entries.size()) {
      NamedAttrList updated(layout);
      updated.set("buffers", builder.getArrayAttr(buffers));
      modules->host->setAttr(layoutAttr, updated.getDictionary(&getContext()));
      addToSummary(modules->host, "vrc.static_kernel_bindings",
                   {{"candidate_count", additionalDispatches},
                    {"snapshot_count", additionalDispatches}},
                   builder);
      addToSummary(modules->host,
                   "vrc.static_dispatch_resource_materialization",
                   {{"candidate_dispatch_count", additionalDispatches},
                    {"snapshotted_dispatch_count", additionalDispatches},
                    {"materialized_operand_count", additionalOperands}},
                   builder);
      addToSummary(modules->host, readinessAttr,
                   {{"dispatch_candidate_count", additionalDispatches},
                    {"dispatch_snapshot_count", additionalDispatches},
                    {"assigned_dispatch_operand_count", additionalOperands}},
                   builder);
    }
  }
};
} // namespace

LogicalResult runDevicePartitionPasses(ModuleOp host, ModuleOp device,
                                       DevicePartitionBudget budget) {
  if (!device || !budget.deviceCost)
    return success();
  OwningOpRef<ModuleOp> paired = ModuleOp::create(host.getLoc());
  Attribute hostName = host->getAttr(SymbolTable::getSymbolAttrName());
  Attribute deviceName = device->getAttr(SymbolTable::getSymbolAttrName());
  host.setName("host");
  device.setName("device");
  paired->getBody()->getOperations().push_back(host);
  paired->getBody()->getOperations().push_back(device);
  auto restore = llvm::make_scope_exit([&] {
    host->remove();
    device->remove();
    if (hostName)
      host->setAttr(SymbolTable::getSymbolAttrName(), hostName);
    else
      host->removeAttr(SymbolTable::getSymbolAttrName());
    if (deviceName)
      device->setAttr(SymbolTable::getSymbolAttrName(), deviceName);
    else
      device->removeAttr(SymbolTable::getSymbolAttrName());
  });
  PlanDevicePartitionsPassOptions plan;
  plan.deviceCost = budget.deviceCost;
  plan.fragmentWeight = budget.fragmentWeight;
  PassManager partitions(host.getContext());
  partitions.addPass(createPlanDevicePartitionsPass(plan));
  partitions.addPass(createMaterializeDevicePartitionsPass());
  return partitions.run(*paired);
}
} // namespace vrc
