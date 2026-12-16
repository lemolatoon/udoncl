#include "VRC/Conversion/OpenCLDispatchSequence.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/Conversion/StaticKernelBinding.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <map>

using namespace mlir;

namespace vrc {
namespace {
namespace runtime = ::vrc::vrc;

constexpr StringLiteral inPlaceAttr = "vrc.opencl_in_place";
constexpr StringLiteral layoutAttr = "vrc.static_unity_buffer_layout_plan";

struct PhysicalStage {
  IntegerAttr texture, resource, capacity;
};

LogicalResult stageDispatch(runtime::DispatchOp dispatch, PhysicalStage stage,
                            int32_t instance, int32_t byteSize) {
  auto resources = dispatch.getResources();
  auto source = resources.front().getDefiningOp<runtime::AssignedBufferOp>();
  auto desc = dispatch.getDesc().getDefiningOp<runtime::DispatchDescCreateOp>();
  if (!desc)
    return dispatch.emitError(
        "in-place OpenCL launch requires a fixed descriptor");

  OpBuilder builder(dispatch);
  Location loc = dispatch.getLoc();
  Type eventType = dispatch.getEvent().getType();
  Type statusType = builder.getI32Type();

  auto temporary = runtime::AssignedBufferOp::create(
      builder, loc, source.getResult().getType(), stage.resource, stage.texture,
      stage.capacity, source.getFormatAttr());
  dispatch.getResourcesMutable().assign(
      ValueRange{source.getResult(), temporary.getResult()});
  dispatch->removeAttr(inPlaceAttr);
  dispatch->setAttr(kOpenCLDispatchSequenceAttr,
                    builder.getDenseI32ArrayAttr({instance, 0, 2}));
  SmallVector<Attribute> bindings{
      describeAssignedDispatchResource(builder, 0,
                                       builder.getStringAttr("read"),
                                       source.getResourceIdAttr()),
      describeAssignedDispatchResource(
          builder, 1, builder.getStringAttr("write"), stage.resource)};
  setTypedDispatchBindingSnapshot(dispatch, bindings, desc.getScalars(),
                                  builder);

  Block *issue = dispatch->getBlock();
  Block *finish = issue->splitBlock(std::next(Block::iterator(dispatch)));
  Block *copy = new Block;
  finish->getParent()->getBlocks().insert(Region::iterator(finish), copy);
  Value enqueueStatus = finish->addArgument(statusType, loc);
  builder.setInsertionPointToStart(finish);
  Value enqueueEvent =
      UnrealizedConversionCastOp::create(builder, loc, TypeRange{eventType},
                                         ValueRange{enqueueStatus})
          .getResult(0);
  dispatch.getEvent().replaceAllUsesWith(enqueueEvent);

  builder.setInsertionPointToEnd(issue);
  Value pending =
      UnrealizedConversionCastOp::create(builder, loc, TypeRange{statusType},
                                         ValueRange{dispatch.getEvent()})
          .getResult(0);
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  Value failed = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt,
                                       pending, zero);
  cf::CondBranchOp::create(builder, loc, failed, finish, ValueRange{pending},
                           copy, ValueRange{});

  builder.setInsertionPointToStart(copy);
  Value size = arith::ConstantIntOp::create(builder, loc, byteSize, 32);
  auto transfer = runtime::BufferCopyOp::create(
      builder, loc, eventType, temporary.getResult(), source.getResult(), zero,
      zero, size);
  transfer->setAttr(kOpenCLDispatchSequenceAttr,
                    builder.getDenseI32ArrayAttr({instance, 1, 2}));
  Value complete =
      UnrealizedConversionCastOp::create(builder, loc, TypeRange{statusType},
                                         ValueRange{transfer.getEvent()})
          .getResult(0);
  cf::BranchOp::create(builder, loc, finish, ValueRange{complete});
  return success();
}

struct StageInPlaceOpenCLDispatchesPass
    : PassWrapper<StageInPlaceOpenCLDispatchesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StageInPlaceOpenCLDispatchesPass)

  StringRef getArgument() const override {
    return "vrc-stage-in-place-opencl-dispatches";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                    runtime::VRCDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<runtime::DispatchOp> requests;
    int64_t nextInstance = 1;
    module.walk([&](runtime::DispatchOp dispatch) {
      if (dispatch->hasAttr(inPlaceAttr))
        requests.push_back(dispatch);
      if (auto part = dispatch->getAttrOfType<DenseI32ArrayAttr>(
              kOpenCLDispatchSequenceAttr);
          part && !part.empty())
        nextInstance = std::max(nextInstance, int64_t{part[0]} + 1);
    });
    if (requests.empty())
      return;

    Builder builder(&getContext());
    auto layout = module->getAttrOfType<DictionaryAttr>(layoutAttr);
    auto entries = layout ? layout.getAs<ArrayAttr>("buffers") : ArrayAttr();
    if (!entries) {
      module.emitError(
          "in-place OpenCL dispatch requires static Unity buffers");
      return signalPassFailure();
    }

    SmallVector<Attribute> buffers(entries.getValue());
    int64_t nextResource = 0, nextTexture = 1;
    for (Attribute raw : entries) {
      auto entry = cast<DictionaryAttr>(raw);
      nextResource = std::max(
          nextResource, entry.getAs<IntegerAttr>("resource_id").getInt() + 1);
      nextTexture = std::max(
          nextTexture, entry.getAs<IntegerAttr>("texture_id").getInt() + 1);
    }
    std::map<std::pair<int32_t, int32_t>, PhysicalStage> staging;
    for (runtime::DispatchOp dispatch : requests) {
      auto resources = dispatch.getResources();
      auto source =
          resources.size() == 2
              ? resources.front().getDefiningOp<runtime::AssignedBufferOp>()
              : runtime::AssignedBufferOp();
      auto output =
          resources.size() == 2
              ? resources.back().getDefiningOp<runtime::AssignedBufferOp>()
              : runtime::AssignedBufferOp();
      auto grid = dispatch.getGlobalSize();
      int64_t bytes = int64_t{grid[0]} * 4;
      if (!source || !output || !dispatch.getStaticResourceIndices().empty() ||
          source.getTextureId() != output.getTextureId() ||
          source.getResourceId() != output.getResourceId() || grid[1] != 1 ||
          grid[2] != 1 || bytes > source.getCapacityBytes() ||
          bytes > INT32_MAX || nextInstance > INT32_MAX ||
          nextResource > INT32_MAX || nextTexture > INT32_MAX) {
        dispatch.emitError("in-place OpenCL launch requires one statically "
                           "assigned buffer with a bounded update range");
        return signalPassFailure();
      }
      auto [slot, inserted] = staging.try_emplace(
          std::make_pair(source.getTextureId(), static_cast<int32_t>(bytes)));
      if (inserted) {
        PhysicalStage stage{builder.getI32IntegerAttr(nextTexture++),
                            builder.getI32IntegerAttr(nextResource++),
                            builder.getI64IntegerAttr(bytes)};
        slot->second = stage;
        buffers.push_back(builder.getDictionaryAttr({
            builder.getNamedAttr("buffer_id", stage.texture),
            builder.getNamedAttr("capacity_bytes", stage.capacity),
            builder.getNamedAttr("format", source.getFormatAttr()),
            builder.getNamedAttr(
                "heap_slot",
                builder.getStringAttr("__udoncl_buffer_" +
                                      std::to_string(stage.texture.getInt()))),
            builder.getNamedAttr("persistent", builder.getBoolAttr(true)),
            builder.getNamedAttr("public", builder.getBoolAttr(false)),
            builder.getNamedAttr("resource_id", stage.resource),
            builder.getNamedAttr("texture_id", stage.texture),
        }));
      }
      if (failed(stageDispatch(dispatch, slot->second, nextInstance++, bytes)))
        return signalPassFailure();
    }
    NamedAttrList updated(layout);
    updated.set("buffers", builder.getArrayAttr(buffers));
    for (StringRef name : {"planned_count", "additional_planned_count"})
      if (auto count = layout.getAs<IntegerAttr>(name))
        updated.set(name,
                    builder.getI32IntegerAttr(count.getInt() + staging.size()));
    module->setAttr(layoutAttr, updated.getDictionary(&getContext()));
  }
};

} // namespace

std::unique_ptr<Pass> createStageInPlaceOpenCLDispatchesPass() {
  return std::make_unique<StageInPlaceOpenCLDispatchesPass>();
}

} // namespace vrc
