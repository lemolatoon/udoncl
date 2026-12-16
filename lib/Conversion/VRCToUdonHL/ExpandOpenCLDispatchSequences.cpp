#include "VRC/Conversion/OpenCLDispatchSequence.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace vrc {
namespace {

constexpr StringLiteral sequenceAttr = "vrc.device_dispatch_sequence";
constexpr StringLiteral scratchAttr = "vrc.device_dispatch_scratch";

struct Part {
  func::FuncOp callee;
  DenseI32ArrayAttr arguments;
};

FailureOr<Value> assignScratch(ModuleOp module, OpBuilder &builder,
                               Location loc, DenseI32ArrayAttr shape) {
  constexpr StringLiteral inventoryName =
      "vrc.static_device_resource_inventory";
  constexpr StringLiteral assignmentsName = "vrc.unity_texture_assignments";
  auto inventory = module->getAttrOfType<DictionaryAttr>(inventoryName);
  auto assignments = module->getAttrOfType<DictionaryAttr>(assignmentsName);
  auto resources =
      inventory ? inventory.getAs<ArrayAttr>("resources") : nullptr;
  auto textures =
      assignments ? assignments.getAs<ArrayAttr>("assignments") : nullptr;
  if (!resources || !textures || shape.size() != 3 || shape[2] != 1 ||
      shape[0] < 1 || shape[0] > vrcgpu::gatherSurfaceExtent || shape[1] < 1 ||
      shape[1] > vrcgpu::gatherSurfaceExtent ||
      textures.size() >= INT32_MAX - 1)
    return emitError(loc, "Device dispatch scratch requires a static texture "
                          "inventory and a valid shape");

  int64_t nextResource = 0;
  for (Attribute entry : resources) {
    auto resource = dyn_cast<DictionaryAttr>(entry);
    auto id = resource ? resource.getAs<IntegerAttr>("resource_id") : nullptr;
    if (!id || id.getInt() < 0 || id.getInt() >= INT32_MAX)
      return emitError(loc,
                       "Device dispatch scratch has no available resource ID");
    nextResource = std::max(nextResource, id.getInt() + 1);
  }
  auto id = builder.getI32IntegerAttr(nextResource);
  auto texture = builder.getI32IntegerAttr(textures.size() + 1);
  auto capacity = builder.getI64IntegerAttr(int64_t{shape[0]} * shape[1] * 4);
  auto format = builder.getStringAttr("rgba8_unorm");
  SmallVector<NamedAttribute> fields{
      builder.getNamedAttr("resource_kind",
                           builder.getStringAttr("allocation")),
      builder.getNamedAttr("resource_id", id),
      builder.getNamedAttr("capacity_bytes", capacity),
      builder.getNamedAttr("format", format),
      builder.getNamedAttr("persistent", builder.getBoolAttr(true)),
      builder.getNamedAttr("public", builder.getBoolAttr(false)),
  };
  SmallVector<Attribute> newTextures(textures.getValue());
  fields.push_back(builder.getNamedAttr("texture_id", texture));
  newTextures.push_back(builder.getDictionaryAttr(fields));
  fields.pop_back();
  fields.push_back(
      builder.getNamedAttr("memory_flags", builder.getI64IntegerAttr(1)));
  fields.push_back(
      builder.getNamedAttr("usage", builder.getStringAttr("storage")));
  fields.push_back(builder.getNamedAttr(
      "compact_texture_shape",
      builder.getDenseI32ArrayAttr(shape.asArrayRef().take_front(2))));
  SmallVector<Attribute> newResources(resources.getValue());
  newResources.push_back(builder.getDictionaryAttr(fields));
  NamedAttrList updatedInventory(inventory), updatedAssignments(assignments);
  updatedInventory.set("resources", builder.getArrayAttr(newResources));
  updatedAssignments.set("assignments", builder.getArrayAttr(newTextures));
  module->setAttr(inventoryName,
                  updatedInventory.getDictionary(module.getContext()));
  module->setAttr(assignmentsName,
                  updatedAssignments.getDictionary(module.getContext()));

  // Each static enqueue site owns a texture the Host cannot bind directly.
  // Contiguous issue on the single in-order queue also makes reusing this
  // texture on a later visit to the same site safe.
  auto buffer = ::vrc::vrc::AssignedBufferOp::create(
      builder, loc, ::vrc::vrc::BufferType::get(module.getContext()), id,
      texture, capacity, format);
  buffer->setAttr(kOpenCLDispatchScratchAttr, builder.getUnitAttr());
  return UnrealizedConversionCastOp::create(builder, loc, builder.getI32Type(),
                                            buffer.getResult())
      .getResult(0);
}

LogicalResult expandSequence(ModuleOp module, func::FuncOp function,
                             ArrayAttr sequence, int32_t &nextInstance) {
  OpBuilder builder(module.getContext());
  Location loc = function.getLoc();
  Type statusType = builder.getI32Type();
  auto scratchShapes = function->getAttrOfType<ArrayAttr>(scratchAttr);
  if (!sequence || sequence.size() < 2 ||
      sequence.size() > kMaxOpenCLDispatchSequenceParts ||
      !function.isExternal() ||
      function.getResultTypes() != ArrayRef<Type>{statusType} ||
      (function->hasAttr(scratchAttr) && !scratchShapes) ||
      (scratchShapes && scratchShapes.size() + 1 != sequence.size()))
    return function.emitError("invalid logical Device dispatch sequence");

  SmallVector<Part> parts;
  for (Attribute element : sequence) {
    auto part = dyn_cast<DictionaryAttr>(element);
    auto symbol = part ? part.getAs<FlatSymbolRefAttr>("callee") : nullptr;
    auto positions =
        part ? part.getAs<DenseI32ArrayAttr>("arguments") : nullptr;
    auto callee = symbol ? module.lookupSymbol<func::FuncOp>(symbol) : nullptr;
    if (!callee || !callee->hasAttr("vrc.device_dispatch") ||
        callee.getResultTypes() != ArrayRef<Type>{statusType} || !positions ||
        positions.size() != callee.getNumArguments())
      return function.emitError("invalid Device dispatch sequence part");
    for (auto [index, position] : llvm::enumerate(positions.asArrayRef()))
      if (!(position < 0 && scratchShapes &&
            -int64_t{position} <= scratchShapes.size() &&
            callee.getArgumentTypes()[index] == statusType) &&
          (position < 0 || position >= function.getNumArguments() ||
           callee.getArgumentTypes()[index] !=
               function.getArgumentTypes()[position]))
        return function.emitError("invalid Device dispatch sequence argument");
    parts.push_back({callee, positions});
  }

  // Stay in the original enqueue function, where the resource analysis can
  // trace physical-token operands to the public cl_mem before it was resolved.
  auto uses = SymbolTable::getSymbolUses(function, module);
  if (!uses)
    return function.emitError("cannot resolve Device dispatch sequence calls");
  SmallVector<func::CallOp> callers;
  for (auto use : *uses) {
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call || call.getCallee() != function.getSymName())
      return function.emitError(
          "Device dispatch sequence requires direct calls");
    callers.push_back(call);
  }

  for (auto call : callers) {
    if (nextInstance == INT32_MAX)
      return call.emitError("too many Device dispatch sequence instances");
    int32_t instance = nextInstance++;
    SmallVector<Value> inputs(call.getOperands());
    SmallVector<Value> scratch;
    if (scratchShapes) {
      builder.setInsertionPoint(call);
      for (Attribute shape : scratchShapes) {
        auto dense = dyn_cast<DenseI32ArrayAttr>(shape);
        if (!dense)
          return function.emitError("invalid Device dispatch scratch shape");
        FailureOr<Value> assigned = assignScratch(module, builder, loc, dense);
        if (failed(assigned))
          return failure();
        scratch.push_back(*assigned);
      }
    }
    Block *current = call->getBlock();
    Block *finish = current->splitBlock(std::next(Block::iterator(call)));
    Value status = finish->addArgument(statusType, loc);
    call.getResult(0).replaceAllUsesWith(status);
    call.erase();

    for (auto [index, part] : llvm::enumerate(parts)) {
      builder.setInsertionPointToEnd(current);
      SmallVector<Value> arguments;
      for (int32_t position : part.arguments.asArrayRef())
        arguments.push_back(position < 0 ? scratch[-int64_t{position} - 1]
                                         : inputs[position]);
      auto dispatch =
          func::CallOp::create(builder, loc, part.callee, arguments);
      dispatch->setAttr(
          kOpenCLDispatchSequenceAttr,
          builder.getDenseI32ArrayAttr({instance, static_cast<int32_t>(index),
                                        static_cast<int32_t>(parts.size())}));
      Value pending = dispatch.getResult(0);
      if (index + 1 == parts.size()) {
        cf::BranchOp::create(builder, loc, finish, ValueRange{pending});
        continue;
      }
      // The Blit completes at issue. Abort the remaining output commands on
      // a negative status, with one final enqueue result in the C runtime.
      Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
      Value failed = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::slt, pending, zero);
      auto *next = new Block;
      finish->getParent()->getBlocks().insert(Region::iterator(finish), next);
      cf::CondBranchOp::create(builder, loc, failed, finish,
                               ValueRange{pending}, next, ValueRange{});
      current = next;
    }
  }
  function.erase();
  return success();
}

class ExpandOpenCLDispatchSequencesPass
    : public PassWrapper<ExpandOpenCLDispatchSequencesPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      ExpandOpenCLDispatchSequencesPass)

  StringRef getArgument() const override {
    return "vrc-expand-opencl-dispatch-sequences";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                    func::FuncDialect, ::vrc::vrc::VRCDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    int32_t nextInstance = 1;
    for (auto function :
         llvm::make_early_inc_range(module.getOps<func::FuncOp>()))
      if (auto sequence = function->getAttr(sequenceAttr);
          sequence &&
          failed(expandSequence(module, function, dyn_cast<ArrayAttr>(sequence),
                                nextInstance)))
        return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createExpandOpenCLDispatchSequencesPass() {
  return std::make_unique<ExpandOpenCLDispatchSequencesPass>();
}

} // namespace vrc
