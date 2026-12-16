#include "VRC/Conversion/DeviceTextureLayout.h"
#include "DeviceTextureTranspose.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <optional>

using namespace mlir;

namespace vrc {

std::pair<int32_t, int32_t>
defaultGatherTextureShape(int64_t words, ArrayRef<int32_t> grid,
                          ArrayRef<int32_t> textureShape, int32_t rowPitch) {
  if (!textureShape.empty())
    return {textureShape[0], textureShape[1]};
  if (rowPitch)
    return {rowPitch,
            static_cast<int32_t>(llvm::divideCeil(words, int64_t{rowPitch}))};
  if (grid[0] <= 8192 && grid[1] <= 8192 && int64_t{grid[0]} * grid[1] >= words)
    return {grid[0], grid[1]};
  int32_t width = std::min<int64_t>(words, 8192);
  return {width, static_cast<int32_t>(llvm::divideCeil(words, int64_t{width}))};
}

namespace {
namespace runtime = ::vrc::vrc;

using texturelayout::KernelBindings;
using texturelayout::TextureBinding;

TextureBinding getTextureBinding(Value resource, unsigned texelWords) {
  while (auto cast = resource.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() != 1)
      return {};
    resource = cast.getInputs().front();
  }
  if (auto assigned = resource.getDefiningOp<runtime::AssignedBufferOp>())
    return {static_cast<int32_t>(assigned.getTextureId()), 0};
  if (auto tensor = resource.getDefiningOp<runtime::StaticBufferOp>();
      tensor && texelWords) {
    // Immutable texture payloads use canonical rows of up to 8192 words.
    int64_t words = llvm::divideCeil(tensor.getByteSize(), int64_t{4});
    int64_t pitch = llvm::alignTo(std::min<int64_t>(words, 8192), texelWords);
    return {0, static_cast<int32_t>(pitch)};
  }
  return {};
}

KernelBindings getKernelBindings(ModuleOp host, unsigned texelWords) {
  KernelBindings bindings;
  host.walk([&](runtime::DispatchOp dispatch) {
    SmallVector<TextureBinding> resources;
    for (Value resource : dispatch.getResources())
      resources.push_back(getTextureBinding(resource, texelWords));
    // A separate segment carries token-selected immutable tensors. Those
    // dispatches keep their established addressing.
    if (!dispatch.getStaticResourceIndices().empty())
      resources.push_back({});
    bindings[dispatch.getKernelId()].push_back(std::move(resources));
  });
  return bindings;
}

using SurfaceMap = llvm::DenseMap<int32_t, DeviceTextureSurface *>;

llvm::DenseSet<int32_t> getFixedTextures(ModuleOp host, unsigned texelWords) {
  llvm::DenseSet<int32_t> fixed;
  llvm::DenseSet<int32_t> persistent;
  if (auto lifetime = host->getAttrOfType<DictionaryAttr>(
          "vrc.static_device_resource_persistence"))
    if (auto resources = lifetime.getAs<ArrayAttr>("resources"))
      for (auto raw : resources) {
        auto resource = dyn_cast<DictionaryAttr>(raw);
        if (!resource)
          continue;
        auto retained = resource.getAs<BoolAttr>("persistent");
        auto id = resource.getAs<IntegerAttr>("resource_id");
        auto roots = resource.getAs<ArrayAttr>("observed_roots");
        auto allocation = resource.getAs<FlatSymbolRefAttr>("allocation_root");
        // Static Host recovery can keep a C handle in a global cell even
        // when its complete lifetime is inside one export. Only actual
        // cross-export use, or missing lifetime evidence, pins that cell.
        bool localLifetime =
            roots && roots.size() == 1 && allocation && roots[0] == allocation;
        if (id && retained && retained.getValue() && !localLifetime)
          persistent.insert(id.getInt());
      }
  host.walk([&](runtime::AssignedBufferOp buffer) {
    if (persistent.contains(buffer.getResourceId()))
      fixed.insert(buffer.getTextureId());
  });
  host.walk([&](Operation *operation) {
    if (!isa<runtime::BufferUploadOp, runtime::BufferReadbackOp,
             runtime::BufferCopyOp, runtime::BufferFillOp>(operation))
      return;
    for (Value operand : operation->getOperands())
      if (isa<runtime::BufferType>(operand.getType())) {
        TextureBinding binding = getTextureBinding(operand, texelWords);
        if (!binding.immutablePitch)
          fixed.insert(binding.mutableId);
      }
  });
  return fixed;
}

struct KernelLayout {
  gpu::GPUFuncOp kernel;
  SmallVector<int32_t> inputPitches;
  int32_t targetWidth;
  SmallVector<int32_t> targets;
  bool complete;
};

FailureOr<std::optional<KernelLayout>>
getKernelLayout(gpu::GPUFuncOp kernel,
                ArrayRef<SmallVector<TextureBinding>> dispatches,
                const SurfaceMap &surfaces) {
  if (dispatches.empty() || !kernel->hasAttr("vrc.gather_proven") ||
      kernel->hasAttr("vrc.device_partition_texture_shape"))
    return std::optional<KernelLayout>();

  unsigned bufferCount =
      llvm::count_if(kernel.getArgumentTypes(),
                     [](Type type) { return isa<MemRefType>(type); });
  if (bufferCount < 2)
    return std::optional<KernelLayout>();
  unsigned output = bufferCount - 1;
  auto words = kernel->getAttrOfType<IntegerAttr>("vrc.words");
  if (!words)
    return std::optional<KernelLayout>();

  // Keep the prior addressing of legacy clipped launches. A synthesized
  // producer can also declare a padded domain when all non-padding writes
  // fit the assigned texture. Its launch extent is still used by the shader.
  bool clipped = false;
  auto live =
      kernel->getAttrOfType<IntegerAttr>("vrc.gather_logical_output_words");
  for (const auto &dispatch : dispatches) {
    auto target = dispatch.size() == bufferCount
                      ? surfaces.lookup(dispatch[output].mutableId)
                      : nullptr;
    if (!target || int64_t{target->width} * target->height >= words.getInt())
      continue;
    if (kernel->hasAttr("vrc.synthesized_kernel") &&
        (!live || !live.getType().isInteger(32) || live.getInt() <= 0 ||
         live.getInt() > target->capacityBytes / 4 ||
         live.getInt() > int64_t{target->width} * target->height)) {
      kernel.emitError("assigned output texture ")
          << target->id << " of kernel @" << kernel.getName() << " holds "
          << target->capacityBytes << " bytes in a " << target->width << "x"
          << target->height << " surface for "
          << (live ? live.getInt() : words.getInt()) << " output words";
      return failure();
    }
    clipped = true;
  }
  if (clipped)
    return std::optional<KernelLayout>();

  KernelLayout result{kernel, SmallVector<int32_t>(output), 0, {}, true};
  SmallVector<bool> singleRow(output, false);
  for (const auto &dispatch : dispatches) {
    if (dispatch.size() != bufferCount) {
      result.complete = false;
      continue;
    }
    for (auto [index, binding] : llvm::enumerate(dispatch)) {
      auto surface = surfaces.lookup(binding.mutableId);
      bool isOutput = index == output;
      int32_t pitch = surface ? surface->width : binding.immutablePitch;
      if (!pitch || (isOutput && !surface)) {
        result.complete = false;
        continue;
      }
      int32_t &selected =
          isOutput ? result.targetWidth : result.inputPitches[index];
      // Canonical immutable textures narrower than their maximum pitch have
      // one row. Among equal pitches remember whether every binding is flat.
      bool oneRow = surface ? surface->height == 1 : pitch < 8192;
      if (!selected) {
        selected = pitch;
        if (!isOutput)
          singleRow[index] = oneRow;
      } else if (!isOutput && selected == pitch) {
        singleRow[index] = singleRow[index] && oneRow;
      } else if (selected != pitch) {
        auto buffer = cast<MemRefType>(kernel.getArgumentTypes()[index]);
        int32_t narrower = std::min(selected, pitch);
        bool narrowerSingleRow =
            !isOutput && (pitch < selected ? oneRow : singleRow[index]);
        // A larger pitch gives every in-range word of a narrower, single
        // row the same (x,0) address. Out-of-range coordinates still read
        // zero from that row. A proven first-row-only read is also invariant,
        // even when both surfaces have more rows.
        if (isOutput ||
            (!narrowerSingleRow && buffer.getNumElements() > narrower)) {
          kernel.emitError(
              "dispatches bind incompatible physical texture pitches "
              "for buffer argument ")
              << index << ": " << selected << " and " << pitch << " in "
              << kernel.getName();
          return failure();
        }
        if (pitch > selected) {
          selected = pitch;
          singleRow[index] = oneRow;
        }
      }
      if (isOutput)
        result.targets.push_back(binding.mutableId);
    }
  }
  return std::optional<KernelLayout>(std::move(result));
}

/// Remove texture padding without changing the order or capacity of any
/// buffer. An output shader uses a single pitch, so all textures written by
/// the same kernel must agree. A narrowed input is safe for every consumer
/// when all the addresses that consumer can read still fit on row zero.
// Preserve the existing shader geometry for fixed buffers if its addressing
// agrees on every live word and any excess fragments touch only padding.
bool keepsExistingAddresses(ModuleOp device, const KernelLayout &layout,
                            ArrayRef<SmallVector<TextureBinding>> dispatches,
                            const SurfaceMap &surfaces,
                            const llvm::DenseSet<int32_t> &fixed,
                            unsigned texelWords, int64_t words) {
  if (!llvm::all_of(dispatches, [&](const auto &dispatch) {
        return llvm::all_of(dispatch, [&](TextureBinding binding) {
          auto surface = surfaces.lookup(binding.mutableId);
          return binding.immutablePitch ||
                 (surface &&
                  (surface->fixedGeometry || fixed.contains(surface->id)));
        });
      }))
    return false;
  auto grid =
      layout.kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
  auto shape = device->getAttrOfType<DenseI32ArrayAttr>("vrc.texture_shape");
  auto pitch = device->getAttrOfType<IntegerAttr>("vrc.texture_row_pitch");
  if (!grid || grid.size() != 3 || (shape && shape.size() != 2))
    return false;
  auto [width, height] = defaultGatherTextureShape(words, grid.asArrayRef(),
                                                   shape ? shape.asArrayRef()
                                                         : ArrayRef<int32_t>(),
                                                   pitch ? pitch.getInt() : 0);
  if (!shape && !pitch && height == 1)
    width = llvm::alignTo(width, texelWords);
  if (width != layout.targetWidth &&
      words > std::min(width, layout.targetWidth))
    return false;
  if (!llvm::all_of(layout.targets, [&](int32_t id) {
        return surfaces.lookup(id)->capacityBytes <= words * 4;
      }))
    return false;
  auto kernel = layout.kernel;
  for (auto [index, planned] : llvm::enumerate(layout.inputPitches)) {
    auto type = cast<MemRefType>(kernel.getArgumentTypes()[index]);
    int64_t elements = type.getNumElements();
    int64_t oldPitch =
        pitch ? pitch.getInt()
              : (elements == words ? width : std::min<int64_t>(elements, 8192));
    if (planned != oldPitch &&
        (oldPitch % texelWords != 0 ||
         elements > std::min<int64_t>(planned, oldPitch)))
      return false;
  }
  return true;
}

void compactSurfaces(MutableArrayRef<DeviceTextureSurface> surfaces,
                     const KernelBindings &bindings,
                     ArrayRef<KernelLayout> layouts, unsigned texelWords,
                     const llvm::DenseSet<int32_t> &fixed) {
  llvm::DenseMap<int32_t, int64_t> outputWords;
  llvm::DenseMap<int32_t, int64_t> inputWords;
  llvm::DenseSet<int32_t> plannedKernels;
  llvm::EquivalenceClasses<int32_t> outputGroups;
  for (const auto &surface : surfaces)
    outputGroups.insert(surface.id);
  for (const KernelLayout &layout : layouts) {
    if (!layout.complete)
      continue;
    int32_t id =
        layout.kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id").getInt();
    int64_t words =
        layout.kernel->getAttrOfType<IntegerAttr>("vrc.words").getInt();
    plannedKernels.insert(id);
    for (int32_t target : layout.targets) {
      outputWords[target] = std::max(outputWords[target], words);
      outputGroups.unionSets(layout.targets.front(), target);
    }
    auto kernel = layout.kernel;
    const auto &dispatches = bindings.find(id)->second;
    for (const auto &dispatch : dispatches)
      for (auto [index, binding] :
           llvm::enumerate(ArrayRef<TextureBinding>(dispatch).drop_back())) {
        if (!binding.mutableId)
          continue;
        auto type = cast<MemRefType>(kernel.getArgumentTypes()[index]);
        int64_t &required = inputWords[binding.mutableId];
        required = std::max(required, type.getNumElements());
      }
  }

  // A kernel with an opaque layout pins every known texture it uses. A
  // token-selected mutable texture could be any texture, so it pins them all.
  llvm::DenseSet<int32_t> eligible;
  llvm::DenseSet<int32_t> pinned;
  for (const auto &[id, dispatches] : bindings)
    for (const auto &dispatch : dispatches)
      for (TextureBinding binding : dispatch)
        if (!binding.immutablePitch)
          (plannedKernels.contains(id) ? eligible : pinned)
              .insert(binding.mutableId);
  if (pinned.contains(0) || fixed.contains(0))
    return;

  llvm::DenseSet<int32_t> pinnedWidths;
  llvm::DenseMap<int32_t, int32_t> compactWidths;
  for (auto &surface : surfaces) {
    int32_t group = outputGroups.getLeaderValue(surface.id);
    if (surface.fixedGeometry || fixed.contains(surface.id) ||
        !eligible.contains(surface.id) || pinned.contains(surface.id)) {
      pinnedWidths.insert(group);
      continue;
    }
    int64_t capacityWords = llvm::divideCeil(surface.capacityBytes, int64_t{4});
    int64_t required = std::max({outputWords.lookup(surface.id),
                                 inputWords.lookup(surface.id), capacityWords});
    surface.height = std::min<int64_t>(
        surface.height, llvm::divideCeil(required, int64_t{surface.width}));
    int64_t rowWords = llvm::alignTo(required, texelWords);
    if (surface.height != 1 || rowWords > surface.width) {
      pinnedWidths.insert(group);
      continue;
    }
    int32_t &width = compactWidths[group];
    width = std::max(width, static_cast<int32_t>(rowWords));
  }

  for (auto &surface : surfaces) {
    int32_t group = outputGroups.getLeaderValue(surface.id);
    if (!pinnedWidths.contains(group))
      surface.width = compactWidths.lookup(group);
  }
}
struct PlanDeviceTextureLayoutsPass
    : PassWrapper<PlanDeviceTextureLayoutsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanDeviceTextureLayoutsPass)

  PlanDeviceTextureLayoutsPass(ModuleOp host, KernelBindings bindings,
                               MutableArrayRef<DeviceTextureSurface> surfaces,
                               bool captureDeviceOutputs)
      : host(host), bindings(std::move(bindings)), surfaces(surfaces),
        captureDeviceOutputs(captureDeviceOutputs) {}

  StringRef getArgument() const final {
    return "vrc-plan-device-texture-layouts";
  }
  StringRef getDescription() const final {
    return "Plan physical texture addressing for proven Device dispatches";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<vrcgpu::VRCGPUDialect>();
  }

  void runOnOperation() override {
    ModuleOp device = getOperation();
    device.walk([](gpu::GPUFuncOp kernel) {
      kernel->removeAttr("vrc.planned_input_texture_transposes");
      kernel->removeAttr("vrc.planned_output_texture_transpose");
    });
    Builder builder(device.getContext());
    SurfaceMap byId;
    for (auto &surface : surfaces)
      byId.try_emplace(surface.id, &surface);

    SmallVector<KernelLayout> layouts;
    WalkResult planned = device.walk([&](gpu::GPUFuncOp kernel) {
      auto id = kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id");
      auto uses = id ? bindings.find(id.getInt()) : bindings.end();
      if (uses == bindings.end())
        return WalkResult::advance();
      auto plan = getKernelLayout(kernel, uses->second, byId);
      if (failed(plan))
        return WalkResult::interrupt();
      if (*plan)
        layouts.push_back(std::move(**plan));
      return WalkResult::advance();
    });
    if (planned.wasInterrupted())
      return signalPassFailure();

    auto programFormat = device->getAttrOfType<StringAttr>("vrc.texel_format");
    unsigned programTexelWords = vrcgpu::gatherTexelWords(
        programFormat ? programFormat.getValue() : "rgba8_unorm");
    if (!programTexelWords) {
      device.emitError("unsupported texture layout format");
      return signalPassFailure();
    }
    auto fixed = getFixedTextures(host, programTexelWords);
    compactSurfaces(surfaces, bindings, layouts, programTexelWords, fixed);

    for (KernelLayout &layout : layouts) {
      if (layout.complete) {
        auto id = layout.kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id");
        auto updated = getKernelLayout(
            layout.kernel, bindings.find(id.getInt())->second, byId);
        if (failed(updated))
          return signalPassFailure();
        if (!*updated || !(*updated)->complete) {
          layout.kernel.emitError(
              "texture compaction invalidated a proven layout");
          return signalPassFailure();
        }
        layout = std::move(**updated);
      }
      auto kernel = layout.kernel;
      auto words = kernel->getAttrOfType<IntegerAttr>("vrc.words");
      auto ownFormat = kernel->getAttrOfType<StringAttr>("vrc.texel_format");
      auto format = ownFormat ? ownFormat : programFormat;
      unsigned texelWords =
          vrcgpu::gatherTexelWords(format ? format.getValue() : "rgba8_unorm");
      int32_t height = 0;
      for (int32_t target : layout.targets) {
        const auto &surface = *byId.lookup(target);
        if (!words || !texelWords ||
            int64_t{surface.width} * surface.height < words.getInt()) {
          kernel.emitError("assigned output texture ")
              << target << " of kernel @" << kernel.getName() << " holds "
              << surface.capacityBytes << " bytes in a " << surface.width << "x"
              << surface.height << " surface for "
              << (words ? words.getInt() : 0) << " output words";
          return signalPassFailure();
        }
        if (surface.capacityBytes > words.getInt() * 4 &&
            words.getInt() % texelWords != 0) {
          kernel.emitError("kernel output ends inside a texel shared by other "
                           "words of the assigned buffer");
          return signalPassFailure();
        }
        height = std::max(height, surface.height);
      }
      if (!layout.complete)
        continue;
      auto id = kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id");
      if (keepsExistingAddresses(device, layout,
                                 bindings.find(id.getInt())->second, byId,
                                 fixed, texelWords, words.getInt()))
        continue;
      kernel->setAttr(
          "vrc.planned_output_texture_shape",
          builder.getDenseI32ArrayAttr({layout.targetWidth, height}));
      kernel->setAttr("vrc.planned_input_texture_pitches",
                      builder.getDenseI32ArrayAttr(layout.inputPitches));
    }
    if (!captureDeviceOutputs)
      texturelayout::planPrivateTextureTransposes(host, device, bindings,
                                                  surfaces, fixed);
  }

  ModuleOp host;
  KernelBindings bindings;
  MutableArrayRef<DeviceTextureSurface> surfaces;
  bool captureDeviceOutputs;
};
} // namespace

LogicalResult
planDeviceTextureLayouts(ModuleOp host, ModuleOp device,
                         MutableArrayRef<DeviceTextureSurface> surfaces,
                         bool captureDeviceOutputs) {
  if (surfaces.empty())
    return success();
  auto format = device->getAttrOfType<StringAttr>("vrc.texel_format");
  unsigned texelWords =
      vrcgpu::gatherTexelWords(format ? format.getValue() : "rgba8_unorm");
  PassManager manager(device.getContext());
  manager.addPass(std::make_unique<PlanDeviceTextureLayoutsPass>(
      host, getKernelBindings(host, texelWords), surfaces,
      captureDeviceOutputs));
  return manager.run(device);
}

} // namespace vrc
