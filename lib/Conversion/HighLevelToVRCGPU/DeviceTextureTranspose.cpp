#include "DeviceTextureTranspose.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace vrc::texturelayout {
namespace {
namespace runtime = ::vrc::vrc;
constexpr int64_t estimatedLineWords = 16;

Value stripIndexCasts(Value value) {
  auto fullWord = [](Type type) {
    return type.isIndex() || type.isInteger(32);
  };
  while (auto *op = value.getDefiningOp()) {
    if (!isa<arith::IndexCastOp, arith::IndexCastUIOp>(op) ||
        !fullWord(value.getType()) || !fullWord(op->getOperand(0).getType()))
      break;
    value = op->getOperand(0);
  }
  return value;
}

std::optional<int64_t> integerConstant(Value value) {
  IntegerAttr constant;
  if (matchPattern(stripIndexCasts(value), m_Constant(&constant)))
    return constant.getInt();
  return std::nullopt;
}

bool globalId(Value value, gpu::Dimension dimension) {
  auto id = stripIndexCasts(value).getDefiningOp<gpu::GlobalIdOp>();
  return id && id.getDimension() == dimension;
}

bool linearId(Value value, ArrayRef<int32_t> grid) {
  value = stripIndexCasts(value);
  if (grid[1] == 1)
    return globalId(value, gpu::Dimension::x);
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  auto linear = [&](Value x, Value rowStart) {
    auto row = stripIndexCasts(rowStart).getDefiningOp<arith::MulIOp>();
    return globalId(x, gpu::Dimension::x) && row &&
           ((globalId(row.getLhs(), gpu::Dimension::y) &&
             integerConstant(row.getRhs()) == grid[0]) ||
            (globalId(row.getRhs(), gpu::Dimension::y) &&
             integerConstant(row.getLhs()) == grid[0]));
  };
  return linear(add.getLhs(), add.getRhs()) ||
         linear(add.getRhs(), add.getLhs());
}

int64_t elementCount(vrcgpu::TextureTransposeAttr layout) {
  return int64_t{layout.getRows()} * layout.getColumns();
}

// Every surviving use must deliver this value directly to a Device dispatch
// or only move its handle. An upload, copy, readback or opaque call pins it.
bool isDispatchOnly(Value buffer, llvm::DenseSet<Value> &seen) {
  if (!seen.insert(buffer).second)
    return true;
  for (Operation *user : buffer.getUsers()) {
    if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user)) {
      if (cast.getNumOperands() != 1 || cast.getNumResults() != 1 ||
          !isDispatchOnly(cast.getResult(0), seen))
        return false;
    } else if (auto dispatch = dyn_cast<runtime::DispatchOp>(user)) {
      if (!llvm::is_contained(dispatch.getResources(), buffer))
        return false;
    } else if (!isa<runtime::BufferReleaseOp>(user)) {
      return false;
    }
  }
  return true;
}

struct Use {
  gpu::GPUFuncOp kernel;
  unsigned argument;
  bool output;
  int64_t sites;
};

struct Candidate {
  int64_t words;
  SmallVector<Use> uses;
  bool closed = true;
};

llvm::DenseMap<int32_t, Candidate>
getClosedCandidates(ModuleOp host, ArrayRef<DeviceTextureSurface> surfaces) {
  llvm::DenseMap<int32_t, Candidate> result;
  auto readiness = host->getAttrOfType<DictionaryAttr>(
      "vrc.static_unity_resource_lowering_readiness");
  auto applied = readiness ? readiness.getAs<BoolAttr>("applied") : BoolAttr();
  auto plan = host->getAttrOfType<DictionaryAttr>(
      "vrc.static_unity_buffer_layout_plan");
  auto buffers = plan ? plan.getAs<ArrayAttr>("buffers") : ArrayAttr();
  if (!applied || !applied.getValue() || !buffers)
    return result;

  llvm::DenseSet<int32_t> privateIds;
  for (Attribute raw : buffers) {
    auto buffer = dyn_cast<DictionaryAttr>(raw);
    auto visible = buffer ? buffer.getAs<BoolAttr>("public") : BoolAttr();
    auto texture =
        buffer ? buffer.getAs<IntegerAttr>("texture_id") : IntegerAttr();
    if (visible && !visible.getValue() && texture)
      privateIds.insert(texture.getInt());
  }
  for (const auto &surface : surfaces)
    if (!surface.fixedGeometry && privateIds.contains(surface.id) &&
        surface.capacityBytes % 4 == 0)
      result.try_emplace(surface.id, Candidate{surface.capacityBytes / 4, {}});
  host.walk([&](runtime::AssignedBufferOp buffer) {
    auto found = result.find(buffer.getTextureId());
    if (found == result.end())
      return;
    llvm::DenseSet<Value> seen;
    if (!isDispatchOnly(buffer.getResult(), seen))
      found->second.closed = false;
  });
  return result;
}

bool fullInvariantProducer(Use use, int64_t words) {
  auto kernelWords = use.kernel->getAttrOfType<IntegerAttr>("vrc.words");
  if (!kernelWords || kernelWords.getInt() != words ||
      use.kernel->hasAttr("vrc.output_granule") ||
      use.kernel->hasAttr("vrc.argument_bounds"))
    return false;
  bool invariant = true;
  use.kernel.walk([&](memref::LoadOp load) {
    invariant &= load.getIndices().size() == 1 &&
                 integerConstant(load.getIndices()[0]).has_value();
  });
  return invariant;
}

// Compare the number of 16-word cache lines touched by adjacent fragment
// words. Sampling a fixed number of groups bounds planning time for large
// buffers. Every selected read becomes contiguous, the minimum in this
// model; tiling cannot improve that footprint for these consumers.
int64_t readSavings(vrcgpu::TextureTransposeAttr layout) {
  constexpr int64_t maxSamples = 32;
  int64_t words = elementCount(layout);
  int64_t groups = llvm::divideCeil(words, estimatedLineWords);
  int64_t samples = std::min(groups, maxSamples);
  int64_t savings = 0;
  for (int64_t sample = 0; sample < samples; ++sample) {
    int64_t first = (sample * groups / samples) * estimatedLineWords;
    llvm::SmallDenseSet<int64_t, estimatedLineWords> lines;
    for (int64_t i = first; i < std::min(first + estimatedLineWords, words);
         ++i) {
      int64_t baseline =
          i % layout.getRows() * layout.getColumns() + i / layout.getRows();
      lines.insert(baseline / estimatedLineWords);
    }
    savings += lines.size() - 1;
  }
  return savings * groups / samples;
}

void assignInputLayout(Builder &builder, Use use,
                       vrcgpu::TextureTransposeAttr layout) {
  auto name = "vrc.planned_input_texture_transposes";
  auto existing = use.kernel->getAttrOfType<ArrayAttr>(name);
  auto pitches = use.kernel->getAttrOfType<DenseI32ArrayAttr>(
      "vrc.planned_input_texture_pitches");
  SmallVector<Attribute> inputs(pitches.size(), builder.getUnitAttr());
  if (existing)
    inputs.assign(existing.begin(), existing.end());
  inputs[use.argument] = layout;
  use.kernel->setAttr(name, builder.getArrayAttr(inputs));
}
} // namespace

vrcgpu::TextureTransposeAttr matchTransposedRead(Value address,
                                                 ArrayRef<int32_t> grid) {
  if (grid.size() != 3 || grid[0] <= 0 || grid[1] <= 0 || grid[2] != 1)
    return {};
  auto add = stripIndexCasts(address).getDefiningOp<arith::AddIOp>();
  if (!add)
    return {};
  auto match = [&](Value rowBase,
                   Value column) -> vrcgpu::TextureTransposeAttr {
    auto scale = stripIndexCasts(rowBase).getDefiningOp<arith::MulIOp>();
    auto quotient = stripIndexCasts(column).getDefiningOp<arith::DivUIOp>();
    if (!scale || !quotient || !linearId(quotient.getLhs(), grid))
      return {};
    auto rem = stripIndexCasts(scale.getLhs()).getDefiningOp<arith::RemUIOp>();
    auto columns = integerConstant(scale.getRhs());
    if (!rem) {
      rem = stripIndexCasts(scale.getRhs()).getDefiningOp<arith::RemUIOp>();
      columns = integerConstant(scale.getLhs());
    }
    auto rows = integerConstant(quotient.getRhs());
    if (!rem || !rows || !columns || *rows <= 1 || *columns <= 1 ||
        *rows > vrcgpu::gatherMaxWords || *columns > vrcgpu::gatherMaxWords ||
        !linearId(rem.getLhs(), grid) ||
        integerConstant(rem.getRhs()) != rows ||
        *rows * *columns != int64_t{grid[0]} * grid[1])
      return {};
    return vrcgpu::TextureTransposeAttr::get(address.getContext(), *rows,
                                             *columns);
  };
  if (auto layout = match(add.getLhs(), add.getRhs()))
    return layout;
  return match(add.getRhs(), add.getLhs());
}

void planPrivateTextureTransposes(ModuleOp host, ModuleOp device,
                                  const KernelBindings &bindings,
                                  ArrayRef<DeviceTextureSurface> surfaces,
                                  const llvm::DenseSet<int32_t> &fixed) {
  auto candidates = getClosedCandidates(host, surfaces);
  if (candidates.empty() || fixed.contains(0))
    return;
  // An unresolved resource token can name any mutable texture.
  for (const auto &[id, dispatches] : bindings)
    for (const auto &dispatch : dispatches)
      for (TextureBinding binding : dispatch)
        if (!binding.mutableId && !binding.immutablePitch)
          return;

  llvm::DenseMap<int32_t, gpu::GPUFuncOp> planned;
  device.walk([&](gpu::GPUFuncOp kernel) {
    auto id = kernel->getAttrOfType<IntegerAttr>("vrc.kernel_id");
    if (id && kernel->hasAttr("vrc.planned_output_texture_shape"))
      planned.try_emplace(id.getInt(), kernel);
  });

  for (const auto &[id, dispatches] : bindings) {
    auto kernel = planned.lookup(id);
    size_t slots = 0;
    for (const auto &dispatch : dispatches)
      slots = std::max(slots, dispatch.size());
    for (unsigned argument = 0; argument < slots; ++argument) {
      const auto &first = dispatches.front();
      int32_t origin = argument < first.size() ? first[argument].mutableId : 0;
      // The same shader argument cannot select different permutations
      // depending on which Host call reused it.
      bool fixed =
          kernel && origin && llvm::all_of(dispatches, [&](const auto &site) {
            return argument < site.size() && site[argument].mutableId == origin;
          });
      if (fixed) {
        auto candidate = candidates.find(origin);
        if (candidate != candidates.end())
          candidate->second.uses.push_back(
              {kernel, argument, argument + 1 == first.size(),
               static_cast<int64_t>(dispatches.size())});
        continue;
      }
      for (const auto &site : dispatches)
        if (argument < site.size())
          if (auto candidate = candidates.find(site[argument].mutableId);
              candidate != candidates.end())
            candidate->second.closed = false;
    }
  }

  Builder builder(device.getContext());
  for (const auto &[id, candidate] : candidates) {
    if (!candidate.closed || fixed.contains(id))
      continue;
    int64_t producerSites = 0;
    int64_t readSites = 0;
    vrcgpu::TextureTransposeAttr shape;
    bool compatible = llvm::all_of(candidate.uses, [&](Use use) {
      auto type =
          dyn_cast<MemRefType>(use.kernel.getArgumentTypes()[use.argument]);
      if (!type || !type.hasStaticShape() ||
          type.getNumElements() != candidate.words)
        return false;
      if (use.output) {
        producerSites += use.sites;
        return fullInvariantProducer(use, candidate.words);
      }
      auto grid =
          use.kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
      unsigned count = 0;
      auto walked = use.kernel.walk([&](memref::LoadOp load) {
        if (load.getMemRef() != use.kernel.getArgument(use.argument))
          return WalkResult::advance();
        if (!grid || load.getIndices().size() != 1)
          return WalkResult::interrupt();
        auto layout =
            matchTransposedRead(load.getIndices().front(), grid.asArrayRef());
        if (!layout || (shape && layout != shape) ||
            elementCount(layout) != candidate.words ||
            load->getBlock() != &use.kernel.getBody().front())
          return WalkResult::interrupt();
        shape = layout;
        ++count;
        return WalkResult::advance();
      });
      readSites += count * use.sites;
      return !walked.wasInterrupted() && count > 0;
    });
    if (!compatible || !shape || !producerSites || !readSites)
      continue;
    // Reserve one cache line per group for the producer's extra coordinate
    // arithmetic. Producer reads themselves are invariant under the change.
    int64_t groups = llvm::divideCeil(candidate.words, estimatedLineWords);
    if (readSites * readSavings(shape) <= producerSites * groups)
      continue;

    for (Use use : candidate.uses)
      if (use.output)
        use.kernel->setAttr("vrc.planned_output_texture_transpose", shape);
      else
        assignInputLayout(builder, use, shape);
  }
}

} // namespace vrc::texturelayout
