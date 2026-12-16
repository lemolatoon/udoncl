#include "VRC/Conversion/DeviceTextureLayout.h"
#include "DeviceTextureTranspose.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
using namespace mlir;
namespace vrc {
#define GEN_PASS_DEF_LOWERGATHERDEVICEPASS
#include "VRC/Conversion/Passes.h.inc"
namespace {
namespace fragment = ::vrc::vrcgpu;
Operation *make(OpBuilder &builder, Location loc, StringRef name,
                TypeRange results, ValueRange operands,
                ArrayRef<NamedAttribute> attributes, unsigned regions = 0) {
  OperationState state(loc, name);
  state.addTypes(results);
  state.addOperands(operands);
  state.addAttributes(attributes);
  while (regions--)
    state.addRegion();
  return builder.create(state);
}
/// Map a row-major word ordinal to the transposed ordinal. Swapping the
/// dimensions supplies its inverse when a physical fragment owns the word.
Value transposeWords(OpBuilder &builder, Location loc, Value ordinal,
                     int32_t rows, int32_t columns) {
  Value width = arith::ConstantIntOp::create(builder, loc, columns, 32);
  Value height = arith::ConstantIntOp::create(builder, loc, rows, 32);
  Value row = arith::DivUIOp::create(builder, loc, ordinal, width);
  Value column = arith::RemUIOp::create(builder, loc, ordinal, width);
  return arith::AddIOp::create(
      builder, loc, arith::MulIOp::create(builder, loc, column, height), row);
}

int64_t elements(fragment::TextureTransposeAttr layout) {
  return int64_t{layout.getRows()} * layout.getColumns();
}

struct LowerGatherDevicePass
    : impl::LowerGatherDevicePassBase<LowerGatherDevicePass> {
  void runOnOperation() override {
    auto root = getOperation();
    IRRewriter b(&getContext());
    auto textureShape =
        root->getAttrOfType<DenseI32ArrayAttr>("vrc.texture_shape");
    auto textureRowPitch =
        root->getAttrOfType<IntegerAttr>("vrc.texture_row_pitch");
    if (textureShape && (textureShape.size() != 2 || textureShape[0] <= 0 ||
                         textureShape[1] <= 0)) {
      root.emitError("invalid physical texture shape");
      signalPassFailure();
      return;
    }
    if (textureRowPitch &&
        (textureRowPitch.getInt() <= 0 || textureRowPitch.getInt() > 8192)) {
      root.emitError("invalid physical texture row pitch");
      signalPassFailure();
      return;
    }
    // The texel format every Device buffer of the program uses (see
    // `fragment::gatherTexelWords`); a kernel may name its own.
    auto rootTexelFormat = root->getAttrOfType<StringAttr>("vrc.texel_format");
    if (rootTexelFormat &&
        !fragment::isGatherTexelFormat(rootTexelFormat.getValue())) {
      root.emitError("unsupported Device texel format");
      signalPassFailure();
      return;
    }
    SmallVector<gpu::GPUModuleOp> modules;
    llvm::SmallDenseSet<int64_t> ids;
    for (auto module : root.getOps<gpu::GPUModuleOp>()) {
      modules.push_back(module);
      for (auto source : module.getOps<gpu::GPUFuncOp>()) {
        auto words = source->getAttrOfType<IntegerAttr>("vrc.words");
        auto grid = source->getAttrOfType<DenseI32ArrayAttr>("known_grid_size");
        if (!source->hasAttr("vrc.gather_proven") || !words || !grid ||
            grid.size() != 3 || !source.getBody().hasOneBlock()) {
          source.emitError("gather lowering requires bounded memory/loop "
                           "recovery and structured CFG");
          signalPassFailure();
          return;
        }
        auto id = source->getAttrOfType<IntegerAttr>("vrc.kernel_id");
        if (!id || id.getInt() <= 0 || !ids.insert(id.getInt()).second) {
          source.emitError("invalid or duplicate kernel id");
          signalPassFailure();
          return;
        }
        // The output store is at the top level, or alone in a top-level
        // scf.if whose condition decides which fragments write
        // (vrc-prove-synthesized-gather-kernels checks the form).
        memref::StoreOp store;
        scf::IfOp keepBranch;
        auto noteStore = [&](memref::StoreOp candidate, scf::IfOp branch) {
          if (store) {
            source.emitError("multiple output stores");
            return false;
          }
          store = candidate;
          keepBranch = branch;
          return true;
        };
        for (Operation &op : source.getBody().front()) {
          bool noted = true;
          if (auto candidate = dyn_cast<memref::StoreOp>(op))
            noted = noteStore(candidate, {});
          else if (auto branch = dyn_cast<scf::IfOp>(op);
                   branch && branch.getNumResults() == 0 &&
                   branch.getElseRegion().empty())
            for (auto candidate : branch.thenBlock()->getOps<memref::StoreOp>())
              noted &= noteStore(candidate, branch);
          if (!noted) {
            signalPassFailure();
            return;
          }
        }
        if (!store) {
          source.emitError("missing proven output store");
          signalPassFailure();
          return;
        }
        std::optional<unsigned> outputArgument;
        SmallVector<unsigned> inputArguments;
        for (unsigned i = 0; i < source.getNumArguments(); ++i) {
          if (!isa<MemRefType>(source.getArgument(i).getType()))
            continue;
          if (store.getMemref() == source.getArgument(i))
            outputArgument = i;
          else
            inputArguments.push_back(i);
        }
        if (!outputArgument || inputArguments.empty()) {
          source.emitError("gather requires read-only inputs and one output");
          signalPassFailure();
          return;
        }
        int64_t wordCount = words.getInt();
        int32_t physicalWidth;
        int32_t physicalHeight;
        auto partitionShape = source->getAttrOfType<DenseI32ArrayAttr>(
            "vrc.device_partition_texture_shape");
        auto partitionPitches = source->getAttrOfType<DenseI32ArrayAttr>(
            "vrc.device_partition_input_pitches");
        if (partitionShape &&
            (partitionShape.size() != 2 || partitionShape[0] <= 0 ||
             partitionShape[1] <= 0 ||
             int64_t{partitionShape[0]} * partitionShape[1] != wordCount ||
             !partitionPitches ||
             partitionPitches.size() != inputArguments.size() ||
             llvm::any_of(partitionPitches.asArrayRef(), [](int32_t pitch) {
               return pitch < 1 || pitch > 8192;
             }))) {
          source.emitError("invalid partition texture shape or input pitches");
          signalPassFailure();
          return;
        }
        auto plannedShape = source->getAttrOfType<DenseI32ArrayAttr>(
            "vrc.planned_output_texture_shape");
        auto plannedPitches = source->getAttrOfType<DenseI32ArrayAttr>(
            "vrc.planned_input_texture_pitches");
        if ((plannedShape || plannedPitches) &&
            (partitionShape || !plannedShape || plannedShape.size() != 2 ||
             plannedShape[0] <= 0 || plannedShape[0] > 8192 ||
             plannedShape[1] <= 0 || plannedShape[1] > 8192 ||
             int64_t{plannedShape[0]} * plannedShape[1] < wordCount ||
             !plannedPitches ||
             plannedPitches.size() != inputArguments.size() ||
             llvm::any_of(
                 plannedPitches.asArrayRef(),
                 [](int32_t pitch) { return pitch < 1 || pitch > 8192; }))) {
          source.emitError("invalid planned texture shape or input pitches");
          signalPassFailure();
          return;
        }
        Attribute outputLayout =
            source->getAttr("vrc.planned_output_texture_transpose");
        Attribute inputLayouts =
            source->getAttr("vrc.planned_input_texture_transposes");
        auto outputTranspose =
            dyn_cast_or_null<fragment::TextureTransposeAttr>(outputLayout);
        auto inputTransposes = dyn_cast_or_null<ArrayAttr>(inputLayouts);
        SmallVector<fragment::TextureTransposeAttr> transposedArguments(
            source.getNumArguments());
        if ((outputLayout && (!outputTranspose || !plannedShape || keepBranch ||
                              elements(outputTranspose) != wordCount)) ||
            (inputLayouts &&
             (!inputTransposes || !plannedShape ||
              inputTransposes.size() != inputArguments.size()))) {
          source.emitError("invalid planned texture transpose");
          return signalPassFailure();
        }
        if (inputTransposes)
          for (auto [argument, raw] :
               llvm::zip_equal(inputArguments, inputTransposes)) {
            if (isa<UnitAttr>(raw))
              continue;
            auto transpose = dyn_cast<fragment::TextureTransposeAttr>(raw);
            auto type =
                cast<MemRefType>(source.getArgument(argument).getType());
            if (!transpose || elements(transpose) != type.getNumElements()) {
              source.emitError(
                  "planned texture transpose disagrees with input capacity");
              return signalPassFailure();
            }
            transposedArguments[argument] = transpose;
          }
        if (plannedShape) {
          physicalWidth = plannedShape[0];
          physicalHeight = plannedShape[1];
        } else if (partitionShape) {
          physicalWidth = partitionShape[0];
          physicalHeight = partitionShape[1];
        } else {
          auto fallback = defaultGatherTextureShape(
              wordCount, grid.asArrayRef(),
              textureShape ? textureShape.asArrayRef() : ArrayRef<int32_t>(),
              textureRowPitch ? textureRowPitch.getInt() : 0);
          physicalWidth = fallback.first;
          physicalHeight = fallback.second;
        }
        StringRef texelFormat = "rgba8_unorm";
        if (rootTexelFormat)
          texelFormat = rootTexelFormat.getValue();
        if (auto own = source->getAttrOfType<StringAttr>("vrc.texel_format"))
          texelFormat = own.getValue();
        unsigned texelWords = fragment::gatherTexelWords(texelFormat);
        if (!texelWords) {
          source.emitError("unsupported Device texel format ") << texelFormat;
          signalPassFailure();
          return;
        }
        // A one-row target holds whole texels once its row is padded; the
        // padding words lie past every logical extent.
        if (texelWords > 1 && physicalHeight == 1 && !partitionShape &&
            !textureShape && !textureRowPitch)
          physicalWidth =
              static_cast<int32_t>(llvm::alignTo(physicalWidth, texelWords));
        if (texelWords > 1 && physicalWidth % int32_t(texelWords) != 0) {
          source.emitError("Device texel format ")
              << texelFormat << " requires a texture row of whole texels, not "
              << physicalWidth << " words";
          signalPassFailure();
          return;
        }
        bool wordTexels = texelWords > 1;
        // A fragment owns one texel: a partial output must decide whole
        // texels.
        if (keepBranch) {
          auto granule =
              source->getAttrOfType<IntegerAttr>("vrc.output_granule");
          if (!granule || granule.getInt() % int64_t(texelWords) != 0) {
            source.emitError("partial-output kernel writes runs of ")
                << (granule ? granule.getInt() : 0)
                << " words, not whole texels of Device texel format "
                << texelFormat;
            signalPassFailure();
            return;
          }
        }
        b.setInsertionPoint(module);
        auto loc = source.getLoc();
        SmallVector<Attribute> kinds;
        for (unsigned i = 0; i < source.getNumArguments(); ++i)
          kinds.push_back(b.getStringAttr(
              isa<MemRefType>(source.getArgument(i).getType()) ? "buffer"
              : source.getArgument(i).getType().isF32()        ? "f32"
                                                               : "i32"));
        SmallVector<NamedAttribute> kernelAttrs{
            b.getNamedAttr(
                "sym_name",
                b.getStringAttr(
                    (module.getName() + "__" + source.getName()).str())),
            b.getNamedAttr("entry_name", b.getStringAttr(source.getName())),
            b.getNamedAttr("source_module", b.getStringAttr(module.getName())),
            b.getNamedAttr("kernel_id", id),
            b.getNamedAttr("argument_kinds", b.getArrayAttr(kinds)),
            b.getNamedAttr("global_size", grid),
            b.getNamedAttr("local_size", b.getDenseI32ArrayAttr({1, 1, 1})),
            b.getNamedAttr("global_offset", b.getDenseI32ArrayAttr({0, 0, 0})),
            b.getNamedAttr("vrc.profile", b.getStringAttr("gather-f32")),
            b.getNamedAttr("vrc.words", words),
            b.getNamedAttr(
                "vrc.texture_shape",
                b.getDenseI32ArrayAttr({physicalWidth, physicalHeight})),
            b.getNamedAttr("vrc.gather_proven", b.getUnitAttr())};
        if (textureRowPitch && !partitionShape && !plannedShape)
          kernelAttrs.push_back(
              b.getNamedAttr("vrc.texture_row_pitch",
                             b.getI32IntegerAttr(textureRowPitch.getInt())));
        if (wordTexels)
          kernelAttrs.push_back(
              b.getNamedAttr("vrc.texel_format", b.getStringAttr(texelFormat)));
        if (auto bounds = source->getAttr("vrc.argument_bounds"))
          kernelAttrs.push_back(b.getNamedAttr("vrc.argument_bounds", bounds));
        if (auto bounds = source->getAttr("vrc.pitched_input_bounds"))
          kernelAttrs.push_back(
              b.getNamedAttr("vrc.pitched_input_bounds", bounds));
        auto *kernel = make(b, loc, fragment::KernelOp::getOperationName(), {},
                            {}, kernelAttrs, 1);
        auto *body = new Block;
        kernel->getRegion(0).push_back(body);
        b.setInsertionPointToEnd(body);
        SmallVector<int32_t> inputPitches(source.getNumArguments(), 0);
        auto physicalPitches = plannedShape ? plannedPitches : partitionPitches;
        if (physicalPitches)
          for (auto [argument, pitch] :
               llvm::zip_equal(inputArguments, physicalPitches.asArrayRef()))
            inputPitches[argument] = pitch;
        SmallVector<Value> inputVersions;
        for (unsigned i : inputArguments)
          inputVersions.push_back(body->addArgument(
              fragment::VersionType::get(&getContext(), i), loc));
        for (unsigned i = 0; i < source.getNumArguments(); ++i) {
          bool buffer = isa<MemRefType>(source.getArgument(i).getType());
          bool output = i == *outputArgument;
          SmallVector<NamedAttribute> attrs{
              b.getNamedAttr("sym_name",
                             b.getStringAttr("arg" + std::to_string(i))),
              b.getNamedAttr(
                  "kind",
                  b.getStringAttr(buffer ? (output ? "target" : "texture")
                                         : "uniform")),
              b.getNamedAttr("arg_index", b.getI32IntegerAttr(i)),
              b.getNamedAttr("binding", b.getI32IntegerAttr(i)),
              b.getNamedAttr(
                  "value_type",
                  TypeAttr::get(
                      buffer ? cast<MemRefType>(source.getArgument(i).getType())
                                   .getElementType()
                             : source.getArgument(i).getType()))};
          if (buffer)
            attrs.push_back(
                b.getNamedAttr("format", b.getStringAttr(texelFormat)));
          if (auto transpose =
                  output ? outputTranspose : transposedArguments[i])
            attrs.push_back(b.getNamedAttr("vrc.texture_transpose", transpose));
          if (int32_t pitch = inputPitches[i])
            attrs.push_back(b.getNamedAttr("vrc.texture_row_pitch",
                                           b.getI32IntegerAttr(pitch)));
          make(b, loc, fragment::ResourceOp::getOperationName(), {}, {}, attrs);
        }
        auto *pass =
            make(b, loc, fragment::PassOp::getOperationName(),
                 TypeRange{fragment::VersionType::get(&getContext(),
                                                      *outputArgument)},
                 inputVersions,
                 {b.getNamedAttr("output",
                                 FlatSymbolRefAttr::get(
                                     &getContext(),
                                     "arg" + std::to_string(*outputArgument))),
                  b.getNamedAttr("pass_id", b.getI32IntegerAttr(0))},
                 1);
        auto *block = new Block;
        pass->getRegion(0).push_back(block);
        b.setInsertionPointToEnd(block);
        IRMapping mapping;
        for (unsigned i = 0; i < source.getNumArguments(); ++i) {
          if (isa<MemRefType>(source.getArgument(i).getType()))
            continue;
          auto *uniform = make(
              b, loc, fragment::UniformLoadOp::getOperationName(),
              TypeRange{source.getArgument(i).getType()}, {},
              {b.getNamedAttr("resource",
                              FlatSymbolRefAttr::get(
                                  &getContext(), "arg" + std::to_string(i)))});
          mapping.map(source.getArgument(i), uniform->getResult(0));
        }
        auto *coord =
            make(b, loc, fragment::FragmentCoordOp::getOperationName(),
                 TypeRange{b.getI32Type(), b.getI32Type()}, {}, {});
        auto physicalWidthValue =
            arith::ConstantIntOp::create(b, loc, physicalWidth, 32);
        Value physicalLinear = arith::AddIOp::create(
            b, loc,
            arith::MulIOp::create(b, loc, coord->getResult(1),
                                  physicalWidthValue),
            coord->getResult(0));
        Value logicalLinear = physicalLinear;
        if (outputTranspose)
          logicalLinear = transposeWords(b, loc, physicalLinear,
                                         outputTranspose.getColumns(),
                                         outputTranspose.getRows());
        auto logicalWidth =
            arith::ConstantIntOp::create(b, loc, grid.asArrayRef()[0], 32);
        Value logicalX =
            arith::RemUIOp::create(b, loc, logicalLinear, logicalWidth);
        Value logicalY =
            arith::DivUIOp::create(b, loc, logicalLinear, logicalWidth);
        for (auto &op : source.getBody().front()) {
          if (&op == keepBranch.getOperation()) {
            // The word a partial output stores is computed in its branch:
            // the pass computes it under the same condition (zero
            // elsewhere, which the fragment discards) and outputs it with
            // the condition as `keep`.
            Type type = store.getValue().getType();
            auto computed =
                scf::IfOp::create(b, keepBranch.getLoc(), TypeRange{type},
                                  mapping.lookup(keepBranch.getCondition()),
                                  /*addThenBlock=*/true, /*addElseBlock=*/true);
            OpBuilder::InsertionGuard guard(b);
            b.setInsertionPointToStart(computed.thenBlock());
            for (auto &nested : keepBranch.thenBlock()->without_terminator())
              if (&nested != store.getOperation())
                b.clone(nested, mapping);
            scf::YieldOp::create(b, keepBranch.getLoc(),
                                 mapping.lookup(store.getValue()));
            b.setInsertionPointToStart(computed.elseBlock());
            Value zero = arith::ConstantOp::create(b, keepBranch.getLoc(),
                                                   b.getZeroAttr(type));
            scf::YieldOp::create(b, keepBranch.getLoc(), zero);
            mapping.map(store.getValue(), computed.getResult(0));
            continue;
          }
          if (!isa<gpu::ReturnOp, memref::StoreOp>(op))
            b.clone(op, mapping);
        }
        SmallVector<gpu::GlobalIdOp> globals;
        SmallVector<memref::LoadOp> loads;
        llvm::DenseSet<Operation *> contiguousReads;
        pass->walk([&](memref::LoadOp load) {
          loads.push_back(load);
          // A planned full transpose can cancel the logical transpose in
          // this exact read. Match before replacing the logical GPU IDs.
          auto argument = dyn_cast<BlockArgument>(load.getMemref());
          if (argument && argument.getOwner() == &source.getBody().front() &&
              !outputTranspose &&
              transposedArguments[argument.getArgNumber()] &&
              load.getIndices().size() == 1 &&
              texturelayout::matchTransposedRead(load.getIndices().front(),
                                                 grid.asArrayRef()) ==
                  transposedArguments[argument.getArgNumber()])
            contiguousReads.insert(load.getOperation());
        });
        pass->walk([&](gpu::GlobalIdOp op) { globals.push_back(op); });
        for (auto op : globals) {
          unsigned coordinate = op.getDimension() == gpu::Dimension::x   ? 0
                                : op.getDimension() == gpu::Dimension::y ? 1
                                                                         : 2;
          if (coordinate == 2) {
            op.emitError("only x/y global ids are fragment-legal");
            signalPassFailure();
            return;
          }
          b.setInsertionPoint(op);
          b.replaceOpWithNewOp<arith::IndexCastOp>(
              op, b.getIndexType(), coordinate == 0 ? logicalX : logicalY);
        }
        for (auto op : loads) {
          std::optional<unsigned> inputArgument;
          for (unsigned i : inputArguments)
            if (op.getMemref() == source.getArgument(i))
              inputArgument = i;
          if (!inputArgument || op.getIndices().size() != 1) {
            op.emitError("unproven input read");
            signalPassFailure();
            return;
          }
          b.setInsertionPoint(op);
          Value x = physicalLinear;
          if (!contiguousReads.contains(op.getOperation())) {
            x = arith::IndexCastOp::create(b, op.getLoc(), b.getI32Type(),
                                           op.getIndices()[0]);
            if (auto transpose = transposedArguments[*inputArgument])
              x = transposeWords(b, op.getLoc(), x, transpose.getRows(),
                                 transpose.getColumns());
          }
          int64_t inputElements =
              cast<MemRefType>(op.getMemref().getType()).getNumElements();
          int32_t inputWidth =
              physicalPitches   ? inputPitches[*inputArgument]
              : textureRowPitch ? static_cast<int32_t>(textureRowPitch.getInt())
              : inputElements == wordCount
                  ? physicalWidth
                  : static_cast<int32_t>(
                        std::min<int64_t>(inputElements, int64_t{8192}));
          if (wordTexels) {
            // The emitter derives the texel and channel from the word index.
            auto *word = make(
                b, op.getLoc(), fragment::WordLoadOp::getOperationName(),
                TypeRange{cast<MemRefType>(op.getMemref().getType())
                              .getElementType()},
                ValueRange{x},
                {b.getNamedAttr("resource",
                                FlatSymbolRefAttr::get(
                                    &getContext(),
                                    "arg" + std::to_string(*inputArgument))),
                 b.getNamedAttr("element_count",
                                b.getI32IntegerAttr(inputElements)),
                 b.getNamedAttr("row_pitch", b.getI32IntegerAttr(inputWidth))});
            SmallVector<Value> keys;
            for (const auto &entry : mapping.getValueMap())
              if (entry.second == op.getResult())
                keys.push_back(entry.first);
            for (auto key : keys)
              mapping.map(key, word->getResult(0));
            b.replaceOp(op, word->getResults());
            continue;
          }
          auto width =
              arith::ConstantIntOp::create(b, op.getLoc(), inputWidth, 32);
          Value y = arith::DivUIOp::create(b, op.getLoc(), x, width);
          x = arith::RemUIOp::create(b, op.getLoc(), x, width);
          auto *texel = make(
              b, op.getLoc(), fragment::TextureLoadOp::getOperationName(),
              TypeRange{VectorType::get({4}, b.getF32Type())}, ValueRange{x, y},
              {b.getNamedAttr(
                   "resource",
                   FlatSymbolRefAttr::get(
                       &getContext(), "arg" + std::to_string(*inputArgument))),
               b.getNamedAttr("element_count",
                              b.getI32IntegerAttr(inputElements))});
          auto *value = make(
              b, op.getLoc(), fragment::RawUnpackOp::getOperationName(),
              TypeRange{
                  cast<MemRefType>(op.getMemref().getType()).getElementType()},
              texel->getResults(),
              {b.getNamedAttr("byte_offset", b.getI32IntegerAttr(0)),
               b.getNamedAttr("format", b.getStringAttr("rgba8_unorm"))});
          SmallVector<Value> keys;
          for (const auto &entry : mapping.getValueMap())
            if (entry.second == op.getResult())
              keys.push_back(entry.first);
          for (auto key : keys)
            mapping.map(key, value->getResult(0));
          b.replaceOp(op, value->getResults());
        }
        b.setInsertionPointToEnd(block);
        SmallVector<Value> outputs{mapping.lookup(store.getValue())};
        Value keep;
        if (keepBranch)
          keep = mapping.lookup(keepBranch.getCondition());
        int64_t outputWords = llvm::alignTo(wordCount, texelWords);
        if (plannedShape &&
            int64_t{physicalWidth} * physicalHeight > outputWords) {
          Value limit = arith::ConstantIntOp::create(b, loc, outputWords, 32);
          Value inside = arith::CmpIOp::create(
              b, loc, arith::CmpIPredicate::ult, physicalLinear, limit);
          keep = keep ? arith::AndIOp::create(b, loc, keep, inside).getResult()
                      : inside;
        }
        if (keep)
          outputs.push_back(keep);
        if (wordTexels) {
          make(b, store.getLoc(), fragment::OutputWordOp::getOperationName(),
               {}, outputs, {});
          if (outputTranspose || inputTransposes)
            (void)runRegionDCE(b, pass->getRegions());
          // Equal index expressions become one value, so the emitter sees
          // the Loads that share texels (the Device sources recompute
          // offsets per access). Only pure operations merge, so every value
          // is unchanged.
          DominanceInfo dominance;
          eliminateCommonSubExpressions(b, dominance, pass);
          continue;
        }
        auto *packed =
            make(b, store.getLoc(), fragment::RawPackOp::getOperationName(),
                 TypeRange{VectorType::get({4}, b.getF32Type())},
                 ValueRange{mapping.lookup(store.getValue())},
                 {b.getNamedAttr("byte_offset", b.getI32IntegerAttr(0)),
                  b.getNamedAttr("format", b.getStringAttr("rgba8_unorm"))});
        outputs[0] = packed->getResult(0);
        make(b, loc, fragment::OutputOp::getOperationName(), {}, outputs, {});
        if (outputTranspose || inputTransposes)
          (void)runRegionDCE(b, pass->getRegions());
      }
    }
    for (auto module : modules)
      b.eraseOp(module);
    root->setAttr("vrc.device_stage", b.getStringAttr("vrcgpu-gather-f32"));
  }
};
} // namespace
} // namespace vrc
