#include "TiledAttentionDevice.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/Twine.h"

#include <optional>

using namespace mlir;

namespace vrc {
namespace {

constexpr StringLiteral carrierName = "udononnx_attention_transfer_kernels";
constexpr StringLiteral carrierAttribute = "vrc.attention_tile_transfer";

Value chooseWord(OpBuilder &builder, Location loc, Value condition,
                 llvm::function_ref<Value()> whenTrue,
                 llvm::function_ref<Value()> whenFalse) {
  auto branch = scf::IfOp::create(builder, loc, TypeRange{builder.getF32Type()},
                                  condition, /*withElseRegion=*/true);
  OpBuilder::InsertionGuard saveInsertion(builder);
  builder.setInsertionPointToStart(branch.thenBlock());
  scf::YieldOp::create(builder, loc, whenTrue());
  builder.setInsertionPointToStart(branch.elseBlock());
  scf::YieldOp::create(builder, loc, whenFalse());
  return branch.getResult(0);
}

FailureOr<std::string>
createTransferKernel(ModuleOp module, StringRef kernelName,
                     ArrayRef<int64_t> inputs, int64_t outputWords,
                     std::optional<int64_t> maximumBaseWord) {
  Location loc = module.getLoc();
  OpBuilder builder(module.getContext());
  Type i32 = builder.getI32Type();
  FloatType f32 = builder.getF32Type();
  std::string callee = ("__vrc_opencl_dispatch_" + kernelName).str();
  auto launch = SymbolRefAttr::get(
      module.getContext(), carrierName,
      {FlatSymbolRefAttr::get(module.getContext(), kernelName)});
  SmallVector<Type> tokenTypes(inputs.size() + 1 + maximumBaseWord.has_value(),
                               i32);
  auto signature = builder.getFunctionType(tokenTypes, {i32});

  Operation *carrierSymbol = SymbolTable::lookupSymbolIn(module, carrierName);
  auto carrier = dyn_cast_or_null<gpu::GPUModuleOp>(carrierSymbol);
  if (carrierSymbol && (!carrier || !carrier->hasAttr(carrierAttribute)))
    return module.emitError("invalid ONNX attention transfer kernel carrier");
  if (Operation *found = SymbolTable::lookupSymbolIn(module, callee)) {
    auto declaration = dyn_cast<func::FuncOp>(found);
    if (!carrier || !declaration || !declaration.isExternal() ||
        declaration.getFunctionType() != signature ||
        declaration->getAttr("vrc.synthesized_dispatch") != launch ||
        !SymbolTable::lookupSymbolIn(carrier, kernelName))
      return found->emitError(
          "conflicting ONNX attention transfer declaration");
    return callee;
  }
  builder.setInsertionPointToEnd(module.getBody());
  if (!carrier) {
    carrier = gpu::GPUModuleOp::create(builder, loc, carrierName);
    carrier->setAttr(carrierAttribute, builder.getUnitAttr());
  }
  if (SymbolTable::lookupSymbolIn(carrier, kernelName))
    return carrier.emitError("conflicting ONNX attention transfer kernel");

  AttentionTileSurface surface = attentionTileSurface(outputWords);
  SmallVector<Type> arguments;
  for (int64_t words : inputs)
    arguments.push_back(MemRefType::get({words}, f32));
  arguments.push_back(MemRefType::get({surface.words()}, f32));
  if (maximumBaseWord)
    arguments.push_back(i32);
  builder.setInsertionPointToEnd(carrier.getBody());
  auto kernel = gpu::GPUFuncOp::create(builder, loc, kernelName,
                                       builder.getFunctionType(arguments, {}));
  kernel->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                  builder.getUnitAttr());
  kernel->setAttr("vrc.profile", builder.getStringAttr("gather-f32"));
  kernel->setAttr("vrc.synthesized_kernel", builder.getUnitAttr());
  kernel->setAttr("known_block_size", builder.getDenseI32ArrayAttr({1, 1, 1}));
  kernel->setAttr("known_grid_size", builder.getDenseI32ArrayAttr(
                                         {surface.width, surface.height, 1}));
  kernel->setAttr("vrc.words", builder.getI32IntegerAttr(surface.words()));
  kernel->setAttr(
      "vrc.device_partition_texture_shape",
      builder.getDenseI32ArrayAttr({surface.width, surface.height}));
  SmallVector<int32_t> pitches(inputs.size(), vrcgpu::gatherSurfaceExtent);
  kernel->setAttr("vrc.device_partition_input_pitches",
                  builder.getDenseI32ArrayAttr(pitches));
  // A packed Concat may evaluate both input expressions in a texel that
  // straddles the boundary. The score accounts for both even for aligned rows.
  kernel->setAttr("vrc.fragment_cost",
                  builder.getDictionaryAttr({builder.getNamedAttr(
                      "loads", builder.getI64IntegerAttr(inputs.size()))}));
  if (maximumBaseWord)
    kernel->setAttr(
        "vrc.argument_bounds",
        builder.getArrayAttr({
            builder.getDictionaryAttr({
                builder.getNamedAttr("index", builder.getI64IntegerAttr(2)),
                builder.getNamedAttr("min", builder.getI64IntegerAttr(0)),
                builder.getNamedAttr(
                    "max", builder.getI64IntegerAttr(*maximumBaseWord)),
            }),
        }));

  Block &body = kernel.getBody().front();
  builder.setInsertionPointToEnd(&body);
  auto constant = [&](int64_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc, value, 32);
  };
  auto word = [&](size_t input, Value index) -> Value {
    Value address =
        arith::IndexCastOp::create(builder, loc, builder.getIndexType(), index);
    return memref::LoadOp::create(builder, loc, body.getArgument(input),
                                  ValueRange{address});
  };
  Value x = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::x);
  Value y = gpu::GlobalIdOp::create(builder, loc, gpu::Dimension::y);
  Value width = arith::ConstantIndexOp::create(builder, loc, surface.width);
  Value row = arith::MulIOp::create(builder, loc, y, width);
  Value index = arith::AddIOp::create(builder, loc, x, row);
  Value linear = arith::IndexCastOp::create(builder, loc, i32, index);
  Value live = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult,
                                     linear, constant(outputWords));
  Value output = chooseWord(
      builder, loc, live,
      [&]() -> Value {
        if (maximumBaseWord) {
          Value base = arith::MinUIOp::create(builder, loc, body.getArgument(2),
                                              constant(*maximumBaseWord));
          Value source = arith::AddIOp::create(builder, loc, linear, base);
          return word(0, source);
        }
        Value leftWords = constant(inputs[0]);
        Value onLeft = arith::CmpIOp::create(
            builder, loc, arith::CmpIPredicate::ult, linear, leftWords);
        return chooseWord(
            builder, loc, onLeft,
            [&]() -> Value {
              Value bounded =
                  arith::RemUIOp::create(builder, loc, linear, leftWords);
              return word(0, bounded);
            },
            [&]() -> Value {
              Value relative =
                  arith::SubIOp::create(builder, loc, linear, leftWords);
              Value bounded = arith::RemUIOp::create(builder, loc, relative,
                                                     constant(inputs[1]));
              return word(1, bounded);
            });
      },
      [&]() -> Value {
        return arith::ConstantFloatOp::create(builder, loc, f32, APFloat(0.0f));
      });
  memref::StoreOp::create(builder, loc, output, body.getArgument(inputs.size()),
                          ValueRange{index});
  gpu::ReturnOp::create(builder, loc);

  builder.setInsertionPointToEnd(module.getBody());
  auto declaration = func::FuncOp::create(builder, loc, callee, signature);
  declaration.setPrivate();
  declaration->setAttr("vrc.synthesized_dispatch", launch);
  return callee;
}

bool validWords(int64_t words) {
  return words > 0 && words <= vrcgpu::gatherMaxWords;
}

} // namespace

FailureOr<std::string>
createAttentionTileWindowKernel(ModuleOp module, int64_t sourceWords,
                                int64_t outputWords, int64_t maximumBaseWord) {
  if (!validWords(sourceWords) || !validWords(outputWords) ||
      maximumBaseWord < 0 || maximumBaseWord > sourceWords - outputWords)
    return module.emitError("invalid ONNX attention tile window");
  std::string name = (Twine("udononnx_attention_window_") + Twine(sourceWords) +
                      "_" + Twine(outputWords) + "_" + Twine(maximumBaseWord))
                         .str();
  return createTransferKernel(module, name, {sourceWords}, outputWords,
                              maximumBaseWord);
}

FailureOr<std::string> createAttentionTileConcatKernel(ModuleOp module,
                                                       int64_t leftWords,
                                                       int64_t rightWords) {
  if (!validWords(leftWords) || !validWords(rightWords) ||
      rightWords > vrcgpu::gatherMaxWords - leftWords)
    return module.emitError("invalid ONNX attention tile Concat");
  std::string name = (Twine("udononnx_attention_concat_") + Twine(leftWords) +
                      "_" + Twine(rightWords))
                         .str();
  return createTransferKernel(module, name, {leftWords, rightWords},
                              leftWords + rightWords, std::nullopt);
}

} // namespace vrc
