#include "ONNXAttentionTilePlan.h"

#include "ONNXHostFusion.h"
#include "ONNXHostFusionKernel.h"
#include "TiledAttentionDevice.h"
#include "llvm/ADT/STLExtras.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/SymbolTable.h"
#include <array>

using namespace mlir;

namespace vrc {
namespace {
/// A shader only enters a loop after its exact geometry and bounded work
/// have been accounted for, including padding and the merge writes.
LogicalResult verifyTileKernel(ModuleOp module, StringRef callee,
                               const ONNXAttentionTilePlan &plan) {
  auto declaration = module.lookupSymbol<func::FuncOp>(callee);
  auto symbol = declaration ? declaration->getAttrOfType<SymbolRefAttr>(
                                  "vrc.synthesized_dispatch")
                            : SymbolRefAttr();
  Operation *kernel =
      symbol ? SymbolTable::lookupSymbolIn(module, symbol) : nullptr;
  auto grid = kernel
                  ? kernel->getAttrOfType<DenseI32ArrayAttr>("known_grid_size")
                  : DenseI32ArrayAttr();
  auto cost = kernel
                  ? kernel->getAttrOfType<DictionaryAttr>("vrc.fragment_cost")
                  : DictionaryAttr();
  auto loads = cost ? cost.getAs<IntegerAttr>("loads") : IntegerAttr();
  if (!grid || grid.size() != 3 || !loads || loads.getInt() < 0 ||
      llvm::any_of(grid.asArrayRef(), [](int32_t value) { return value <= 0; }))
    return module.emitError()
           << "cannot prove compact ONNX attention draw " << callee;
  int64_t words = int64_t{grid[0]} * grid[1] * grid[2];
  int64_t available = plan.deviceCost / words;
  if (plan.fragmentWeight > available ||
      loads.getInt() > available - plan.fragmentWeight)
    return module.emitError() << "compact ONNX attention draw " << callee
                              << " exceeds its Device work budget";
  return success();
}
} // namespace

LogicalResult emitONNXAttentionTileLoop(
    ModuleOp module, func::FuncOp run, OpBuilder &builder,
    const GraphRecord &graph, const ONNXAttentionTilePlan &plan,
    ValueRange scratch, llvm::function_ref<Value(unsigned)> buffer,
    llvm::function_ref<void(StringRef, ValueRange)> launch) {
  unsigned scale;
  GraphRecord tile = buildONNXAttentionTileGraph(graph, plan, scale);
  auto roots = DeviceFusion::plan(tile, true);
  DeviceFusion fusion(tile, roots, /*synthesizeMatMul=*/true);
  std::string prefix =
      "udononnx_attention_tile_" + std::to_string(plan.chain.back());
  DeviceFusionKernels kernels(module, fusion, {}, prefix);
  SmallVector<DeviceFusionDispatch> draws;
  SmallVector<unsigned> outputs;
  for (auto [index, node] : llvm::enumerate(tile.nodes)) {
    if (fusion.isInterior(index))
      continue;
    auto draw = kernels.dispatch(index);
    if (failed(draw) || failed(verifyTileKernel(module, draw->callee, plan)) ||
        (!draw->statisticsCallee.empty() &&
         failed(verifyTileKernel(module, draw->statisticsCallee, plan))))
      return failure();
    if (!draw->scalars.empty() ||
        (!draw->statisticsCallee.empty() &&
         (!plan.statisticsWords ||
          draw->statisticsWords !=
              attentionTileSurface(plan.statisticsWords).words())))
      return module.emitError(
          "compact ONNX attention scratch does not match its shader");
    outputs.push_back(node.output);
    draws.push_back(std::move(*draw));
  }
  std::array<int64_t, 3> sourceWords{
      graph.tensors[plan.query].type.getNumElements(),
      graph.tensors[plan.key].type.getNumElements(),
      graph.tensors[plan.value].type.getNumElements()};
  std::array<int64_t, 3> windowWords{plan.tileRows * plan.queryDepth,
                                     plan.keys * plan.queryDepth,
                                     plan.keys * plan.valueDepth};
  std::array<std::string, 3> windows;
  for (unsigned index = 0; index < windows.size(); ++index) {
    auto callee = createAttentionTileWindowKernel(
        module, sourceWords[index], windowWords[index],
        sourceWords[index] - windowWords[index]);
    if (failed(callee) || failed(verifyTileKernel(module, *callee, plan)))
      return failure();
    windows[index] = std::move(*callee);
  }
  SmallVector<std::string> pendingCopies, joins;
  int64_t words = plan.tileRows * plan.valueDepth;
  for (unsigned level = 0; level < plan.pending.size(); ++level) {
    auto copy = createAttentionTileWindowKernel(module, words, words, 0);
    auto join = createAttentionTileConcatKernel(module, words, words);
    if (failed(copy) || failed(join) ||
        failed(verifyTileKernel(module, *copy, plan)) ||
        failed(verifyTileKernel(module, *join, plan)))
      return failure();
    pendingCopies.push_back(std::move(*copy));
    joins.push_back(std::move(*join));
    words *= 2;
  }

  Location loc = run.getLoc();
  Type i32 = builder.getI32Type();
  auto constant = [&](int64_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc, value, 32);
  };
  auto add = [&](Value lhs, Value rhs) -> Value {
    return arith::AddIOp::create(builder, loc, lhs, rhs);
  };
  auto multiply = [&](Value lhs, int64_t rhs) -> Value {
    return arith::MulIOp::create(builder, loc, lhs, constant(rhs));
  };
  auto below = [&](Value lhs, int64_t rhs) -> Value {
    return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult, lhs,
                                 constant(rhs));
  };
  auto begin = [&](Block *block) { builder.setInsertionPointToEnd(block); };
  Block *headLoop = run.addBlock();
  Value head = headLoop->addArgument(i32, loc);
  Block *queries = run.addBlock();
  Block *queryLoop = run.addBlock();
  Value tileRow = queryLoop->addArgument(i32, loc);
  Block *body = run.addBlock();
  Block *nextQuery = run.addBlock();
  Block *nextHead = run.addBlock();
  Block *done = run.addBlock();

  cf::BranchOp::create(builder, loc, headLoop, ValueRange{constant(0)});
  begin(headLoop);
  cf::CondBranchOp::create(builder, loc, below(head, plan.heads), queries,
                           ValueRange{}, done, ValueRange{});
  begin(queries);
  for (unsigned index : {1u, 2u}) {
    unsigned source = index == 1 ? plan.key : plan.value;
    Value base = sourceWords[index] == windowWords[index]
                     ? constant(0)
                     : multiply(head, windowWords[index]);
    launch(windows[index],
           ValueRange{buffer(source), scratch[plan.scratch[index]], base});
  }
  cf::BranchOp::create(builder, loc, queryLoop, ValueRange{constant(0)});
  begin(queryLoop);
  int64_t tilesPerHead = plan.rows / plan.tileRows;
  cf::CondBranchOp::create(builder, loc, below(tileRow, tilesPerHead), body,
                           ValueRange{}, nextHead, ValueRange{});

  begin(body);
  Value offset = multiply(tileRow, windowWords[0]);
  int64_t wordsPerQueryHead = plan.rows * plan.queryDepth;
  if (sourceWords[0] != wordsPerQueryHead)
    offset = add(offset, multiply(head, wordsPerQueryHead));
  launch(windows[0],
         ValueRange{buffer(plan.query), scratch[plan.scratch[0]], offset});
  auto tileBuffer = [&](unsigned index) -> Value {
    return tile.inputs.size() > 3 && index == tile.inputs.back()
               ? buffer(scale)
               : scratch[plan.scratch[index]];
  };
  for (auto [draw, output] : llvm::zip_equal(draws, outputs)) {
    SmallVector<Value> args;
    for (unsigned leaf : draw.leaves)
      args.push_back(tileBuffer(leaf));
    if (!draw.statisticsCallee.empty()) {
      args.push_back(scratch[plan.statistics]);
      launch(draw.statisticsCallee, args);
    }
    args.push_back(tileBuffer(output));
    launch(draw.callee, args);
  }

  Value ordinal = add(multiply(head, tilesPerHead), tileRow);
  for (unsigned level = 0; level < plan.pending.size(); ++level) {
    Block *save = run.addBlock(), *merge = run.addBlock();
    Value bit = arith::AndIOp::create(builder, loc, ordinal,
                                      constant(int64_t{1} << level));
    Value occupied = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::ne, bit, constant(0));
    cf::CondBranchOp::create(builder, loc, occupied, merge, ValueRange{}, save,
                             ValueRange{});
    Value current = scratch[plan.carry[level]];
    Value pending = scratch[plan.pending[level]];
    begin(save);
    launch(pendingCopies[level], ValueRange{current, pending, constant(0)});
    cf::BranchOp::create(builder, loc, nextQuery);
    begin(merge);
    bool final = level + 1 == plan.pending.size();
    Value joined = final ? buffer(graph.nodes[plan.chain.back()].output)
                         : scratch[plan.carry[level + 1]];
    launch(joins[level], ValueRange{pending, current, joined});
  }
  cf::BranchOp::create(builder, loc, nextQuery);
  begin(nextQuery);
  cf::BranchOp::create(builder, loc, queryLoop,
                       ValueRange{add(tileRow, constant(1))});
  begin(nextHead);
  cf::BranchOp::create(builder, loc, headLoop,
                       ValueRange{add(head, constant(1))});
  begin(done);
  return success();
}
} // namespace vrc
