#include "VRC/Conversion/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassManager.h"
#include "src/Pass/Passes.hpp"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_SIMPLIFYONNXSHAPESTOFIXEDPOINTPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
/// A hash of the module as it prints with large constants elided: equal
/// for two states of the module that differ in nothing a round changes but
/// the values of large constants.
llvm::hash_code moduleState(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module->print(stream, OpPrintingFlags().elideLargeElementsAttrs(16));
  return llvm::hash_value(text);
}

struct SimplifyONNXShapesToFixedPointPass
    : impl::SimplifyONNXShapesToFixedPointPassBase<
          SimplifyONNXShapesToFixedPointPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpPassManager round(ModuleOp::getOperationName());
    round.addNestedPass<func::FuncOp>(onnx_mlir::createShapeInferencePass());
    round.addPass(createNormalizeONNXGatherIndicesPass());
    round.addPass(onnx_mlir::createSimplifyShapeRelatedOpsPass());
    round.addNestedPass<func::FuncOp>(
        onnx_mlir::createConstPropONNXToONNXPass());
    unsigned rounds = maxRounds;
    llvm::hash_code state = moduleState(module);
    for (unsigned index = 0; index < rounds; ++index) {
      if (failed(runPipeline(round, module)))
        return signalPassFailure();
      llvm::hash_code next = moduleState(module);
      if (next == state)
        return;
      state = next;
    }
    module.emitError("ONNX shape simplification did not reach a fixed point "
                     "within ")
        << rounds << (rounds == 1 ? " round" : " rounds");
    signalPassFailure();
  }
};
} // namespace
} // namespace vrc
