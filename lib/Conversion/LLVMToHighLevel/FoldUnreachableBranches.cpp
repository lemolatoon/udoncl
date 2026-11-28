// Clang makes the default of a switch that covers every value of its
// condition a block that holds only `unreachable`, the canonical LLVM form.
// The Host recovery raises no llvm.unreachable, and reaching such a block is
// undefined behavior, so this pass folds every branch into it away and
// erases the blocks left without predecessors.

#include "VRC/Conversion/LLVMToHighLevel/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_FOLDUNREACHABLEBRANCHESPASS
#include "VRC/Conversion/LLVMToHighLevel/Passes.h.inc"

namespace {

/// A block whose only operation is `llvm.unreachable`.
bool isUnreachable(Block *block) {
  return llvm::hasSingleElement(*block) &&
         isa<LLVM::UnreachableOp>(block->front());
}

/// Replaces a switch with one or more successors that are unreachable
/// blocks.
void foldSwitch(OpBuilder &builder, LLVM::SwitchOp op) {
  struct Case {
    APInt value;
    Block *destination;
    SmallVector<Value> operands;
  };
  SmallVector<Case> cases;
  if (DenseIntElementsAttr values = op.getCaseValuesAttr()) {
    unsigned index = 0;
    for (const APInt &value : values.getValues<APInt>()) {
      Block *destination = op.getCaseDestinations()[index];
      OperandRange operands = op.getCaseOperands(index);
      cases.push_back({value, destination, {operands.begin(), operands.end()}});
      ++index;
    }
  }
  Block *defaultDestination = op.getDefaultDestination();
  SmallVector<Value> defaultOperands(op.getDefaultOperands());
  bool changed = false;
  // A case into an unreachable block is undefined behavior when taken; the
  // default handles its value instead.
  auto reachable = llvm::remove_if(
      cases, [](const Case &c) { return isUnreachable(c.destination); });
  if (reachable != cases.end()) {
    cases.erase(reachable, cases.end());
    changed = true;
  }
  // Every value the default would take is undefined behavior, so it may
  // take the last case's destination.
  if (isUnreachable(defaultDestination) && !cases.empty()) {
    defaultDestination = cases.back().destination;
    defaultOperands = std::move(cases.back().operands);
    cases.pop_back();
    changed = true;
  }
  if (!changed)
    return;
  builder.setInsertionPoint(op);
  if (cases.empty()) {
    LLVM::BrOp::create(builder, op.getLoc(), defaultOperands,
                       defaultDestination);
  } else {
    SmallVector<APInt> values;
    SmallVector<Block *> destinations;
    SmallVector<ValueRange> operands;
    for (const Case &c : cases) {
      values.push_back(c.value);
      destinations.push_back(c.destination);
      operands.push_back(c.operands);
    }
    LLVM::SwitchOp::create(builder, op.getLoc(), op.getValue(),
                           defaultDestination, defaultOperands, values,
                           destinations, operands);
  }
  op.erase();
}

/// Replaces a conditional branch with an unreachable successor by a branch
/// to the other one.
void foldConditionalBranch(OpBuilder &builder, LLVM::CondBrOp op) {
  bool trueUnreachable = isUnreachable(op.getTrueDest());
  bool falseUnreachable = isUnreachable(op.getFalseDest());
  if (trueUnreachable == falseUnreachable)
    return;
  builder.setInsertionPoint(op);
  if (trueUnreachable)
    LLVM::BrOp::create(builder, op.getLoc(), op.getFalseDestOperands(),
                       op.getFalseDest());
  else
    LLVM::BrOp::create(builder, op.getLoc(), op.getTrueDestOperands(),
                       op.getTrueDest());
  op.erase();
}

struct FoldUnreachableBranchesPass
    : impl::FoldUnreachableBranchesPassBase<FoldUnreachableBranchesPass> {
  void runOnOperation() override {
    OpBuilder builder(&getContext());
    getOperation().walk([&](LLVM::LLVMFuncOp function) {
      for (Block &block : function.getBody()) {
        Operation *terminator = block.getTerminator();
        if (auto branch = dyn_cast<LLVM::SwitchOp>(terminator))
          foldSwitch(builder, branch);
        else if (auto branch = dyn_cast<LLVM::CondBrOp>(terminator))
          foldConditionalBranch(builder, branch);
      }
      // The unreachable blocks that lost every predecessor.
      SmallVector<Block *> folded;
      for (Block &block : llvm::drop_begin(function.getBody()))
        if (isUnreachable(&block) && block.hasNoPredecessors())
          folded.push_back(&block);
      for (Block *block : folded)
        block->erase();
    });
  }
};

} // namespace
} // namespace vrc
