// Print the values live at once, for lit tests of forEachSimultaneouslyLive
// (VRC/Analysis/HostStorageLiveness.h).
#include "VRC/Analysis/HostStorageLiveness.h"
#include "VRC/Conversion/Passes.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <set>
#include <string>
#include <utility>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_TESTSIMULTANEOUSLIVENESSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {

struct TestSimultaneousLivenessPass
    : impl::TestSimultaneousLivenessPassBase<TestSimultaneousLivenessPass> {
  void runOnOperation() override {
    llvm::raw_ostream &os = llvm::outs();
    for (func::FuncOp function : getOperation().getOps<func::FuncOp>()) {
      if (function.isExternal())
        continue;
      // Values are ordered as the function defines them and named by their
      // location, or as `bbN.argM` for an argument of the N-th block.
      DenseMap<Value, unsigned> order;
      DenseMap<Value, std::string> names;
      unsigned blockIndex = 0;
      function.walk<WalkOrder::PreOrder>([&](Block *block) {
        for (BlockArgument argument : block->getArguments()) {
          order.try_emplace(argument, order.size());
          names[argument] = "bb" + std::to_string(blockIndex) + ".arg" +
                            std::to_string(argument.getArgNumber());
        }
        ++blockIndex;
        for (Operation &operation : *block)
          for (Value result : operation.getResults()) {
            order.try_emplace(result, order.size());
            auto name = dyn_cast<NameLoc>(operation.getLoc());
            names[result] = name ? name.getName().str() : "?";
          }
      });
      auto partitionOf = [](Value value) -> std::optional<unsigned> {
        if (value.getType().isInteger(32))
          return 0;
        if (value.getType().isF32())
          return 1;
        return std::nullopt;
      };
      auto before = [&](Value left, Value right) {
        return order.lookup(left) < order.lookup(right);
      };
      auto key = [&](Value left, Value right) {
        if (before(right, left))
          std::swap(left, right);
        return std::make_pair(order.lookup(left), order.lookup(right));
      };

      Liveness liveness(function);
      std::set<std::pair<unsigned, unsigned>> pairs;
      DenseMap<Operation *, SmallVector<Value>> liveAt;
      bool matches = true;
      forEachSimultaneouslyLive(
          function, liveness, partitionOf, before,
          [&](Value left, Value right) {
            if (left == right || partitionOf(left) != partitionOf(right))
              matches = false;
            pairs.insert(key(left, right));
          },
          [&](Operation *operation, ArrayRef<Value> live) {
            matches &=
                liveAt.try_emplace(operation, live.begin(), live.end()).second;
          });

      // The reference: the tracked values currentlyLiveValues reports at
      // every operation, and their pairs within a partition.
      std::set<std::pair<unsigned, unsigned>> expected;
      function.walk([&](Operation *operation) {
        const LivenessBlockInfo *info =
            liveness.getLiveness(operation->getBlock());
        if (!info)
          return;
        SmallVector<Value> live;
        for (Value value : info->currentlyLiveValues(operation))
          if (partitionOf(value))
            live.push_back(value);
        llvm::sort(live, before);
        auto found = liveAt.find(operation);
        if (found == liveAt.end() || found->second != live)
          matches = false;
        for (auto [index, left] : llvm::enumerate(live))
          for (Value right : ArrayRef<Value>(live).drop_front(index + 1))
            if (partitionOf(left) == partitionOf(right))
              expected.insert(key(left, right));
      });
      matches &= pairs == expected;

      DenseMap<unsigned, Value> byOrder;
      for (const auto &[value, index] : order)
        byOrder[index] = value;
      std::set<std::pair<std::string, std::string>> named;
      for (auto [left, right] : pairs) {
        std::string leftName = names.lookup(byOrder.lookup(left));
        std::string rightName = names.lookup(byOrder.lookup(right));
        if (rightName < leftName)
          std::swap(leftName, rightName);
        named.insert({leftName, rightName});
      }
      os << "simultaneous-liveness @" << function.getSymName() << "\n";
      for (const auto &[left, right] : named)
        os << "pair " << left << " " << right << "\n";
      os << (matches ? "matches currentlyLiveValues"
                     : "differs from currentlyLiveValues")
         << "\n";
    }
    markAllAnalysesPreserved();
  }
};

} // namespace
} // namespace vrc
