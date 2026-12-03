#include "VRC/Analysis/HostStorageLiveness.h"
#include "VRC/Dialect/UdonHL/UdonHLDialect.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include <algorithm>
#include <functional>
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace vrc {

void forEachSimultaneouslyLive(
    Operation *root, const Liveness &liveness,
    llvm::function_ref<std::optional<unsigned>(Value)> partitionOf,
    llvm::function_ref<bool(Value, Value)> before,
    llvm::function_ref<void(Value, Value)> onPair,
    llvm::function_ref<void(Operation *, ArrayRef<Value>)> onOperation) {
  struct Range {
    Value value;
    unsigned partition;
    unsigned start;
    unsigned end;
    bool liveIn;
  };
  // The live-in values of the last block whose live-in values were all
  // paired in place: every pair of them is reported already. A block nothing
  // reaches from its region entry, as the resume block of a coroutine, often
  // receives nearly the values the previous one did.
  llvm::DenseSet<Value> pairedLiveIn;
  root->walk([&](Region *region) {
    if (region->empty())
      return;
    // The blocks reachable from the region entry. Every one but the entry
    // has a predecessor nearer to the entry, and the live-in values of a
    // block are live out of each of its predecessors (MLIR Liveness), so
    // they are all live at once at the terminator of that predecessor.
    llvm::SmallPtrSet<Block *, 16> reachable;
    SmallVector<Block *> worklist{&region->front()};
    reachable.insert(&region->front());
    while (!worklist.empty())
      for (Block *successor : worklist.pop_back_val()->getSuccessors())
        if (reachable.insert(successor).second)
          worklist.push_back(successor);
    for (Block &block : *region) {
      const LivenessBlockInfo *info = liveness.getLiveness(&block);
      if (!info || block.empty())
        continue;
      bool liveInPaired =
          &block != &region->front() && reachable.contains(&block);
      DenseMap<Operation *, unsigned> positions;
      for (Operation &operation : block)
        positions.try_emplace(&operation, positions.size());
      SmallVector<Range> ranges;
      auto addRange = [&](Value value) {
        std::optional<unsigned> partition = partitionOf(value);
        if (!partition)
          return;
        bool liveIn = info->isLiveIn(value);
        Operation *start =
            liveIn || isa<BlockArgument>(value)
                ? &block.front()
                : block.findAncestorOpInBlock(*value.getDefiningOp());
        Operation *end = info->isLiveOut(value)
                             ? &block.back()
                             : info->getEndOperation(value, start);
        ranges.push_back({value, *partition, positions.lookup(start),
                          positions.lookup(end), liveIn});
      };
      // The live-in values open first, so a block whose live-in pairs its
      // predecessor reports skips them as a whole.
      for (Value value : info->in())
        addRange(value);
      for (BlockArgument argument : block.getArguments())
        addRange(argument);
      for (Operation &operation : block)
        for (Value result : operation.getResults())
          addRange(result);
      SmallVector<SmallVector<unsigned>> opening(positions.size());
      SmallVector<SmallVector<unsigned>> closing(positions.size());
      for (auto [index, range] : llvm::enumerate(ranges)) {
        opening[range.start].push_back(index);
        closing[range.end].push_back(index);
      }
      // A live-in value whose pairs with the other live-in values are
      // reported already: all of them, when a predecessor reports them, else
      // the ones paired in place at the last such block. They open first.
      auto paired = [&](const Range &range) {
        return range.liveIn &&
               (liveInPaired || pairedLiveIn.contains(range.value));
      };
      SmallVector<bool> alreadyPaired;
      for (const Range &range : ranges)
        alreadyPaired.push_back(paired(range));
      std::stable_partition(
          opening[0].begin(), opening[0].end(),
          [&](unsigned index) { return alreadyPaired[index]; });
      if (!liveInPaired && 2 * info->in().size() >= pairedLiveIn.size()) {
        pairedLiveIn.clear();
        for (const Range &range : ranges)
          if (range.liveIn)
            pairedLiveIn.insert(range.value);
      }
      DenseMap<unsigned, SmallVector<unsigned>> openByPartition;
      SmallVector<Value> live;
      llvm::SmallDenseSet<Value, 16> closed;
      unsigned last = positions.size() - 1;
      for (auto [position, operation] : llvm::enumerate(block)) {
        size_t opened = live.size();
        for (unsigned index : opening[position]) {
          const Range &range = ranges[index];
          SmallVector<unsigned> &open = openByPartition[range.partition];
          // Only such values are open while one of them opens.
          if (!alreadyPaired[index])
            for (unsigned other : open)
              onPair(range.value, ranges[other].value);
          open.push_back(index);
          live.push_back(range.value);
        }
        if (live.size() != opened) {
          std::sort(live.begin() + opened, live.end(), before);
          std::inplace_merge(live.begin(), live.begin() + opened, live.end(),
                             before);
        }
        if (onOperation)
          onOperation(&operation, live);
        if (position == last || closing[position].empty())
          continue;
        closed.clear();
        for (unsigned index : closing[position]) {
          const Range &range = ranges[index];
          llvm::erase(openByPartition[range.partition], index);
          closed.insert(range.value);
        }
        llvm::erase_if(live,
                       [&](Value value) { return closed.contains(value); });
      }
    }
  });
}

FailureOr<HostStorageInterference> analyzeHostStorageInterference(
    ModuleOp module, ArrayRef<func::FuncOp> functions,
    llvm::function_ref<FailureOr<std::string>(Type)> physicalStorageKey,
    const llvm::DenseSet<Operation *> &materializedConstants,
    bool includeNestedRegions) {
  HostStorageInterference result;
  DenseMap<Operation *, SmallVector<Operation *>> callees;
  llvm::SmallPtrSet<Operation *, 32> functionSet;
  unsigned nextOrdinal = 0;
  auto stage = module->getAttrOfType<StringAttr>("vrc.async_stage");
  bool shareExportLocals = stage && stage.getValue() == "udon-static-v1";
  for (func::FuncOp function : functions)
    functionSet.insert(function.getOperation());

  for (func::FuncOp function : functions) {
    std::function<void(Region &, const std::string &)> assignStableIds;
    assignStableIds = [&](Region &region, const std::string &regionPath) {
      for (auto [blockIndex, block] : llvm::enumerate(region.getBlocks())) {
        std::string blockPath =
            regionPath + ":block:" + std::to_string(blockIndex);
        for (auto [argumentIndex, argument] :
             llvm::enumerate(block.getArguments()))
          result.valueIds.try_emplace(
              argument,
              blockPath + ":argument:" + std::to_string(argumentIndex));
        for (auto [operationIndex, operation] : llvm::enumerate(block)) {
          std::string operationPath =
              blockPath + ":operation:" + std::to_string(operationIndex);
          result.operationIds.try_emplace(&operation, operationPath);
          for (auto [resultIndex, value] :
               llvm::enumerate(operation.getResults()))
            result.valueIds.try_emplace(value, operationPath + ":result:" +
                                                   std::to_string(resultIndex));
          for (auto [regionIndex, nested] :
               llvm::enumerate(operation.getRegions()))
            assignStableIds(nested, operationPath + ":region:" +
                                        std::to_string(regionIndex));
        }
      }
    };
    assignStableIds(function.getBody(),
                    "function:" + function.getSymName().str() + ":region:0");
  }

  auto addValue = [&](func::FuncOp function, Value value) {
    auto key = physicalStorageKey(value.getType());
    if (failed(key))
      return;
    result.functionValues[function.getOperation()].push_back(value);
    result.storageKeys.try_emplace(value, std::move(*key));
    result.ordinals.try_emplace(value, nextOrdinal++);
  };
  auto isColorableResult = [&](Operation &operation) {
    return (!isa<arith::ConstantOp>(operation) ||
            materializedConstants.contains(&operation)) &&
           !isa<memref::GetGlobalOp, ::vrc::vrc::DispatchDescCreateOp,
                ::vrc::udonhl::FrameCreateOp>(operation);
  };
  for (func::FuncOp function : functions) {
    bool fixedEntryArguments =
        function->hasAttr("vrc.export_id") ||
        function->hasAttr("vrc.compiler_async_completion");
    bool shareFunctionLocals = !fixedEntryArguments || shareExportLocals;
    if (!fixedEntryArguments)
      for (BlockArgument argument : function.getArguments())
        addValue(function, argument);
    if (shareFunctionLocals && includeNestedRegions)
      function.walk([&](Block *block) {
        if (block != &function.getBody().front())
          for (BlockArgument argument : block->getArguments())
            addValue(function, argument);
      });
    if (shareFunctionLocals && includeNestedRegions)
      function.walk([&](Operation *operation) {
        if (isColorableResult(*operation))
          for (Value value : operation->getResults())
            addValue(function, value);
      });
    if (shareFunctionLocals && !includeNestedRegions)
      for (Block &block : function.getBody()) {
        if (&block != &function.getBody().front())
          for (BlockArgument argument : block.getArguments())
            addValue(function, argument);
        for (Operation &operation : block)
          if (isColorableResult(operation))
            for (Value value : operation.getResults())
              addValue(function, value);
      }
    function.walk([&](Operation *operation) {
      FlatSymbolRefAttr calleeAttr;
      if (auto call = dyn_cast<func::CallOp>(operation))
        calleeAttr = call.getCalleeAttr();
      else if (auto call = dyn_cast<::vrc::udonhl::CallOp>(operation))
        calleeAttr = call.getCalleeAttr();
      if (!calleeAttr)
        return;
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          operation, calleeAttr);
      if (callee && functionSet.contains(callee.getOperation()))
        callees[function.getOperation()].push_back(callee.getOperation());
    });
  }

  DenseMap<Operation *, llvm::SmallPtrSet<Operation *, 32>> reachable;
  for (func::FuncOp function : functions) {
    llvm::SmallPtrSet<Operation *, 32> visited;
    SmallVector<Operation *> worklist(callees[function.getOperation()].begin(),
                                      callees[function.getOperation()].end());
    while (!worklist.empty()) {
      Operation *callee = worklist.pop_back_val();
      if (!visited.insert(callee).second)
        continue;
      llvm::append_range(worklist, callees[callee]);
    }
    if (visited.contains(function.getOperation())) {
      function.emitError(
          "recursive Udon call graph has no interprocedural slot plan");
      return failure();
    }
    reachable.try_emplace(function.getOperation(), std::move(visited));
  }

  // The storage keys interned: two values interfere only when their keys
  // match, and a value without a key has the empty one.
  llvm::StringMap<unsigned> keyIds;
  DenseMap<Value, unsigned> valueKeys;
  for (const auto &[value, key] : result.storageKeys)
    valueKeys.try_emplace(value,
                          keyIds.try_emplace(key, keyIds.size()).first->second);
  unsigned emptyKey = keyIds.try_emplace("", keyIds.size()).first->second;
  auto keyOf = [&](Value value) {
    auto found = valueKeys.find(value);
    return found == valueKeys.end() ? emptyKey : found->second;
  };
  auto addInterference = [&](Value left, Value right) {
    if (left == right || keyOf(left) != keyOf(right))
      return;
    result.interference[left].insert(right);
    result.interference[right].insert(left);
  };
  auto addParallelCopyInterference = [&](ValueRange sources,
                                         Block *destination) {
    for (Value source : sources)
      if (result.ordinals.contains(source))
        for (BlockArgument argument : destination->getArguments())
          if (result.ordinals.contains(argument))
            addInterference(source, argument);
  };

  auto byOrdinal = [&](Value left, Value right) {
    return result.ordinals.lookup(left) < result.ordinals.lookup(right);
  };
  for (func::FuncOp function : functions) {
    Liveness liveness(function);
    auto visit = [&](Operation *operation, ArrayRef<Value> currentlyLive) {
      SmallVector<Value> live(currentlyLive.begin(), currentlyLive.end());
      // Operands dying at this operation still need distinct addresses while
      // the Udon extern or copy sequence consumes them. They and the results
      // are live here already; one that is not is paired here.
      SmallVector<Value> extra;
      auto addExtra = [&](Value value) {
        if (result.ordinals.contains(value) &&
            !llvm::binary_search(currentlyLive, value, byOrdinal) &&
            !llvm::is_contained(extra, value))
          extra.push_back(value);
      };
      llvm::for_each(operation->getOperands(), addExtra);
      llvm::for_each(operation->getResults(), addExtra);
      if (!extra.empty()) {
        llvm::append_range(live, extra);
        llvm::sort(live, byOrdinal);
        live.erase(std::unique(live.begin(), live.end()), live.end());
        for (Value value : extra)
          for (Value other : live)
            addInterference(value, other);
      }

      SmallVector<SmallVector<Value>> simultaneousGroups;
      if (auto branch = dyn_cast<cf::BranchOp>(operation)) {
        SmallVector<Value> simultaneous(live.begin(), live.end());
        for (BlockArgument argument : branch.getDest()->getArguments())
          if (result.ordinals.contains(argument))
            simultaneous.push_back(argument);
        simultaneousGroups.push_back(std::move(simultaneous));
      } else if (auto branch = dyn_cast<cf::CondBranchOp>(operation)) {
        for (Block *destination :
             {branch.getTrueDest(), branch.getFalseDest()}) {
          SmallVector<Value> simultaneous(live.begin(), live.end());
          for (BlockArgument argument : destination->getArguments())
            if (result.ordinals.contains(argument))
              simultaneous.push_back(argument);
          simultaneousGroups.push_back(std::move(simultaneous));
        }
      } else if (auto branch = dyn_cast<cf::SwitchOp>(operation)) {
        for (Block *destination : branch.getCaseDestinations()) {
          SmallVector<Value> simultaneous(live.begin(), live.end());
          for (BlockArgument argument : destination->getArguments())
            if (result.ordinals.contains(argument))
              simultaneous.push_back(argument);
          simultaneousGroups.push_back(std::move(simultaneous));
        }
        SmallVector<Value> simultaneous(live.begin(), live.end());
        for (BlockArgument argument :
             branch.getDefaultDestination()->getArguments())
          if (result.ordinals.contains(argument))
            simultaneous.push_back(argument);
        simultaneousGroups.push_back(std::move(simultaneous));
      } else {
        FlatSymbolRefAttr directCalleeAttr;
        if (auto call = dyn_cast<func::CallOp>(operation))
          directCalleeAttr = call.getCalleeAttr();
        else if (auto call = dyn_cast<::vrc::udonhl::CallOp>(operation))
          directCalleeAttr = call.getCalleeAttr();
        func::FuncOp callee;
        if (directCalleeAttr)
          callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              operation, directCalleeAttr);
        if (callee && functionSet.contains(callee.getOperation())) {
          SmallVector<Value> simultaneous;
          for (Value value : live)
            if (value.getDefiningOp() != operation)
              simultaneous.push_back(value);
          for (BlockArgument argument : callee.getArguments())
            if (result.ordinals.contains(argument))
              simultaneous.push_back(argument);
          simultaneousGroups.push_back(std::move(simultaneous));
        } else {
          simultaneousGroups.push_back(live);
        }
      }
      for (SmallVector<Value> &simultaneous : simultaneousGroups) {
        llvm::sort(simultaneous, [&](Value left, Value right) {
          return result.ordinals.lookup(left) < result.ordinals.lookup(right);
        });
        simultaneous.erase(
            std::unique(simultaneous.begin(), simultaneous.end()),
            simultaneous.end());
      }
      result.simultaneousValueGroups.try_emplace(operation,
                                                 std::move(simultaneousGroups));

      if (auto branch = dyn_cast<cf::BranchOp>(operation)) {
        addParallelCopyInterference(branch.getDestOperands(), branch.getDest());
      } else if (auto branch = dyn_cast<cf::CondBranchOp>(operation)) {
        addParallelCopyInterference(branch.getTrueDestOperands(),
                                    branch.getTrueDest());
        addParallelCopyInterference(branch.getFalseDestOperands(),
                                    branch.getFalseDest());
      } else if (auto branch = dyn_cast<cf::SwitchOp>(operation)) {
        for (auto [caseIndex, destination] :
             llvm::enumerate(branch.getCaseDestinations()))
          addParallelCopyInterference(branch.getCaseOperands(caseIndex),
                                      destination);
        addParallelCopyInterference(branch.getDefaultOperands(),
                                    branch.getDefaultDestination());
      }

      FlatSymbolRefAttr calleeAttr;
      if (auto call = dyn_cast<func::CallOp>(operation))
        calleeAttr = call.getCalleeAttr();
      else if (auto call = dyn_cast<::vrc::udonhl::CallOp>(operation))
        calleeAttr = call.getCalleeAttr();
      if (!calleeAttr)
        return;
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          operation, calleeAttr);
      if (!callee || !functionSet.contains(callee.getOperation()))
        return;
      for (Value operand : operation->getOperands())
        if (result.ordinals.contains(operand))
          for (BlockArgument argument : callee.getArguments())
            if (result.ordinals.contains(argument))
              addInterference(operand, argument);
      SmallVector<Operation *> activations{callee.getOperation()};
      llvm::append_range(activations, reachable[callee.getOperation()]);
      for (Value callerValue : live) {
        if (callerValue.getDefiningOp() == operation ||
            liveness.isDeadAfter(callerValue, operation))
          continue;
        for (Operation *activation : activations)
          for (Value calleeValue : result.functionValues[activation])
            addInterference(callerValue, calleeValue);
      }
    };
    forEachSimultaneouslyLive(
        function, liveness,
        [&](Value value) -> std::optional<unsigned> {
          if (!result.ordinals.contains(value))
            return std::nullopt;
          return keyOf(value);
        },
        byOrdinal, addInterference, visit);
  }
  return result;
}

} // namespace vrc
