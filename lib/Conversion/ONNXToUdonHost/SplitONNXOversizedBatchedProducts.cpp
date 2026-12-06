#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRCGPU/VRCGPUDialect.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"

#include "ONNXAttentionTilePlan.h"
#include "ONNXHostFusion.h"
#include "ONNXHostPlan.h"
#include "ONNXRewriteSupport.h"
#include "TiledAttentionDevice.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <utility>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_SPLITONNXOVERSIZEDBATCHEDPRODUCTSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
bool named(Operation *operation, StringRef name) {
  return operation && operation->getName().getStringRef() == name;
}

int64_t product(ArrayRef<int64_t> values) {
  int64_t result = 1;
  for (int64_t value : values)
    result *= value;
  return result;
}

/// How an operand of the chain relates to the leading (batch) axes of the
/// oversized product: it varies along all of them (sliced per chunk) or
/// broadcasts along all of them (shared by every chunk).
enum class Role { Sliced, Shared };

/// The role of `value` against leading axes `lead` of rank-`rank` results.
std::optional<Role> roleOf(Value value, ArrayRef<int64_t> lead, int64_t rank) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape() || type.getRank() > rank)
    return std::nullopt;
  int64_t covered = type.getRank() - (rank - static_cast<int64_t>(lead.size()));
  if (covered <= 0)
    return Role::Shared;
  ArrayRef<int64_t> leading = type.getShape().take_front(covered);
  if (llvm::all_of(leading, [](int64_t extent) { return extent == 1; }))
    return Role::Shared;
  if (covered == static_cast<int64_t>(lead.size()) &&
      leading == lead.take_back(covered))
    return Role::Sliced;
  return std::nullopt;
}

bool isUnaryElementwise(Operation *operation) {
  return llvm::StringSwitch<bool>(operation->getName().getStringRef())
      .Cases({"onnx.Exp", "onnx.Sigmoid", "onnx.Relu", "onnx.Tanh"}, true)
      .Cases({"onnx.Neg", "onnx.Sqrt", "onnx.Erf", "onnx.Abs"}, true)
      .Case("onnx.Identity", true)
      .Default(false);
}

bool isBinaryElementwise(Operation *operation) {
  return llvm::StringSwitch<bool>(operation->getName().getStringRef())
      .Cases({"onnx.Add", "onnx.Sub", "onnx.Mul", "onnx.Div"}, true)
      .Cases({"onnx.Pow", "onnx.Max", "onnx.Min"}, true)
      .Default(false);
}

/// The chain from the oversized product `first` to the MatMul that reduces
/// it, or nothing when it is not one that the leading axes split.
struct Chain {
  SmallVector<Operation *> operations; // first ... last, in order
};

std::optional<Chain> matchChain(Operation *first, ArrayRef<int64_t> lead,
                                int64_t rank) {
  Chain chain;
  chain.operations.push_back(first);
  for (unsigned index = 0; index != 2; ++index)
    if (!roleOf(first->getOperand(index), lead, rank))
      return std::nullopt;
  Value current = first->getResult(0);
  auto type = cast<RankedTensorType>(current.getType());
  while (true) {
    if (!current.hasOneUse())
      return std::nullopt;
    Operation *user = *current.getUsers().begin();
    if (user->getNumResults() != 1)
      return std::nullopt;
    if (named(user, "onnx.MatMul")) {
      auto result = dyn_cast<RankedTensorType>(user->getResult(0).getType());
      if (user->getOperand(0) != current || !result ||
          !result.hasStaticShape() || result.getRank() != rank ||
          result.getShape().take_front(lead.size()) != lead ||
          !roleOf(user->getOperand(1), lead, rank) ||
          result.getNumElements() > vrcgpu::gatherMaxWords)
        return std::nullopt;
      chain.operations.push_back(user);
      return chain;
    }
    if (user->getResult(0).getType() != type)
      return std::nullopt;
    if (named(user, "onnx.Softmax")) {
      int64_t axis = onnx_rewrite::integerAttribute(user, "axis").value_or(-1);
      if (axis < 0)
        axis += rank;
      if (axis < static_cast<int64_t>(lead.size()) || axis >= rank)
        return std::nullopt;
    } else if (isBinaryElementwise(user)) {
      Value other = user->getOperand(0) == current ? user->getOperand(1)
                                                   : user->getOperand(0);
      if (user->getNumOperands() != 2 || other == current ||
          !roleOf(other, lead, rank))
        return std::nullopt;
    } else if (!isUnaryElementwise(user)) {
      return std::nullopt;
    }
    chain.operations.push_back(user);
    current = user->getResult(0);
  }
}

/// Unlike batch slicing, query slicing must distinguish a MatMul input's
/// contraction axis from the query axis. The matching chain already proves
/// that its intermediates have one user and retain the scores' shape.
std::optional<llvm::DenseSet<Value>> queryInputs(const Chain &chain,
                                                 int64_t rank, int64_t rows) {
  Value lhs = chain.operations.front()->getOperand(0);
  auto lhsType = cast<RankedTensorType>(lhs.getType());
  if (lhsType.getRank() < 2 ||
      lhsType.getDimSize(lhsType.getRank() - 2) != rows)
    return std::nullopt;
  llvm::DenseSet<Value> inputs{lhs};
  Value current = chain.operations.front()->getResult(0);
  bool hasSoftmax = false;
  for (Operation *operation :
       ArrayRef(chain.operations).drop_front().drop_back()) {
    if (named(operation, "onnx.Softmax")) {
      int64_t axis =
          onnx_rewrite::integerAttribute(operation, "axis").value_or(-1);
      if (axis != -1 && axis != rank - 1)
        return std::nullopt;
      hasSoftmax = true;
    } else if (isBinaryElementwise(operation)) {
      Value other = operation->getOperand(0) == current
                        ? operation->getOperand(1)
                        : operation->getOperand(0);
      auto type = cast<RankedTensorType>(other.getType());
      if (type.getRank() >= 2) {
        int64_t extent = type.getDimSize(type.getRank() - 2);
        if (extent != 1 && extent != rows)
          return std::nullopt;
        if (extent != 1)
          inputs.insert(other);
      }
    }
    current = operation->getResult(0);
  }
  auto result =
      cast<RankedTensorType>(chain.operations.back()->getResult(0).getType());
  if (!hasSoftmax || result.getDimSize(rank - 2) != rows ||
      inputs.contains(chain.operations.front()->getOperand(1)) ||
      inputs.contains(chain.operations.back()->getOperand(1)))
    return std::nullopt;
  return inputs;
}

bool launchFits(int64_t words, int64_t loads, int64_t budget,
                int64_t fragmentWeight) {
  if (words <= 0 || words > vrcgpu::gatherMaxWords)
    return false;
  int64_t unitBudget = budget / words;
  return loads <= unitBudget && fragmentWeight <= unitBudget - loads;
}

/// Fit the early graph to plausible compact launches. The linked Device
/// partition pass checks the actual shape, padding and Device costs, since
/// exact fusion and texture allocation have not happened at this point.
bool queryRowsFit(int64_t rows, int64_t keys, int64_t queryDepth,
                  int64_t valueDepth, int64_t deviceBudget,
                  int64_t fragmentWeight, unsigned texelWords) {
  auto fits = [&](int64_t outputWords, int64_t loads) {
    return launchFits(outputWords, loads, deviceBudget, fragmentWeight);
  };
  if (queryDepth > vrcgpu::gatherMaxWords ||
      rows > vrcgpu::gatherMaxWords / keys ||
      rows > vrcgpu::gatherMaxWords / valueDepth)
    return false;
  // The library SGEMM family may reduce active loads to logical output
  // elements. Its exact dispatch shape is only known after Host lowering.
  if (!fits(llvm::alignTo(rows * keys, texelWords), 2 * queryDepth) ||
      !fits(llvm::alignTo(rows * valueDepth, texelWords), 2 * keys))
    return false;
  const int64_t operandLoads = deviceFusionMaxReductionOperandLoads;
  const auto reduction =
      chooseDeviceRowReduction({rows, keys, operandLoads, 12 * operandLoads + 3,
                                deviceRowStatisticsWords});
  int64_t scoreSurface = vrcgpu::gatherRowPaddedWords(rows * keys);
  if (!reduction.chunks)
    return fits(scoreSurface, (2 * keys + 1) * operandLoads);
  return fits(vrcgpu::gatherRowPaddedWords(2 * rows * reduction.chunks),
              2 * reduction.chunkLength * operandLoads) &&
         fits(scoreSurface, 3 * reduction.chunks + operandLoads);
}

bool canLoopAttention(const Chain &chain, ArrayRef<int64_t> lead, int64_t rank,
                      int64_t rows, int64_t rowChunk, int64_t budget,
                      int64_t fragmentWeight) {
  auto operations = ArrayRef(chain.operations);
  Value queryValue = operations.front()->getOperand(0);
  Value key = operations.front()->getOperand(1);
  Value value = operations.back()->getOperand(1);
  uint64_t tileCount = static_cast<uint64_t>(product(lead)) *
                       static_cast<uint64_t>(rows / rowChunk);
  if ((operations.size() != 3 && operations.size() != 4) ||
      !named(operations[operations.size() - 2], "onnx.Softmax") || rank > 4 ||
      rows % rowChunk || tileCount < 2 || !llvm::isPowerOf2_64(tileCount) ||
      queryValue == key || queryValue == value || key == value)
    return false;
  if (operations.size() == 4) {
    Operation *scale = operations[1];
    if (!named(scale, "onnx.Mul"))
      return false;
    Value scores = operations.front()->getResult(0);
    Value value = scale->getOperand(scale->getOperand(0) == scores ? 1 : 0);
    auto type = cast<RankedTensorType>(value.getType());
    if (!type.getElementType().isF32() || type.getNumElements() != 1)
      return false;
  }
  auto shape = [&](Operation *operation) {
    return cast<RankedTensorType>(operation->getResult(0).getType());
  };
  auto scores = shape(operations.front());
  auto output = shape(operations.back());
  auto query = cast<RankedTensorType>(queryValue.getType());
  int64_t keys = scores.getShape().back();
  int64_t queryDepth = query.getShape().back();
  int64_t valueDepth = output.getShape().back();
  if (scores.getNumElements() > vrcgpu::gatherMaxWords)
    return false;
  auto fits = [&](int64_t elements, int64_t loads) {
    return launchFits(attentionTileSurface(elements).words(), loads, budget,
                      fragmentWeight);
  };
  if (!fits(rowChunk * queryDepth, 1) || !fits(queryDepth * keys, 1) ||
      !fits(keys * valueDepth, 1) || !fits(rowChunk * keys, 2 * queryDepth) ||
      !fits(rowChunk * valueDepth, 2 * keys) ||
      !fits(output.getNumElements(), 2))
    return false;
  return llvm::all_of(operations, [](Operation *operation) {
    auto type = cast<RankedTensorType>(operation->getResult(0).getType());
    return type.getElementType().isF32();
  });
}

/// Computes the chain in chunks of `chunk` (batch) entries of the flattened
/// leading axes and, when provided, in blocks of independent query rows.
void split(const Chain &chain, ArrayRef<int64_t> lead, int64_t rank,
           int64_t chunk, int64_t rowChunk = 0,
           const llvm::DenseSet<Value> &rowInputs = {}) {
  Operation *last = chain.operations.back();
  OpBuilder builder(last);
  llvm::DenseMap<Attribute, Value> constants;
  onnx_rewrite::ONNXBuilder onnx(builder, last->getLoc(), constants);
  int64_t batches = product(lead);
  int64_t leading = lead.size();
  auto trailing = [&](RankedTensorType type) {
    return type.getShape().drop_front(type.getRank() - (rank - leading));
  };
  // Flatten every operand that enters the chain once.
  llvm::DenseMap<Value, Value> flat;
  llvm::DenseMap<Value, bool> sliced;
  auto enter = [&](Value value) {
    if (flat.count(value))
      return;
    auto type = cast<RankedTensorType>(value.getType());
    Role role = *roleOf(value, lead, rank);
    sliced[value] = role == Role::Sliced;
    SmallVector<int64_t> shape;
    if (role == Role::Sliced)
      shape.push_back(batches);
    else if (type.getRank() > rank - leading)
      shape.push_back(1);
    else {
      flat[value] = value;
      return;
    }
    llvm::append_range(shape, trailing(type));
    flat[value] = onnx.reshape(
        value, shape, RankedTensorType::get(shape, type.getElementType()));
  };
  llvm::DenseSet<Operation *> inChain(chain.operations.begin(),
                                      chain.operations.end());
  for (Operation *operation : chain.operations)
    for (Value operand : operation->getOperands())
      if (!operand.getDefiningOp() || !inChain.count(operand.getDefiningOp()))
        enter(operand);
  auto concatenate = [&](Value left, Value right, int64_t axis) {
    auto type = cast<RankedTensorType>(left.getType());
    auto other = cast<RankedTensorType>(right.getType());
    SmallVector<int64_t> shape(type.getShape());
    shape[axis] += other.getDimSize(axis);
    return onnx.create(
        "onnx.Concat", {left, right},
        RankedTensorType::get(shape, type.getElementType()),
        {builder.getNamedAttr("axis", onnx.signedInteger(axis))});
  };
  // Merge adjacent completed blocks as soon as both exist. Waiting until the
  // entire row/head group is emitted keeps all PV products live at once.
  auto append = [&](SmallVectorImpl<Value> &pending, Value piece,
                    int64_t axis) {
    for (Value &left : pending) {
      if (!left) {
        left = piece;
        return;
      }
      piece = concatenate(std::exchange(left, Value()), piece, axis);
    }
    pending.push_back(piece);
  };
  auto finish = [&](ArrayRef<Value> pending, int64_t axis) {
    Value joined;
    for (Value left : pending)
      if (left)
        joined = joined ? concatenate(left, joined, axis) : left;
    return joined;
  };
  auto result = cast<RankedTensorType>(last->getResult(0).getType());
  int64_t rows = result.getDimSize(rank - 2);
  SmallVector<Value> pieces;
  for (int64_t start = 0; start < batches; start += chunk) {
    int64_t size = std::min(chunk, batches - start);
    llvm::DenseMap<Value, Value> batchInputs;
    auto batchInput = [&](Value value) -> Value {
      Value whole = flat.lookup(value);
      if (!sliced.lookup(value))
        return whole;
      if (Value part = batchInputs.lookup(value))
        return part;
      auto type = cast<RankedTensorType>(whole.getType());
      SmallVector<int64_t> shape(type.getShape());
      shape[0] = size;
      Value part =
          onnx.slice(whole, 0, start, start + size,
                     RankedTensorType::get(shape, type.getElementType()));
      if (rowChunk)
        batchInputs.try_emplace(value, part);
      return part;
    };
    SmallVector<Value> rowPieces;
    int64_t step = rowChunk ? rowChunk : std::max<int64_t>(rows, 1);
    for (int64_t firstRow = 0; firstRow < std::max<int64_t>(rows, 1);
         firstRow += step) {
      int64_t count = std::min(step, rows - firstRow);
      llvm::DenseMap<Value, Value> mapped;
      llvm::DenseMap<Value, Value> tileInputs;
      auto operandOf = [&](Value value) -> Value {
        if (Value inside = mapped.lookup(value))
          return inside;
        Value input = batchInput(value);
        if (count == rows || !rowInputs.contains(value))
          return input;
        if (Value tile = tileInputs.lookup(value))
          return tile;
        auto type = cast<RankedTensorType>(input.getType());
        int64_t axis = type.getRank() - 2;
        SmallVector<int64_t> shape(type.getShape());
        shape[axis] = count;
        Value tile =
            onnx.slice(input, axis, firstRow, firstRow + count,
                       RankedTensorType::get(shape, type.getElementType()));
        tileInputs.try_emplace(value, tile);
        return tile;
      };
      for (Operation *operation : chain.operations) {
        SmallVector<Value> operands;
        for (Value operand : operation->getOperands())
          operands.push_back(operandOf(operand));
        auto type = cast<RankedTensorType>(operation->getResult(0).getType());
        SmallVector<int64_t> shape{size};
        llvm::append_range(shape, trailing(type));
        if (rowChunk)
          shape[1] = count;
        NamedAttrList attributes(operation->getAttrDictionary());
        if (named(operation, "onnx.Softmax")) {
          int64_t axis =
              onnx_rewrite::integerAttribute(operation, "axis").value_or(-1);
          if (axis >= 0)
            axis -= rank;
          attributes.set("axis", onnx.signedInteger(axis));
        }
        OperationState state(operation->getLoc(), operation->getName());
        state.addOperands(operands);
        state.addTypes(RankedTensorType::get(shape, type.getElementType()));
        state.addAttributes(attributes.getAttrs());
        mapped[operation->getResult(0)] = builder.create(state)->getResult(0);
      }
      Value piece = mapped.lookup(last->getResult(0));
      if (rowChunk)
        append(rowPieces, piece, 1);
      else
        rowPieces.push_back(piece);
    }
    if (rowChunk)
      append(pieces, finish(rowPieces, 1), 0);
    else
      pieces.push_back(rowPieces.front());
  }
  // Assemble only the outputs of the final product. Joining the intermediate
  // probabilities would allocate the very surface this tiling avoids.
  Value concatenated = rowChunk ? finish(pieces, 0) : pieces.front();
  if (!rowChunk)
    for (Value piece : ArrayRef<Value>(pieces).drop_front())
      concatenated = concatenate(concatenated, piece, 0);
  Value restored = onnx.reshape(concatenated, result.getShape(), result);
  last->getResult(0).replaceAllUsesWith(restored);
  for (Operation *operation : llvm::reverse(chain.operations))
    operation->erase();
}

struct SplitONNXOversizedBatchedProductsPass
    : impl::SplitONNXOversizedBatchedProductsPassBase<
          SplitONNXOversizedBatchedProductsPass> {
  using Base::Base;

  void runOnOperation() override {
    unsigned texelWords =
        vrcgpu::gatherTexelWords(deviceTexelFormat.getValue());
    if (deviceCostBudget < 0 || deviceCostBudget > (int64_t{1} << 30) ||
        fragmentWeight < 0 || !texelWords) {
      getOperation().emitError(
          "invalid target Device budget for ONNX attention");
      return signalPassFailure();
    }
    SmallVector<Operation *> products;
    getOperation().walk([&](Operation *operation) {
      if (named(operation, "onnx.MatMul"))
        products.push_back(operation);
    });
    llvm::SmallPtrSet<Operation *, 32> removed;
    for (Operation *first : products) {
      if (removed.contains(first))
        continue;
      auto type = dyn_cast<RankedTensorType>(first->getResult(0).getType());
      if (!type || !type.hasStaticShape() ||
          type.getRank() < (deviceCostBudget ? 2 : 3))
        continue;
      bool oversized = type.getNumElements() > vrcgpu::gatherMaxWords;
      if (!oversized && deviceCostBudget == 0)
        continue;
      int64_t rank = type.getRank();
      ArrayRef<int64_t> lead = type.getShape().drop_back(2);
      int64_t words = product(type.getShape().take_back(2));
      std::optional<Chain> chain = matchChain(first, lead, rank);
      if (!chain)
        continue;
      if (deviceCostBudget && words > 0) {
        int64_t rows = type.getDimSize(rank - 2);
        int64_t keys = type.getDimSize(rank - 1);
        auto inputs = queryInputs(*chain, rank, rows);
        if (inputs) {
          auto q = cast<RankedTensorType>(first->getOperand(0).getType());
          auto output = cast<RankedTensorType>(
              chain->operations.back()->getResult(0).getType());
          // A gather Concat still has to write the final PV surface. Its
          // largest balanced merge reads one source value at each output.
          bool mergeFits =
              launchFits(vrcgpu::gatherRowPaddedWords(output.getNumElements()),
                         1, deviceCostBudget, fragmentWeight);
          auto fits = [&](int64_t count) {
            return queryRowsFit(count, keys, q.getShape().back(),
                                output.getShape().back(), deviceCostBudget,
                                fragmentWeight, texelWords);
          };
          if (mergeFits && rows > 0 && keys > 0 && q.getShape().back() > 0 &&
              output.getShape().back() > 0 &&
              !fits(type.getNumElements() / keys)) {
            for (int64_t rowChunk = rows; rowChunk > 0; rowChunk /= 2) {
              if (!fits(rowChunk))
                continue;
              removed.insert(chain->operations.begin(),
                             chain->operations.end());
              if (emitLoopPlans &&
                  deviceTexelFormat.getValue() == "rgba32_float" &&
                  canLoopAttention(*chain, lead, rank, rows, rowChunk,
                                   deviceCostBudget, fragmentWeight)) {
                Operation *output = chain->operations.back();
                Builder builder(output->getContext());
                output->setAttr(
                    onnxAttentionTilePlanAttr,
                    builder.getDictionaryAttr({
                        builder.getNamedAttr(
                            "query_rows", builder.getI64IntegerAttr(rowChunk)),
                        builder.getNamedAttr(
                            "device_cost",
                            builder.getI64IntegerAttr(deviceCostBudget)),
                        builder.getNamedAttr(
                            "fragment_weight",
                            builder.getI64IntegerAttr(fragmentWeight)),
                        builder.getNamedAttr(
                            "texel_format",
                            builder.getStringAttr(deviceTexelFormat)),
                    }));
              } else {
                if (emitLoopPlans)
                  first->emitWarning(
                      "could not prove a reusable compact attention loop; "
                      "retained the static attention partition");
                split(*chain, lead, rank, 1, rowChunk, *inputs);
              }
              break;
            }
            if (removed.contains(first))
              continue;
          }
        }
      }
      if (oversized && words <= vrcgpu::gatherMaxWords) {
        removed.insert(chain->operations.begin(), chain->operations.end());
        split(*chain, lead, rank, vrcgpu::gatherMaxWords / words);
      }
    }
  }
};
} // namespace
} // namespace vrc
