#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringSwitch.h"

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

/// Computes the chain in chunks of `chunk` (batch) entries of the flattened
/// leading axes and replaces the result of its last MatMul.
void split(const Chain &chain, ArrayRef<int64_t> lead, int64_t rank,
           int64_t chunk) {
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
  SmallVector<Value> pieces;
  for (int64_t start = 0; start < batches; start += chunk) {
    int64_t size = std::min(chunk, batches - start);
    llvm::DenseMap<Value, Value> mapped;
    auto operandOf = [&](Value value) -> Value {
      if (Value inside = mapped.lookup(value))
        return inside;
      Value whole = flat.lookup(value);
      if (!sliced.lookup(value))
        return whole;
      auto type = cast<RankedTensorType>(whole.getType());
      SmallVector<int64_t> shape(type.getShape());
      shape[0] = size;
      return onnx.slice(whole, 0, start, start + size,
                        RankedTensorType::get(shape, type.getElementType()));
    };
    for (Operation *operation : chain.operations) {
      SmallVector<Value> operands;
      for (Value operand : operation->getOperands())
        operands.push_back(operandOf(operand));
      auto type = cast<RankedTensorType>(operation->getResult(0).getType());
      SmallVector<int64_t> shape{size};
      llvm::append_range(shape, trailing(type));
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
    pieces.push_back(mapped.lookup(last->getResult(0)));
  }
  // The chunks are joined two at a time, in order: the Device re-indexing
  // Concat takes two operands.
  auto result = cast<RankedTensorType>(last->getResult(0).getType());
  Value concatenated = pieces.front();
  int64_t joined = cast<RankedTensorType>(concatenated.getType()).getDimSize(0);
  for (Value piece : ArrayRef<Value>(pieces).drop_front()) {
    joined += cast<RankedTensorType>(piece.getType()).getDimSize(0);
    SmallVector<int64_t> shape{joined};
    llvm::append_range(shape, trailing(result));
    concatenated =
        onnx.create("onnx.Concat", {concatenated, piece},
                    RankedTensorType::get(shape, result.getElementType()),
                    {builder.getNamedAttr("axis", onnx.signedInteger(0))});
  }
  Value restored = onnx.reshape(concatenated, result.getShape(), result);
  last->getResult(0).replaceAllUsesWith(restored);
  for (Operation *operation : llvm::reverse(chain.operations))
    operation->erase();
}

struct SplitONNXOversizedBatchedProductsPass
    : impl::SplitONNXOversizedBatchedProductsPassBase<
          SplitONNXOversizedBatchedProductsPass> {
  void runOnOperation() override {
    SmallVector<Operation *> products;
    getOperation().walk([&](Operation *operation) {
      if (named(operation, "onnx.MatMul"))
        products.push_back(operation);
    });
    for (Operation *first : products) {
      auto type = dyn_cast<RankedTensorType>(first->getResult(0).getType());
      if (!type || !type.hasStaticShape() || type.getRank() < 3 ||
          type.getNumElements() <= vrcgpu::gatherMaxWords)
        continue;
      int64_t rank = type.getRank();
      ArrayRef<int64_t> lead = type.getShape().drop_back(2);
      int64_t words = product(type.getShape().take_back(2));
      if (words > vrcgpu::gatherMaxWords)
        continue;
      std::optional<Chain> chain = matchChain(first, lead, rank);
      if (!chain)
        continue;
      split(*chain, lead, rank, vrcgpu::gatherMaxWords / words);
    }
  }
};
} // namespace
} // namespace vrc
