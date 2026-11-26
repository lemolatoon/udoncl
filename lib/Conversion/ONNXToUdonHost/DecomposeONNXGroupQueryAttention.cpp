// Rewrites com.microsoft::GroupQueryAttention of one new position into the
// attention of a Llama export, under the all-ones attention mask contract.
//
// ONNX Runtime (onnxruntime 1.23.2 contrib_ops/cpu/bert/
// group_query_attention.cc and gqa_attention_base.h) reads, per batch,
// past_seqlen = seqlens_k + 1 - S positions of the past, appends the S new
// keys and values (the presents), and lets new position i attend to the
// first past_seqlen + i + 1 positions with softmax(scale * Q K^T) V, query
// head h reading key/value head h / (num_heads / kv_num_heads).
//
// The ONNX Runtime GenAI decoder export computes seqlens_k as
// Cast(ReduceSum(attention_mask, axis 1) - 1) and total_sequence_length as
// Cast(attention_mask.shape[1]). A Host that binds an all-ones mask of
// past + S positions (as the TinyLlama Hosts do) therefore gives
// past_seqlen = past and lets the one new position (S = 1) attend to every
// position of Concat(past, new). Under that contract, which the rewrite
// checks structurally (the exact mask subgraph of a graph-input mask whose
// extent is the past extent + 1), the operator is
//
//   present_k = Concat(past_k, K)            present_v = Concat(past_v, V)
//   scores = MatMul(Q, Transpose(Repeat(present_k)) * scale)
//   output = MatMul(Softmax(scores), Repeat(present_v))
//
// where Repeat is the Unsqueeze/Expand/Reshape of a Llama export that
// udoncl-fold-onnx-repeated-matmul-operand folds into the MatMuls, and the
// presents are graph outputs that are in-place Concats of their pasts. The
// mask values themselves are never read.

#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <cmath>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXGROUPQUERYATTENTIONPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
Operation *producer(Value value, StringRef name) {
  Operation *operation = value ? value.getDefiningOp() : nullptr;
  if (!operation || operation->getName().getStringRef() != name)
    return nullptr;
  return operation;
}

bool castsTo(Operation *cast, unsigned width) {
  if (!cast)
    return false;
  auto to = cast->getAttrOfType<TypeAttr>("to");
  return to && to.getValue().isInteger(width);
}

bool hasValues(Value value, ArrayRef<int64_t> expected) {
  auto values = onnx_rewrite::constantIntegers(value);
  return values && ArrayRef<int64_t>(*values) == expected;
}

/// The extent of `axis` of a graph input: a bounded symbol plus an offset,
/// or a static extent (empty symbol).
struct Extent {
  StringRef symbol;
  int64_t offset;
};
std::optional<Extent> inputExtent(Value value, int64_t axis) {
  auto argument = dyn_cast<BlockArgument>(value);
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!argument || !type || axis >= type.getRank())
    return std::nullopt;
  if (!type.isDynamicDim(axis))
    return Extent{StringRef(), type.getDimSize(axis)};
  auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
  auto expressions = function ? function.getArgAttrOfType<ArrayAttr>(
                                    argument.getArgNumber(), "udoncl.dim_exprs")
                              : ArrayAttr();
  if (!expressions)
    return std::nullopt;
  for (Attribute entry : expressions) {
    auto dictionary = dyn_cast<DictionaryAttr>(entry);
    auto entryAxis =
        dictionary ? dictionary.getAs<IntegerAttr>("axis") : IntegerAttr();
    auto symbol =
        dictionary ? dictionary.getAs<StringAttr>("symbol") : StringAttr();
    auto offset =
        dictionary ? dictionary.getAs<IntegerAttr>("offset") : IntegerAttr();
    if (entryAxis && symbol && offset && entryAxis.getInt() == axis)
      return Extent{symbol.getValue(), offset.getInt()};
  }
  return std::nullopt;
}

/// The graph-input mask of seqlens_k = Cast<i32>(ReduceSum(mask, [1],
/// keepdims 0) - 1), in the forms the import canonicalizes it to.
Value seqlensMask(Value seqlens) {
  Operation *cast = producer(seqlens, "onnx.Cast");
  if (!castsTo(cast, 32))
    return {};
  Value last = cast->getOperand(0);
  Value count;
  if (Operation *sub = producer(last, "onnx.Sub")) {
    if (hasValues(sub->getOperand(1), {1}))
      count = sub->getOperand(0);
  } else if (Operation *add = producer(last, "onnx.Add")) {
    if (hasValues(add->getOperand(1), {-1}))
      count = add->getOperand(0);
  }
  Operation *sum = producer(count, "onnx.ReduceSum");
  if (!sum ||
      onnx_rewrite::integerAttribute(sum, "keepdims").value_or(1) != 0 ||
      sum->getNumOperands() != 2 || !hasValues(sum->getOperand(1), {1}))
    return {};
  return sum->getOperand(0);
}

/// The graph-input mask of total_sequence_length = Cast<i32>(mask.shape[1]),
/// as Gather(Shape(mask), 1) or Squeeze(Dim(mask, 1)).
Value totalLengthMask(Value total) {
  Operation *cast = producer(total, "onnx.Cast");
  if (!castsTo(cast, 32))
    return {};
  Value extent = cast->getOperand(0);
  if (Operation *squeeze = producer(extent, "onnx.Squeeze"))
    extent = squeeze->getOperand(0);
  if (Operation *dim = producer(extent, "onnx.Dim"))
    return onnx_rewrite::integerAttribute(dim, "axis").value_or(-1) == 1
               ? dim->getOperand(0)
               : Value();
  Operation *gather = producer(extent, "onnx.Gather");
  Operation *shape =
      gather ? producer(gather->getOperand(0), "onnx.Shape") : nullptr;
  if (!shape || onnx_rewrite::integerAttribute(gather, "axis").value_or(0) ||
      !hasValues(gather->getOperand(1), {1}) ||
      onnx_rewrite::integerAttribute(shape, "start").value_or(0) != 0 ||
      onnx_rewrite::integerAttribute(shape, "end"))
    return {};
  return shape->getOperand(0);
}

/// Whether total_sequence_length is a constant that equals the static
/// extent of the mask, the form Cast(mask.shape[1]) folds to when the mask
/// has a static shape.
bool isStaticExtent(Value total, Value mask) {
  Operation *cast = producer(total, "onnx.Cast");
  Value extent = cast && castsTo(cast, 32) ? cast->getOperand(0) : total;
  auto values = onnx_rewrite::constantIntegers(extent);
  auto type = dyn_cast<RankedTensorType>(mask.getType());
  return values && values->size() == 1 && type && type.getRank() == 2 &&
         !type.isDynamicDim(1) && (*values)[0] == type.getDimSize(1);
}

struct DecomposeONNXGroupQueryAttentionPass
    : impl::DecomposeONNXGroupQueryAttentionPassBase<
          DecomposeONNXGroupQueryAttentionPass> {
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      llvm::DenseMap<Attribute, Value> constants;
      SmallVector<Operation *> attentions;
      function.walk([&](Operation *operation) {
        if (onnx_rewrite::isCustom(operation, "com.microsoft",
                                   "GroupQueryAttention"))
          attentions.push_back(operation);
      });
      for (Operation *attention : attentions)
        rewrite(attention, constants);
      // A present is a graph output; its Concat is typed more precisely
      // than the declared output.
      onnx_rewrite::updateResultTypes(function);
    }
  }

  static void rewrite(Operation *attention,
                      llvm::DenseMap<Attribute, Value> &constants) {
    if (attention->getNumOperands() < 7 || attention->getNumResults() != 3)
      return;
    for (unsigned index = 7; index < attention->getNumOperands(); ++index)
      if (!onnx_rewrite::isNone(attention->getOperand(index)))
        return;
    Value query = attention->getOperand(0);
    Value key = attention->getOperand(1);
    Value value = attention->getOperand(2);
    Value pastKey = attention->getOperand(3);
    Value pastValue = attention->getOperand(4);
    auto queryType = dyn_cast<RankedTensorType>(query.getType());
    auto keyType = dyn_cast<RankedTensorType>(key.getType());
    auto pastType = dyn_cast<RankedTensorType>(pastKey.getType());
    int64_t heads =
        onnx_rewrite::integerAttribute(attention, "num_heads").value_or(0);
    int64_t kvHeads =
        onnx_rewrite::integerAttribute(attention, "kv_num_heads").value_or(0);
    if (!queryType || !keyType || !pastType || keyType != value.getType() ||
        pastType != pastValue.getType() || queryType.getRank() != 3 ||
        keyType.getRank() != 3 || pastType.getRank() != 4 ||
        !queryType.hasStaticShape() || !keyType.hasStaticShape() ||
        !queryType.getElementType().isF32() ||
        keyType.getElementType() != queryType.getElementType() ||
        pastType.getElementType() != queryType.getElementType() || heads < 1 ||
        kvHeads < 1 || heads % kvHeads != 0 ||
        onnx_rewrite::integerAttribute(attention, "do_rotary").value_or(0) ||
        onnx_rewrite::integerAttribute(attention, "local_window_size")
                .value_or(-1) != -1 ||
        onnx_rewrite::floatAttribute(attention, "softcap").value_or(0.0) != 0.0)
      return;
    int64_t batch = queryType.getDimSize(0);
    int64_t sequence = queryType.getDimSize(1);
    int64_t hidden = queryType.getDimSize(2);
    if (sequence != 1 || hidden % heads != 0 ||
        keyType.getDimSize(0) != batch || keyType.getDimSize(1) != sequence)
      return;
    int64_t headSize = hidden / heads;
    if (keyType.getDimSize(2) != kvHeads * headSize ||
        pastType.getDimSize(0) != batch || pastType.getDimSize(1) != kvHeads ||
        pastType.getDimSize(3) != headSize)
      return;

    // The all-ones mask contract: both lengths come from one graph-input
    // mask whose extent is the past extent plus the new position.
    Value mask = seqlensMask(attention->getOperand(5));
    if (!mask || (mask != totalLengthMask(attention->getOperand(6)) &&
                  !isStaticExtent(attention->getOperand(6), mask)))
      return;
    std::optional<Extent> maskExtent = inputExtent(mask, 1);
    std::optional<Extent> pastExtent = inputExtent(pastKey, 2);
    std::optional<Extent> pastValueExtent = inputExtent(pastValue, 2);
    if (!maskExtent || !pastExtent || !pastValueExtent ||
        maskExtent->symbol != pastExtent->symbol ||
        maskExtent->offset != pastExtent->offset + sequence ||
        pastValueExtent->symbol != pastExtent->symbol ||
        pastValueExtent->offset != pastExtent->offset)
      return;

    double scale = onnx_rewrite::floatAttribute(attention, "scale").value_or(0);
    if (scale == 0.0)
      scale = 1.0 / std::sqrt(static_cast<double>(headSize));
    int64_t groups = heads / kvHeads;
    int64_t past = pastType.getDimSize(2);
    int64_t total = ShapedType::isDynamic(past) ? past : past + sequence;
    Type element = queryType.getElementType();
    auto tensor = [&](ArrayRef<int64_t> shape) {
      return RankedTensorType::get(shape, element);
    };

    OpBuilder builder(attention);
    onnx_rewrite::ONNXBuilder onnx(builder, attention->getLoc(), constants);
    // [B, S, n * H] -> [B, n, S, H].
    auto headsFirst = [&](Value input, int64_t count) {
      Value split = onnx.reshape(input, {batch, sequence, count, headSize},
                                 tensor({batch, sequence, count, headSize}));
      return onnx.transpose(split, {0, 2, 1, 3},
                            tensor({batch, count, sequence, headSize}));
    };
    auto present = [&](Value pastInput, Value input) {
      return onnx.create("onnx.Concat", {pastInput, headsFirst(input, kvHeads)},
                         tensor({batch, kvHeads, total, headSize}),
                         {builder.getNamedAttr("axis", onnx.signedInteger(2))});
    };
    // [B, kv, T, H] -> [B, kv * groups, T, H], each head repeated for its
    // group of query heads.
    auto repeated = [&](Value cache) {
      Value unsqueezed =
          onnx.create("onnx.Unsqueeze", {cache, onnx.integers({2})},
                      tensor({batch, kvHeads, 1, total, headSize}));
      Value expanded = onnx.create(
          "onnx.Expand",
          {unsqueezed, onnx.integers({batch, kvHeads, groups, 1, headSize})},
          tensor({batch, kvHeads, groups, total, headSize}));
      return onnx.reshape(expanded, {batch, heads, -1, headSize},
                          tensor({batch, heads, total, headSize}));
    };
    Value presentKey = present(pastKey, key);
    Value presentValue = present(pastValue, value);
    Value q = headsFirst(query, heads);
    Value keys = onnx.transpose(repeated(presentKey), {0, 1, 3, 2},
                                tensor({batch, heads, headSize, total}));
    Value scaled =
        onnx.create("onnx.Mul", {keys, onnx.scalar(static_cast<float>(scale))},
                    keys.getType());
    Value scores = onnx.create("onnx.MatMul", {q, scaled},
                               tensor({batch, heads, sequence, total}));
    Value probabilities =
        onnx.create("onnx.Softmax", {scores}, scores.getType(),
                    {builder.getNamedAttr("axis", onnx.signedInteger(-1))});
    Value context =
        onnx.create("onnx.MatMul", {probabilities, repeated(presentValue)},
                    tensor({batch, heads, sequence, headSize}));
    Value sequenceFirst = onnx.transpose(
        context, {0, 2, 1, 3}, tensor({batch, sequence, heads, headSize}));
    Value output =
        onnx.reshape(sequenceFirst, {batch, sequence, hidden}, queryType);
    attention->getResult(0).replaceAllUsesWith(output);
    attention->getResult(1).replaceAllUsesWith(presentKey);
    attention->getResult(2).replaceAllUsesWith(presentValue);
    attention->erase();
  }
};
} // namespace
} // namespace vrc
