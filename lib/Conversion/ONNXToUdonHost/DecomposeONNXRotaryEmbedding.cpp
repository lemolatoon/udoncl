// Rewrites com.microsoft::RotaryEmbedding into the rotate-half form.
//
// ONNX Runtime (onnxruntime 1.23.2 contrib_ops/cpu/bert/rotary_embedding.cc,
// RunRotaryEmbedding) computes for a non-interleaved full rotation of head
// size H = 2 * h, element i of a head at position p:
//
//   out[i] = x[i] * cos[p][i % h] + sign_i * x[(i + h) % H] * sin[p][i % h]
//
// with sign_i = -1 for i < h and +1 otherwise. That is the rotate-half form
// a Hugging Face Llama export spells out,
//
//   out = x * concat(cos[p], cos[p]) + concat(-x[h:], x[:h]) * concat(sin[p],
//   sin[p]),
//
// with the same products and one sum per element. The cache rows are an
// ONNX Gather of the position ids; they are gathered once per cache and
// position ids and shared by every rotation that reads them.

#include "VRC/Conversion/Passes.h"

#include "ONNXRewriteSupport.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DECOMPOSEONNXROTARYEMBEDDINGPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
struct DecomposeONNXRotaryEmbeddingPass
    : impl::DecomposeONNXRotaryEmbeddingPassBase<
          DecomposeONNXRotaryEmbeddingPass> {
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      llvm::DenseMap<Attribute, Value> constants;
      // concat(row, row) of each (cache, position ids), as [B, S, 1, H].
      llvm::DenseMap<std::pair<Value, Value>, Value> tables;
      SmallVector<Operation *> rotations;
      function.walk([&](Operation *operation) {
        if (onnx_rewrite::isCustom(operation, "com.microsoft",
                                   "RotaryEmbedding"))
          rotations.push_back(operation);
      });
      for (Operation *rotation : rotations)
        rewrite(rotation, constants, tables);
    }
  }

  static void rewrite(Operation *rotation,
                      llvm::DenseMap<Attribute, Value> &constants,
                      llvm::DenseMap<std::pair<Value, Value>, Value> &tables) {
    if (rotation->getNumOperands() != 4 || rotation->getNumResults() != 1)
      return;
    Value input = rotation->getOperand(0);
    Value positions = rotation->getOperand(1);
    Value cosCache = rotation->getOperand(2);
    Value sinCache = rotation->getOperand(3);
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto positionType = dyn_cast<RankedTensorType>(positions.getType());
    auto cosType = dyn_cast<RankedTensorType>(cosCache.getType());
    if (!inputType || !positionType || !cosType ||
        cosType != sinCache.getType() || inputType.getRank() != 3 ||
        !inputType.hasStaticShape() || !inputType.getElementType().isF32() ||
        cosType.getElementType() != inputType.getElementType() ||
        cosType.getRank() != 2 || !cosType.hasStaticShape() ||
        positionType.getRank() != 2 || !positionType.hasStaticShape() ||
        !positionType.getElementType().isInteger(64) ||
        positionType.getDimSize(0) != inputType.getDimSize(0) ||
        positionType.getDimSize(1) != inputType.getDimSize(1) ||
        onnx_rewrite::integerAttribute(rotation, "interleaved").value_or(0) !=
            0 ||
        rotation->getResult(0).getType() != inputType)
      return;
    int64_t half = cosType.getDimSize(1);
    int64_t headSize = 2 * half;
    int64_t rotaryDim =
        onnx_rewrite::integerAttribute(rotation, "rotary_embedding_dim")
            .value_or(0);
    int64_t hidden = inputType.getDimSize(2);
    int64_t heads =
        onnx_rewrite::integerAttribute(rotation, "num_heads").value_or(0);
    if (heads == 0 && hidden % headSize == 0)
      heads = hidden / headSize;
    // A partial rotation (rotary_embedding_dim < head size) is not
    // decomposed.
    if (half < 1 || heads < 1 || heads * headSize != hidden ||
        (rotaryDim != 0 && rotaryDim != headSize))
      return;
    int64_t batch = inputType.getDimSize(0);
    int64_t sequence = inputType.getDimSize(1);
    Type element = inputType.getElementType();

    OpBuilder builder(rotation);
    onnx_rewrite::ONNXBuilder onnx(builder, rotation->getLoc(), constants);
    auto table = [&](Value cache) {
      Value &cached = tables[{cache, positions}];
      if (cached)
        return cached;
      auto rows = RankedTensorType::get({batch, sequence, half}, element);
      Value gathered =
          onnx.create("onnx.Gather", {cache, positions}, rows,
                      {builder.getNamedAttr("axis", onnx.signedInteger(0))});
      auto unit = RankedTensorType::get({batch, sequence, 1, half}, element);
      Value unsqueezed =
          onnx.create("onnx.Unsqueeze", {gathered, onnx.integers({2})}, unit);
      cached = onnx.create(
          "onnx.Concat", {unsqueezed, unsqueezed},
          RankedTensorType::get({batch, sequence, 1, headSize}, element),
          {builder.getNamedAttr("axis", onnx.signedInteger(3))});
      return cached;
    };
    Value cos = table(cosCache);
    Value sin = table(sinCache);

    auto headsType =
        RankedTensorType::get({batch, sequence, heads, headSize}, element);
    auto halfType =
        RankedTensorType::get({batch, sequence, heads, half}, element);
    Value x =
        onnx.reshape(input, {batch, sequence, heads, headSize}, headsType);
    Value low = onnx.slice(x, 3, 0, half, halfType);
    Value high = onnx.slice(x, 3, half, headSize, halfType);
    Value negated = onnx.create("onnx.Neg", {high}, halfType);
    Value rotated =
        onnx.create("onnx.Concat", {negated, low}, headsType,
                    {builder.getNamedAttr("axis", onnx.signedInteger(3))});
    Value cosTerm = onnx.create("onnx.Mul", {x, cos}, headsType);
    Value sinTerm = onnx.create("onnx.Mul", {rotated, sin}, headsType);
    Value sum = onnx.create("onnx.Add", {cosTerm, sinTerm}, headsType);
    Value result = onnx.reshape(sum, {batch, sequence, hidden}, inputType);
    rotation->getResult(0).replaceAllUsesWith(result);
    rotation->erase();
  }
};
} // namespace
} // namespace vrc
