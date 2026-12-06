#include "ONNXAttentionTilePlan.h"

#include "ONNXHostGraph.h"
#include "ONNXHostPlan.h"
#include "TiledAttentionDevice.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"
#include <limits>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"

using namespace mlir;

namespace vrc {
namespace {
bool denseF32(const TensorRecord &tensor) {
  return tensor.type.hasStaticShape() && tensor.type.getElementType().isF32() &&
         !tensor.dynamic && tensor.type.getNumElements() > 0 &&
         tensor.type.getNumElements() <= vrcgpu::gatherMaxWords;
}

bool attentionOperand(const TensorRecord &tensor, ArrayRef<int64_t> heads,
                      int64_t major, int64_t minor) {
  if (!denseF32(tensor) || tensor.type.getRank() < 2)
    return false;
  auto shape = tensor.type.getShape();
  auto leading = shape.drop_back(2);
  return shape[shape.size() - 2] == major && shape.back() == minor &&
         (leading == heads ||
          llvm::all_of(leading, [](int64_t size) { return size == 1; }));
}

int64_t integer(mlir::DictionaryAttr attrs, StringRef name) {
  auto attribute = attrs.getAs<IntegerAttr>(name);
  return attribute && attribute.getType().isSignlessInteger(64)
             ? attribute.getInt()
             : -1;
}
} // namespace

FailureOr<SmallVector<ONNXAttentionTilePlan, 1>>
readONNXAttentionTilePlans(ModuleOp module, const GraphRecord &graph) {
  auto marked = [](const NodeRecord &node) {
    return node.attributes && node.attributes.get(onnxAttentionTilePlanAttr);
  };
  if (llvm::none_of(graph.nodes, marked))
    return SmallVector<ONNXAttentionTilePlan, 1>();

  SmallVector<std::optional<unsigned>> producers(graph.tensors.size());
  SmallVector<unsigned> readers(graph.tensors.size(), 0);
  for (auto [index, node] : llvm::enumerate(graph.nodes)) {
    producers[node.output] = index;
    for (int64_t input : node.inputs)
      if (input >= 0)
        ++readers[input];
  }
  for (unsigned output : graph.outputs)
    ++readers[output];

  auto previous = [&](int64_t tensor) -> std::optional<unsigned> {
    if (tensor < 0 || readers[tensor] != 1)
      return std::nullopt;
    return producers[tensor];
  };
  SmallVector<ONNXAttentionTilePlan, 1> plans;
  for (auto [lastIndex, last] : llvm::enumerate(graph.nodes)) {
    if (!marked(last))
      continue;
    auto malformed = [&]() -> InFlightDiagnostic {
      return emitError(last.location.value_or(module.getLoc()),
                       "invalid static ONNX attention tile plan");
    };
    auto attrs =
        last.attributes.getAs<DictionaryAttr>(onnxAttentionTilePlanAttr);
    if (!attrs || attrs.size() != 4)
      return malformed();
    int64_t tileRows = integer(attrs, "query_rows");
    int64_t deviceCost = integer(attrs, "device_cost");
    int64_t fragmentWeight = integer(attrs, "fragment_weight");
    auto texelFormat = attrs.getAs<StringAttr>("texel_format");
    if (tileRows <= 0 || deviceCost <= 0 || deviceCost > (int64_t{1} << 30) ||
        fragmentWeight < 0 || !texelFormat || texelFormat != "rgba32_float" ||
        last.operation != "MatMul" || last.inputs.size() != 2 ||
        last.inputs[0] < 0 || last.inputs[1] < 0)
      return malformed();

    auto softmaxIndex = previous(last.inputs[0]);
    if (!softmaxIndex)
      return malformed();
    const NodeRecord &softmax = graph.nodes[*softmaxIndex];
    auto output = graph.tensors[last.output].type;
    int64_t rank = output.getRank();
    int64_t axis = integerAttribute(softmax, "axis", -1);
    if (softmax.operation != "Softmax" || softmax.inputs.size() != 1 ||
        (axis != -1 && axis != rank - 1) || rank < 2 || rank > 4 ||
        !denseF32(graph.tensors[last.output]))
      return malformed();
    auto scoresIndex = previous(softmax.inputs[0]);
    if (!scoresIndex)
      return malformed();
    std::optional<unsigned> scaleIndex;
    const NodeRecord &scores = graph.nodes[*scoresIndex];
    if (scores.operation == "Mul" && scores.inputs.size() == 2 &&
        scores.inputs[0] >= 0 && scores.inputs[1] >= 0) {
      bool left = graph.tensors[scores.inputs[0]].type.getNumElements() == 1;
      bool right = graph.tensors[scores.inputs[1]].type.getNumElements() == 1;
      if (left == right ||
          !denseF32(graph.tensors[scores.inputs[left ? 0 : 1]]))
        return malformed();
      scaleIndex = scoresIndex;
      scoresIndex = previous(scores.inputs[left ? 1 : 0]);
      if (!scoresIndex)
        return malformed();
    }
    const NodeRecord &product = graph.nodes[*scoresIndex];
    if (product.operation != "MatMul" || product.inputs.size() != 2 ||
        product.inputs[0] < 0 || product.inputs[1] < 0 ||
        !denseF32(graph.tensors[product.output]))
      return malformed();
    auto scoreType = graph.tensors[product.output].type;
    if (scoreType.getRank() != rank ||
        scoreType.getShape().drop_back() != output.getShape().drop_back() ||
        graph.tensors[softmax.output].type != scoreType ||
        (scaleIndex &&
         graph.tensors[graph.nodes[*scaleIndex].output].type != scoreType))
      return malformed();

    unsigned query = product.inputs[0], key = product.inputs[1],
             value = last.inputs[1];
    auto q = graph.tensors[query].type;
    if (q.getRank() < 2)
      return malformed();
    int64_t rows = output.getDimSize(rank - 2);
    int64_t keys = scoreType.getShape().back();
    int64_t queryDepth = q.getShape().back();
    int64_t valueDepth = output.getShape().back();
    auto leading = output.getShape().drop_back(2);
    int64_t heads = output.getNumElements() / (rows * valueDepth);
    int64_t tileCount = heads * (rows / tileRows);
    if (rows % tileRows || tileCount < 2 || query == key || query == value ||
        key == value ||
        !llvm::isPowerOf2_64(static_cast<uint64_t>(tileCount)) ||
        !attentionOperand(graph.tensors[query], leading, rows, queryDepth) ||
        !attentionOperand(graph.tensors[key], leading, queryDepth, keys) ||
        !attentionOperand(graph.tensors[value], leading, keys, valueDepth))
      return malformed();

    SmallVector<unsigned, 4> chain{*scoresIndex};
    if (scaleIndex)
      chain.push_back(*scaleIndex);
    chain.push_back(*softmaxIndex);
    chain.push_back(lastIndex);
    if (!llvm::is_sorted(chain) || llvm::adjacent_find(chain) != chain.end())
      return malformed();
    plans.push_back({std::move(chain), query, key, value, heads, rows, keys,
                     queryDepth, valueDepth, tileRows, deviceCost,
                     fragmentWeight});
  }
  return plans;
}

GraphRecord buildONNXAttentionTileGraph(const GraphRecord &graph,
                                        const ONNXAttentionTilePlan &plan,
                                        unsigned &scale) {
  GraphRecord tile;
  llvm::DenseMap<unsigned, unsigned> locals;
  auto add = [&](unsigned source, ArrayRef<int64_t> dims) -> unsigned {
    unsigned index = tile.tensors.size();
    TensorRecord tensor = graph.tensors[source];
    if (!dims.empty())
      tensor.type = RankedTensorType::get(dims, tensor.type.getElementType());
    tile.tensors.push_back(std::move(tensor));
    locals[source] = index;
    return index;
  };
  tile.inputs.push_back(add(plan.query, {1, plan.tileRows, plan.queryDepth}));
  tile.inputs.push_back(add(plan.key, {1, plan.queryDepth, plan.keys}));
  tile.inputs.push_back(add(plan.value, {1, plan.keys, plan.valueDepth}));
  scale = std::numeric_limits<unsigned>::max();
  for (unsigned index : plan.chain) {
    NodeRecord node = graph.nodes[index];
    if (node.operation == "Mul")
      for (int64_t input : node.inputs)
        if (!locals.contains(input)) {
          scale = input;
          tile.inputs.push_back(add(scale, {}));
        }
    for (int64_t &input : node.inputs)
      input = locals.lookup(input);
    int64_t width = index == plan.chain.back() ? plan.valueDepth : plan.keys;
    node.output = add(node.output, {1, plan.tileRows, width});
    if (node.operation == "Softmax") {
      Builder builder(tile.tensors[node.output].type.getContext());
      NamedAttrList attrs(node.attributes);
      attrs.set("axis", builder.getIntegerAttr(
                            IntegerType::get(builder.getContext(), 64,
                                             IntegerType::Signed),
                            -1));
      node.attributes = attrs.getDictionary(builder.getContext());
    }
    tile.nodes.push_back(std::move(node));
  }
  tile.outputs.push_back(tile.nodes.back().output);
  return tile;
}

SmallVector<int64_t>
planONNXAttentionScratch(const GraphRecord &graph,
                         MutableArrayRef<ONNXAttentionTilePlan> plans) {
  SmallVector<int64_t> pool;
  for (ONNXAttentionTilePlan &plan : plans) {
    // Loops do not overlap on the in-order Device queue. Their resources can
    // share exact-geometry allocations, but not two operands in one loop.
    llvm::DenseSet<unsigned> used;
    auto allocate = [&](int64_t words) -> unsigned {
      for (auto [index, existing] : llvm::enumerate(pool))
        if (existing == words && used.insert(index).second)
          return index;
      unsigned index = pool.size();
      pool.push_back(words);
      used.insert(index);
      return index;
    };
    unsigned scale;
    GraphRecord tile = buildONNXAttentionTileGraph(graph, plan, scale);
    unsigned scaleIdx = tile.inputs.size() > 3
                            ? tile.inputs.back()
                            : std::numeric_limits<unsigned>::max();
    for (auto [index, tensor] : llvm::enumerate(tile.tensors))
      plan.scratch.push_back(index == scaleIdx
                                 ? scaleIdx
                                 : allocate(tensor.type.getNumElements()));
    const NodeRecord &softmax = tile.nodes[tile.nodes.size() - 2];
    DeviceRowReduction reduction = deviceRowReductionSchedule(tile, softmax);
    if (reduction.chunks) {
      plan.statisticsWords = 2 * plan.tileRows * reduction.chunks;
      plan.statistics = allocate(plan.statisticsWords);
    }
    int64_t words = plan.tileRows * plan.valueDepth;
    plan.carry.push_back(plan.scratch[tile.outputs.front()]);
    for (int64_t count = 1; count < plan.tileCount(); count *= 2) {
      plan.pending.push_back(allocate(words));
      words *= 2;
      if (count * 2 < plan.tileCount())
        plan.carry.push_back(allocate(words));
    }
  }
  return pool;
}
} // namespace vrc
