#include "ONNXHostPlan.h"
#include "TiledAttentionDevice.h"

#include "ONNXHostFusion.h"

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

using namespace mlir;

namespace vrc {
namespace {
unsigned planElementByteSize(Type type) {
  if (type.isInteger(1) || type.isInteger(8))
    return 1;
  if (type.isF16() || type.isBF16())
    return 2;
  if (type.isInteger(32) || type.isF32())
    return 4;
  if (type.isInteger(64))
    return 8;
  return 0;
}
} // namespace

SmallVector<int64_t, 4> tensor4d(RankedTensorType type) {
  SmallVector<int64_t, 4> shape(4, 1);
  ArrayRef<int64_t> source = type.getShape();
  if (source.size() == 1) {
    shape[1] = source[0];
  } else if (source.size() > 4) {
    shape[0] = 1;
    for (int64_t dimension : source.drop_back(3))
      shape[0] *= dimension;
    llvm::copy(source.take_back(3), shape.begin() + 1);
  } else {
    for (auto [index, dimension] : llvm::enumerate(source))
      shape[index] = dimension;
  }
  return shape;
}

SmallVector<int64_t, 4> broadcastTensor4d(RankedTensorType type) {
  SmallVector<int64_t, 4> shape(4, 1);
  ArrayRef<int64_t> source = type.getShape();
  if (source.size() > 4) {
    shape[0] = 1;
    for (int64_t dimension : source.drop_back(3))
      shape[0] *= dimension;
    llvm::copy(source.take_back(3), shape.begin() + 1);
  } else {
    llvm::copy(source, shape.end() - source.size());
  }
  return shape;
}

int64_t integerAttribute(const NodeRecord &node, StringRef name,
                         int64_t fallback) {
  if (!node.attributes)
    return fallback;
  auto value = node.attributes.getAs<IntegerAttr>(name);
  return value ? value.getInt() : fallback;
}

SmallVector<int64_t> integerArrayAttribute(const NodeRecord &node,
                                           StringRef name,
                                           ArrayRef<int64_t> fallback) {
  if (!node.attributes)
    return SmallVector<int64_t>(fallback);
  Attribute attribute = node.attributes.get(name);
  if (auto dense = dyn_cast_or_null<DenseI64ArrayAttr>(attribute))
    return SmallVector<int64_t>(dense.asArrayRef());
  SmallVector<int64_t> result;
  if (auto array = dyn_cast_or_null<ArrayAttr>(attribute))
    for (Attribute value : array)
      result.push_back(cast<IntegerAttr>(value).getInt());
  return result.empty() ? SmallVector<int64_t>(fallback) : result;
}

bool isMetadataOnlyAlias(const NodeRecord &node) {
  return node.operation == "Flatten" || node.operation == "Reshape" ||
         node.operation == "Identity" || node.operation == "Squeeze" ||
         node.operation == "Unsqueeze" || node.operation == "BoundedPrefix";
}

/// Elements of `shape` after (inner) and before (outer) `axis`.
static std::pair<int64_t, int64_t> aroundAxis(ArrayRef<int64_t> shape,
                                              int64_t axis) {
  int64_t outer = 1, inner = 1;
  for (auto [index, extent] : llvm::enumerate(shape)) {
    if (static_cast<int64_t>(index) < axis)
      outer *= extent;
    else if (static_cast<int64_t>(index) > axis)
      inner *= extent;
  }
  return {outer, inner};
}

int64_t dimensionCapacity(const GraphRecord &graph, StringRef symbol) {
  int64_t capacity = 0;
  for (ArrayRef<unsigned> tensors :
       {ArrayRef<unsigned>(graph.inputs), ArrayRef<unsigned>(graph.outputs)})
    for (unsigned index : tensors) {
      const TensorRecord &tensor = graph.tensors[index];
      if (tensor.dynamic && tensor.dynamic->symbol == symbol)
        capacity =
            std::max(capacity, tensor.type.getDimSize(tensor.dynamic->axis));
    }
  return capacity;
}

std::optional<DynamicLayout> dynamicLayout(const GraphRecord &graph,
                                           unsigned tensor) {
  if (!graph.tensors[tensor].dynamic)
    return std::nullopt;
  for (bool changed = true; changed;) {
    changed = false;
    for (const NodeRecord &node : graph.nodes)
      if (node.output == tensor && isMetadataOnlyAlias(node) &&
          !node.inputs.empty() && node.inputs[0] >= 0) {
        tensor = static_cast<unsigned>(node.inputs[0]);
        changed = true;
        break;
      }
  }
  if (const unsigned *input = llvm::find(graph.inputs, tensor);
      input != graph.inputs.end())
    return DynamicLayout{DynamicLayout::Binding, false,
                         static_cast<unsigned>(input - graph.inputs.begin())};
  const TensorRecord &owner = graph.tensors[tensor];
  if (owner.staticResourceId >= 0 || owner.initialValue)
    return DynamicLayout{DynamicLayout::Bound};
  if (const unsigned *output = llvm::find(graph.outputs, tensor);
      output != graph.outputs.end())
    return DynamicLayout{DynamicLayout::Binding, true,
                         static_cast<unsigned>(output - graph.outputs.begin())};
  return DynamicLayout{DynamicLayout::Dense};
}

bool hasDenseDynamicLayout(const GraphRecord &graph, unsigned tensor) {
  const TensorRecord &record = graph.tensors[tensor];
  if (!record.dynamic)
    return true;
  if (dynamicLayout(graph, tensor)->kind == DynamicLayout::Dense)
    return true;
  return aroundAxis(record.type.getShape(), record.dynamic->axis).first == 1;
}

SmallVector<InPlaceConcat> inPlaceConcats(const GraphRecord &graph) {
  SmallVector<InPlaceConcat> pairs;
  for (auto [outputIndex, output] : llvm::enumerate(graph.outputs)) {
    const NodeRecord *node =
        llvm::find_if(graph.nodes, [&, output = output](const NodeRecord &n) {
          return n.output == output;
        });
    if (node == graph.nodes.end() || node->operation != "Concat" ||
        node->inputs.size() != 2 || node->inputs[0] < 0 || node->inputs[1] < 0)
      continue;
    unsigned first = static_cast<unsigned>(node->inputs[0]);
    const unsigned *input = llvm::find(graph.inputs, first);
    if (input == graph.inputs.end())
      continue;
    const TensorRecord &source = graph.tensors[first];
    const TensorRecord &result = graph.tensors[output];
    int64_t rank = result.type.getRank();
    int64_t axis = integerAttribute(*node, "axis", 0);
    if (axis < 0)
      axis += rank;
    if (!source.dynamic || !result.dynamic || source.dynamic->axis != axis ||
        result.dynamic->axis != axis ||
        source.dynamic->symbol != result.dynamic->symbol ||
        source.type.getElementType() != result.type.getElementType() ||
        source.type.getRank() != rank)
      continue;
    bool sameOtherExtents = true;
    for (int64_t other = 0; other < rank; ++other)
      sameOtherExtents &= other == axis || source.type.getDimSize(other) ==
                                               result.type.getDimSize(other);
    int64_t row = 1;
    for (int64_t inner = axis + 1; inner < rank; ++inner)
      row *= result.type.getDimSize(inner);
    if (!sameOtherExtents || row % 4 != 0)
      continue;
    pairs.push_back({static_cast<unsigned>(input - graph.inputs.begin()),
                     static_cast<unsigned>(outputIndex), axis,
                     static_cast<unsigned>(node - graph.nodes.begin())});
  }
  return pairs;
}

unsigned dimensionIndex(const GraphRecord &graph, StringRef symbol) {
  for (auto [index, dimension] : llvm::enumerate(graph.dimensionBounds))
    if (dimension.first == symbol)
      return index;
  llvm_unreachable("unknown bounded dimension");
}

static bool runsSynthesizedWhenDynamic(const NodeRecord &node);

/// Whether a MatMul with tensors of a bounded dimension runs on the arena
/// SGEMM with run-time m, n and k: the batch axes are static, an operand
/// whose dynamic axis is its inner (column) axis is dense, and the result,
/// which the kernel writes dense, is dense.
static bool supportsDynamicMatMul(const GraphRecord &graph,
                                  const NodeRecord &node) {
  if (!deviceMatMulShape(graph, node))
    return false;
  for (int64_t tensor :
       {node.inputs[0], node.inputs[1], static_cast<int64_t>(node.output)}) {
    const TensorRecord &record = graph.tensors[tensor];
    if (!record.dynamic)
      continue;
    int64_t rank = record.type.getRank();
    if (record.dynamic->axis < rank - 2)
      return false;
    bool inner = record.dynamic->axis == rank - 1;
    if ((inner || tensor == node.output) &&
        !hasDenseDynamicLayout(graph, static_cast<unsigned>(tensor)))
      return false;
  }
  return true;
}

std::optional<std::string> unsupportedDynamicExtent(const GraphRecord &graph,
                                                    const NodeRecord &node) {
  const TensorRecord &output = graph.tensors[node.output];
  const TensorRecord *dynamic = output.dynamic ? &output : nullptr;
  for (int64_t input : node.inputs)
    if (input >= 0 && !dynamic && graph.tensors[input].dynamic)
      dynamic = &graph.tensors[input];
  if (!dynamic)
    return std::nullopt;
  auto diagnostic = [&](const TensorRecord &tensor) {
    return ("ONNX operator " + node.operation +
            " does not support a dynamic extent on axis " +
            Twine(tensor.dynamic->axis) + " (dimension " +
            tensor.dynamic->symbol + ")")
        .str();
  };
  // A view keeps the run-time layout when the dynamic extent stays the same
  // and keeps the elements on either side of it: it then reads the same
  // words at every extent. A bounded prefix is the leading block of its
  // constant at the bound.
  if (node.operation == "MatMul" && supportsDynamicMatMul(graph, node))
    return std::nullopt;
  // A node a synthesized kernel evaluates indexes at the largest extents
  // and reads the run-time extents where they matter: the guard of the
  // result, the split of a Concat on the axis, the loop of a reduction. A
  // Slice must step 1 along the dynamic axis and an Expand must not
  // broadcast to it.
  if (runsSynthesizedWhenDynamic(node) && deviceFusionKind(graph, node)) {
    const TensorRecord &input = graph.tensors[node.inputs[0]];
    if (node.operation == "Slice" && input.dynamic) {
      std::optional<DeviceSliceShape> slice =
          deviceSliceShape(graph, node, DeviceKernelLimits::Synthesized);
      if (!slice || slice->steps[input.dynamic->axis] != 1)
        return diagnostic(input);
    }
    if (node.operation == "Expand" && output.dynamic &&
        (!input.dynamic ||
         input.dynamic->axis + output.type.getRank() - input.type.getRank() !=
             output.dynamic->axis))
      return diagnostic(output);
    return std::nullopt;
  }
  // The per-element library kernels take their element count and packed
  // shapes at run time; they address their operands dense.
  if ((isDeviceCastI64F32Node(graph, node) || isDeviceEqualNode(graph, node) ||
       isDeviceWhereNode(graph, node)) &&
      hasDenseDynamicLayout(graph, node.output) &&
      llvm::all_of(node.inputs, [&](int64_t input) {
        return input >= 0 &&
               hasDenseDynamicLayout(graph, static_cast<unsigned>(input));
      }))
    return std::nullopt;
  if (isMetadataOnlyAlias(node) && !node.inputs.empty() &&
      node.inputs[0] >= 0) {
    const TensorRecord &input = graph.tensors[node.inputs[0]];
    if (node.operation == "BoundedPrefix")
      return input.dynamic || !output.dynamic
                 ? std::optional(diagnostic(*dynamic))
                 : std::nullopt;
    if (input.dynamic && output.dynamic &&
        input.dynamic->symbol == output.dynamic->symbol &&
        input.dynamic->offset == output.dynamic->offset &&
        aroundAxis(input.type.getShape(), input.dynamic->axis) ==
            aroundAxis(output.type.getShape(), output.dynamic->axis))
      return std::nullopt;
  }
  return diagnostic(*dynamic);
}

bool isDeviceAlias(const GraphRecord &graph, const NodeRecord &node) {
  if (!isMetadataOnlyAlias(node) || node.inputs.empty() || node.inputs[0] < 0)
    return false;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  return input.type.getElementType() == output.type.getElementType() &&
         input.type.getNumElements() == output.type.getNumElements();
}

constexpr int64_t q4SurfaceWords = UDONCL_Q4_SURFACE_WORDS;
constexpr int64_t q4SurfaceBytes = q4SurfaceWords * 4;
constexpr int64_t rmsScratchBytes = 16384 * 4;

std::optional<float> scalarF32(const TensorRecord &tensor) {
  if (!tensor.initialValue || !tensor.type.getElementType().isF32() ||
      tensor.type.getNumElements() != 1)
    return std::nullopt;
  auto values = tensor.initialValue.getValues<APFloat>();
  APFloat value = *values.begin();
  return value.convertToFloat();
}

std::optional<SmallVector<int64_t>>
staticI64Values(const TensorRecord &tensor) {
  if (!tensor.initialValue || !tensor.type.getElementType().isInteger(64))
    return std::nullopt;
  SmallVector<int64_t> result;
  result.reserve(tensor.type.getNumElements());
  for (APInt value : tensor.initialValue.getValues<APInt>())
    result.push_back(value.getSExtValue());
  return result;
}

namespace {
/// Elements a kernel of `limits` reads or writes per operand when its library
/// kernel holds `library`.
int64_t elementLimit(DeviceKernelLimits limits, int64_t library) {
  return limits == DeviceKernelLimits::Library ? library
                                               : deviceSynthesizedSurfaceWords;
}
} // namespace

std::optional<DeviceSliceShape> deviceSliceShape(const GraphRecord &graph,
                                                 const NodeRecord &node,
                                                 DeviceKernelLimits limits) {
  if (node.operation != "Slice" || node.provider != "udononnxSlice" ||
      node.inputs.size() < 3 || node.inputs[0] < 0 || node.inputs[1] < 0 ||
      node.inputs[2] < 0)
    return std::nullopt;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t rank = input.type.getRank();
  if (!input.type.getElementType().isF32() ||
      !output.type.getElementType().isF32() || rank < 1 || rank > 5 ||
      output.type.getRank() != rank || input.type.getNumElements() < 1 ||
      input.type.getNumElements() > elementLimit(limits, 16384) ||
      output.type.getNumElements() < 1 ||
      output.type.getNumElements() > elementLimit(limits, 16384))
    return std::nullopt;
  auto starts = staticI64Values(graph.tensors[node.inputs[1]]);
  auto ends = staticI64Values(graph.tensors[node.inputs[2]]);
  if (!starts || !ends || starts->size() != ends->size() || starts->empty() ||
      starts->size() > static_cast<size_t>(rank))
    return std::nullopt;
  SmallVector<int64_t> axes;
  if (node.inputs.size() >= 4 && node.inputs[3] >= 0) {
    auto values = staticI64Values(graph.tensors[node.inputs[3]]);
    if (!values || values->size() != starts->size())
      return std::nullopt;
    axes = std::move(*values);
  } else {
    for (int64_t axis = 0; axis < static_cast<int64_t>(starts->size()); ++axis)
      axes.push_back(axis);
  }
  SmallVector<int64_t> specifiedSteps(starts->size(), 1);
  if (node.inputs.size() >= 5 && node.inputs[4] >= 0) {
    auto values = staticI64Values(graph.tensors[node.inputs[4]]);
    if (!values || values->size() != starts->size())
      return std::nullopt;
    specifiedSteps = std::move(*values);
  }
  DeviceSliceShape result{SmallVector<int64_t>(rank, 0),
                          SmallVector<int64_t>(rank, 1)};
  SmallVector<bool> sliced(rank, false);
  for (auto [startValue, endValue, axisValue, stepValue] :
       llvm::zip_equal(*starts, *ends, axes, specifiedSteps)) {
    int64_t axis = axisValue < 0 ? axisValue + rank : axisValue;
    if (axis < 0 || axis >= rank || sliced[axis] || !stepValue)
      return std::nullopt;
    sliced[axis] = true;
    int64_t extent = input.type.getDimSize(axis);
    int64_t start = startValue;
    int64_t end = endValue;
    int64_t expected;
    if (stepValue > 0) {
      start = start < 0 ? (start < -extent ? 0 : start + extent)
                        : std::min(start, extent);
      end =
          end < 0 ? (end < -extent ? 0 : end + extent) : std::min(end, extent);
      expected = end > start ? (end - start + stepValue - 1) / stepValue : 0;
    } else {
      int64_t magnitude = -stepValue;
      start = start < 0 ? (start < -extent ? -1 : start + extent)
                        : std::min(start, extent - 1);
      if (end == std::numeric_limits<int64_t>::min())
        end = -1;
      else
        end = end < 0 ? (end < -extent ? -1 : end + extent)
                      : std::min(end, extent - 1);
      expected = start > end ? (start - end + magnitude - 1) / magnitude : 0;
    }
    if (expected != output.type.getDimSize(axis) || start < 0 ||
        start > 65535 || stepValue < 1 || stepValue > 65535)
      return std::nullopt;
    result.starts[axis] = start;
    result.steps[axis] = stepValue;
  }
  for (int64_t axis = 0; axis < rank; ++axis)
    if ((!sliced[axis] &&
         input.type.getDimSize(axis) != output.type.getDimSize(axis)) ||
        input.type.getDimSize(axis) < 1 ||
        input.type.getDimSize(axis) > 65535 ||
        output.type.getDimSize(axis) < 1 ||
        output.type.getDimSize(axis) > 65535)
      return std::nullopt;
  return result;
}

bool isDeviceExpandNode(const GraphRecord &graph, const NodeRecord &node,
                        DeviceKernelLimits limits) {
  if (node.operation != "Expand" || node.provider != "udononnxExpand" ||
      node.inputs.empty() || node.inputs[0] < 0)
    return false;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t inputRank = input.type.getRank();
  int64_t outputRank = output.type.getRank();
  if (!input.type.getElementType().isF32() ||
      !output.type.getElementType().isF32() || inputRank < 0 || inputRank > 5 ||
      outputRank < std::max<int64_t>(inputRank, 1) || outputRank > 5 ||
      input.type.getNumElements() < 1 ||
      input.type.getNumElements() > elementLimit(limits, 16384) ||
      output.type.getNumElements() < 1 ||
      output.type.getNumElements() > elementLimit(limits, 131072))
    return false;
  int64_t rankOffset = outputRank - inputRank;
  for (int64_t outputAxis = 0; outputAxis < outputRank; ++outputAxis) {
    int64_t outputExtent = output.type.getDimSize(outputAxis);
    if (outputExtent < 1 || outputExtent > 65535)
      return false;
    int64_t inputAxis = outputAxis - rankOffset;
    if (inputAxis < 0)
      continue;
    int64_t inputExtent = input.type.getDimSize(inputAxis);
    if (inputExtent < 1 || inputExtent > 65535 ||
        (inputExtent != 1 && inputExtent != outputExtent))
      return false;
  }
  return true;
}

namespace {
/// The two-input Concat contract with the element limit of the kernel that
/// runs it: the 16384 words udononnx_concat2_f32 addresses, or the surface of
/// a synthesized gather kernel.
std::optional<DeviceConcatShape> concatShapeWithin(const GraphRecord &graph,
                                                   const NodeRecord &node,
                                                   int64_t maximumElements) {
  if (node.operation != "Concat" || node.provider != "udononnxConcat" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return std::nullopt;
  const TensorRecord &left = graph.tensors[node.inputs[0]];
  const TensorRecord &right = graph.tensors[node.inputs[1]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t rank = output.type.getRank();
  int64_t axis = integerAttribute(node, "axis", 0);
  if (axis < 0)
    axis += rank;
  if (!left.type.getElementType().isF32() ||
      !right.type.getElementType().isF32() ||
      !output.type.getElementType().isF32() || rank < 1 || rank > 5 ||
      left.type.getRank() != rank || right.type.getRank() != rank || axis < 0 ||
      axis >= rank || left.type.getNumElements() < 1 ||
      left.type.getNumElements() > maximumElements ||
      right.type.getNumElements() < 1 ||
      right.type.getNumElements() > maximumElements ||
      output.type.getNumElements() < 1 ||
      output.type.getNumElements() > maximumElements)
    return std::nullopt;
  int64_t innerWords = 1;
  for (int64_t dimension = 0; dimension < rank; ++dimension) {
    int64_t leftExtent = left.type.getDimSize(dimension);
    int64_t rightExtent = right.type.getDimSize(dimension);
    int64_t outputExtent = output.type.getDimSize(dimension);
    if (leftExtent < 1 || leftExtent > 65535 || rightExtent < 1 ||
        rightExtent > 65535 || outputExtent < 1 || outputExtent > 65535 ||
        (dimension == axis
             ? outputExtent != leftExtent + rightExtent
             : leftExtent != outputExtent || rightExtent != outputExtent))
      return std::nullopt;
    if (dimension > axis)
      innerWords *= outputExtent;
  }
  return DeviceConcatShape{innerWords, left.type.getDimSize(axis),
                           right.type.getDimSize(axis)};
}
} // namespace

std::optional<DeviceConcatShape> deviceConcatShape(const GraphRecord &graph,
                                                   const NodeRecord &node,
                                                   DeviceKernelLimits limits) {
  return concatShapeWithin(graph, node, elementLimit(limits, 16384));
}

std::optional<DeviceGatherShape> deviceGatherShape(const GraphRecord &graph,
                                                   const NodeRecord &node) {
  if (node.operation != "Gather" || node.provider != "udononnxGather" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return std::nullopt;
  const TensorRecord &data = graph.tensors[node.inputs[0]];
  const TensorRecord &indices = graph.tensors[node.inputs[1]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t axis = integerAttribute(node, "axis", 0);
  if (axis < 0)
    axis += data.type.getRank();
  if (!data.type.getElementType().isF32() ||
      !output.type.getElementType().isF32() || data.staticResourceId < 0 ||
      axis != 0 || data.type.getRank() < 1 || data.type.getRank() > 5 ||
      (!indices.type.getElementType().isInteger(32) &&
       !indices.type.getElementType().isInteger(64)) ||
      output.type.getNumElements() < 1 ||
      output.type.getNumElements() > 16384 || data.type.getDimSize(0) < 1 ||
      data.type.getDimSize(0) > std::numeric_limits<int32_t>::max())
    return std::nullopt;
  int64_t innerWords = 1;
  for (int64_t extent : data.type.getShape().drop_front()) {
    if (extent < 1 || innerWords > 16384 / extent)
      return std::nullopt;
    innerWords *= extent;
  }
  if (indices.type.getNumElements() < 1 ||
      indices.type.getNumElements() > 16384 / innerWords ||
      output.type.getNumElements() !=
          indices.type.getNumElements() * innerWords)
    return std::nullopt;
  SmallVector<int64_t> expectedShape(indices.type.getShape());
  llvm::append_range(expectedShape, data.type.getShape().drop_front());
  if (output.type.getShape() != ArrayRef<int64_t>(expectedShape))
    return std::nullopt;
  return DeviceGatherShape{innerWords, data.type.getDimSize(0),
                           indices.type.getElementType().isInteger(64) ? 2 : 1};
}

bool isDeviceCastI64F32Node(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "Cast" || node.provider != "udononnxCast" ||
      node.inputs.size() != 1 || node.inputs[0] < 0)
    return false;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  return input.type.getElementType().isInteger(64) &&
         output.type.getElementType().isF32() &&
         input.type.getShape() == output.type.getShape() &&
         output.type.getNumElements() >= 1 &&
         output.type.getNumElements() <= 16384;
}

bool isDeviceBroadcast(ArrayRef<const TensorRecord *> inputs,
                       const TensorRecord &output) {
  int64_t outputRank = output.type.getRank();
  if (outputRank < 0 || outputRank > 4 || output.type.getNumElements() < 1 ||
      output.type.getNumElements() > 16384)
    return false;
  for (int64_t extent : output.type.getShape())
    if (extent < 1 || extent > 65535)
      return false;
  for (const TensorRecord *input : inputs) {
    int64_t inputRank = input->type.getRank();
    if (inputRank < 0 || inputRank > outputRank ||
        input->type.getNumElements() < 1 ||
        input->type.getNumElements() > 16384)
      return false;
    int64_t offset = outputRank - inputRank;
    for (int64_t axis = 0; axis < inputRank; ++axis) {
      int64_t inputExtent = input->type.getDimSize(axis);
      int64_t outputExtent = output.type.getDimSize(axis + offset);
      if (inputExtent < 1 || inputExtent > 65535 ||
          (inputExtent != 1 && inputExtent != outputExtent))
        return false;
    }
  }
  return true;
}

bool isDeviceEqualNode(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "Equal" || node.provider != "udononnxEqual" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return false;
  const TensorRecord &left = graph.tensors[node.inputs[0]];
  const TensorRecord &right = graph.tensors[node.inputs[1]];
  const TensorRecord &output = graph.tensors[node.output];
  return left.type.getElementType().isF32() &&
         right.type.getElementType().isF32() &&
         output.type.getElementType().isInteger(1) &&
         isDeviceBroadcast({&left, &right}, output);
}

bool isDeviceWhereNode(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "Where" || node.provider != "udononnxWhere" ||
      node.inputs.size() != 3 || node.inputs[0] < 0 || node.inputs[1] < 0 ||
      node.inputs[2] < 0)
    return false;
  const TensorRecord &condition = graph.tensors[node.inputs[0]];
  const TensorRecord &whenTrue = graph.tensors[node.inputs[1]];
  const TensorRecord &whenFalse = graph.tensors[node.inputs[2]];
  const TensorRecord &output = graph.tensors[node.output];
  return condition.type.getElementType().isInteger(1) &&
         whenTrue.type.getElementType().isF32() &&
         whenFalse.type.getElementType().isF32() &&
         output.type.getElementType().isF32() &&
         isDeviceBroadcast({&condition, &whenTrue, &whenFalse}, output);
}

std::optional<DeviceScatterNDShape>
deviceScatterNDShape(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "ScatterND" || node.provider != "udononnxScatterND" ||
      node.inputs.size() != 3 || node.inputs[0] < 0 || node.inputs[1] < 0 ||
      node.inputs[2] < 0)
    return std::nullopt;
  const TensorRecord &data = graph.tensors[node.inputs[0]];
  const TensorRecord &indices = graph.tensors[node.inputs[1]];
  const TensorRecord &updates = graph.tensors[node.inputs[2]];
  const TensorRecord &output = graph.tensors[node.output];
  auto reduction = node.attributes
                       ? node.attributes.getAs<StringAttr>("reduction")
                       : StringAttr();
  int64_t rank = data.type.getRank();
  int64_t indicesRank = indices.type.getRank();
  int64_t tupleRank = indicesRank ? indices.type.getShape().back() : 0;
  if (!data.type.getElementType().isF32() || data.type != output.type ||
      !updates.type.getElementType().isF32() || rank < 1 || rank > 4 ||
      indicesRank < 1 || tupleRank < 1 || tupleRank > rank ||
      (!indices.type.getElementType().isInteger(32) &&
       !indices.type.getElementType().isInteger(64)) ||
      data.type.getNumElements() < 1 || data.type.getNumElements() > 16384 ||
      (reduction && reduction.getValue() != "none"))
    return std::nullopt;
  int64_t updateCount = indices.type.getNumElements() / tupleRank;
  int64_t sliceWords = 1;
  for (int64_t extent : data.type.getShape().drop_front(tupleRank))
    sliceWords *= extent;
  if (updateCount < 1 || updateCount > 256 || sliceWords < 1 ||
      updateCount > 16384 / sliceWords ||
      updates.type.getNumElements() != updateCount * sliceWords)
    return std::nullopt;
  SmallVector<int64_t> expectedUpdates(indices.type.getShape().drop_back());
  llvm::append_range(expectedUpdates,
                     data.type.getShape().drop_front(tupleRank));
  if (updates.type.getShape() != ArrayRef<int64_t>(expectedUpdates))
    return std::nullopt;
  for (int64_t extent : data.type.getShape())
    if (extent < 1 || extent > 65535)
      return std::nullopt;
  return DeviceScatterNDShape{tupleRank, updateCount, sliceWords,
                              indices.type.getElementType().isInteger(64) ? 2
                                                                          : 1};
}

std::optional<DeviceConvolutionGeometry>
deviceConvolutionGeometry(const GraphRecord &graph, const NodeRecord &node) {
  if (node.provider != "udondnnConvolutionForward" || node.inputs.size() < 2 ||
      node.inputs[0] < 0 || node.inputs[1] < 0)
    return std::nullopt;
  // Neither kernel adds a bias or splits the channels into groups.
  if ((node.inputs.size() > 2 && node.inputs[2] >= 0) ||
      integerAttribute(node, "group", 1) != 1)
    return std::nullopt;
  if (node.attributes)
    if (auto autoPad = node.attributes.getAs<StringAttr>("auto_pad"))
      if (autoPad.getValue() != "NOTSET" && autoPad.getValue() != "VALID")
        return std::nullopt;
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType filter = graph.tensors[node.inputs[1]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  if (!input.getElementType().isF32() || !filter.getElementType().isF32() ||
      !output.getElementType().isF32() || input.getRank() != 4 ||
      filter.getRank() != 4 || output.getRank() != 4 ||
      !input.hasStaticShape() || !filter.hasStaticShape() ||
      !output.hasStaticShape() || input.getDimSize(0) != output.getDimSize(0) ||
      filter.getDimSize(1) != input.getDimSize(1) ||
      filter.getDimSize(0) != output.getDimSize(1))
    return std::nullopt;
  DeviceConvolutionGeometry geometry{
      integerArrayAttribute(node, "pads", {0, 0, 0, 0}),
      integerArrayAttribute(node, "strides", {1, 1}),
      integerArrayAttribute(node, "dilations", {1, 1})};
  if (geometry.pads.size() != 4 || geometry.strides.size() != 2 ||
      geometry.dilations.size() != 2 ||
      llvm::any_of(geometry.pads, [](int64_t pad) { return pad < 0; }) ||
      llvm::any_of(geometry.strides, [](int64_t step) { return step < 1; }) ||
      llvm::any_of(geometry.dilations, [](int64_t step) { return step < 1; }))
    return std::nullopt;
  // The output extents are those ONNX defines for the explicit padding.
  for (int64_t axis = 0; axis < 2; ++axis) {
    int64_t padded = input.getDimSize(axis + 2) + geometry.pads[axis] +
                     geometry.pads[axis + 2];
    int64_t window =
        geometry.dilations[axis] * (filter.getDimSize(axis + 2) - 1) + 1;
    if (padded < window || output.getDimSize(axis + 2) !=
                               (padded - window) / geometry.strides[axis] + 1)
      return std::nullopt;
  }
  return geometry;
}

bool isDeviceConvolutionNode(const GraphRecord &graph, const NodeRecord &node) {
  std::optional<DeviceConvolutionGeometry> geometry =
      deviceConvolutionGeometry(graph, node);
  if (!geometry)
    return false;
  const SmallVector<int64_t> &pads = geometry->pads;
  if (pads[0] != pads[2] || pads[1] != pads[3])
    return false;
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType filter = graph.tensors[node.inputs[1]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  // udondnn_large_convolution_forward packs every extent and attribute into
  // 16 bits, addresses at most deviceConvolutionOperandWords of its input
  // and filter, sums at most deviceConvolutionMaxReduction products per
  // output and launches deviceConvolutionOutputWords fragments.
  auto packs = [](int64_t value) { return value <= 65535; };
  if (!llvm::all_of(input.getShape().drop_front(), packs) ||
      !llvm::all_of(output.getShape().drop_front(), packs) ||
      !packs(filter.getDimSize(2)) || !packs(filter.getDimSize(3)) ||
      !packs(pads[0]) || !packs(pads[1]) ||
      !llvm::all_of(geometry->strides, packs) ||
      !llvm::all_of(geometry->dilations, packs))
    return false;
  return input.getNumElements() <= deviceConvolutionOperandWords &&
         filter.getNumElements() <= deviceConvolutionOperandWords &&
         output.getNumElements() <= deviceConvolutionOutputWords &&
         input.getDimSize(1) * filter.getDimSize(2) * filter.getDimSize(3) <=
             deviceConvolutionMaxReduction;
}

bool isSynthesizedConvolutionNode(const GraphRecord &graph,
                                  const NodeRecord &node) {
  if (!deviceConvolutionGeometry(graph, node))
    return false;
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType filter = graph.tensors[node.inputs[1]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  return input.getNumElements() <= deviceSynthesizedSurfaceWords &&
         filter.getNumElements() <= deviceSynthesizedSurfaceWords &&
         output.getNumElements() <= deviceSynthesizedSurfaceWords &&
         filter.getDimSize(1) * filter.getDimSize(2) * filter.getDimSize(3) <=
             deviceSynthesizedMaxReduction;
}

bool isDeviceRmsNormNode(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "RmsNorm" || node.provider != "udonatenRmsNorm" ||
      node.inputs.size() != 3 || node.inputs[0] < 0 || node.inputs[1] < 0 ||
      node.inputs[2] < 0)
    return false;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &weight = graph.tensors[node.inputs[1]];
  const TensorRecord &epsilon = graph.tensors[node.inputs[2]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t words = input.type.getNumElements();
  int64_t normalizedWords = weight.type.getNumElements();
  std::optional<float> epsilonValue = scalarF32(epsilon);
  if (!input.type.getElementType().isF32() ||
      !weight.type.getElementType().isF32() || input.type != output.type ||
      weight.type.getRank() != 1 || weight.staticResourceId < 0 ||
      !epsilonValue || *epsilonValue < 0.0f || words < 1 || words > 16384 ||
      normalizedWords < 1 || normalizedWords > 4096 ||
      words % normalizedWords != 0 ||
      input.type.getShape().back() != normalizedWords)
    return false;
  int64_t rows = words / normalizedWords;
  int64_t partialsPerRow = (normalizedWords + 63) / 64;
  return rows * partialsPerRow <= 16384;
}

static bool hasDeviceRmsNorm(const GraphRecord &graph) {
  return llvm::any_of(graph.nodes, [&](const NodeRecord &node) {
    return isDeviceRmsNormNode(graph, node);
  });
}

bool isDeviceSoftmaxNode(const GraphRecord &graph, const NodeRecord &node,
                         DeviceKernelLimits limits) {
  if (node.operation != "Softmax" || node.provider != "udondnnSoftmaxForward" ||
      node.inputs.size() != 1 || node.inputs[0] < 0)
    return false;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t rank = input.type.getRank();
  int64_t axis = integerAttribute(node, "axis", -1);
  if (axis < 0)
    axis += rank;
  return input.type.getElementType().isF32() && input.type == output.type &&
         axis >= 0 && axis < rank && input.type.getNumElements() >= 1 &&
         input.type.getNumElements() <= elementLimit(limits, 16384) &&
         input.type.getDimSize(axis) >= 1 &&
         input.type.getDimSize(axis) <= (limits == DeviceKernelLimits::Library
                                             ? 512
                                             : deviceSynthesizedMaxReduction);
}

std::optional<SmallVector<int64_t>>
deviceTransposePermutation(const GraphRecord &graph, const NodeRecord &node,
                           DeviceKernelLimits limits) {
  if (node.operation != "Transpose" || node.provider != "udononnxTranspose" ||
      node.inputs.size() != 1 || node.inputs[0] < 0)
    return std::nullopt;
  const TensorRecord &input = graph.tensors[node.inputs[0]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t rank = input.type.getRank();
  if (!input.type.getElementType().isF32() || rank < 1 || rank > 5 ||
      output.type.getRank() != rank || input.type.getNumElements() < 1 ||
      input.type.getNumElements() > elementLimit(limits, 131072) ||
      input.type.getNumElements() != output.type.getNumElements())
    return std::nullopt;
  SmallVector<int64_t> permutation = integerArrayAttribute(node, "perm", {});
  if (permutation.empty())
    for (int64_t axis = rank; axis-- > 0;)
      permutation.push_back(axis);
  if (permutation.size() != static_cast<size_t>(rank))
    return std::nullopt;
  SmallVector<bool> seen(rank, false);
  for (auto [outputAxis, inputAxis] : llvm::enumerate(permutation)) {
    if (inputAxis < 0 || inputAxis >= rank || seen[inputAxis] ||
        input.type.getDimSize(inputAxis) < 1 ||
        input.type.getDimSize(inputAxis) > 65535 ||
        output.type.getDimSize(outputAxis) != input.type.getDimSize(inputAxis))
      return std::nullopt;
    seen[inputAxis] = true;
  }
  return permutation;
}

std::optional<DeviceMatMulShape> deviceMatMulShape(const GraphRecord &graph,
                                                   const NodeRecord &node) {
  if (node.operation != "MatMul" || node.provider != "udonblasSgemm" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return std::nullopt;
  const TensorRecord &leftTensor = graph.tensors[node.inputs[0]];
  const TensorRecord &rightTensor = graph.tensors[node.inputs[1]];
  const TensorRecord &outputTensor = graph.tensors[node.output];
  ArrayRef<int64_t> left = leftTensor.type.getShape();
  ArrayRef<int64_t> right = rightTensor.type.getShape();
  ArrayRef<int64_t> output = outputTensor.type.getShape();
  if (!leftTensor.type.getElementType().isF32() ||
      !rightTensor.type.getElementType().isF32() ||
      !outputTensor.type.getElementType().isF32() || left.size() < 2 ||
      right.size() < 2 || output.size() < 2 ||
      left.back() != right[right.size() - 2])
    return std::nullopt;
  int64_t m = left[left.size() - 2];
  int64_t k = left.back();
  int64_t n = right.back();
  // A product with K beyond 8192 runs the deep kernel, whose surface is the
  // large one's; one with more outputs runs the wide kernel, whose K is.
  if (m < 1 || n < 1 || k < 1 || k > deviceDeepSgemmMaxK ||
      output[output.size() - 2] != m || output.back() != n ||
      leftTensor.type.getNumElements() > deviceLargeSgemmOperandWords ||
      rightTensor.type.getNumElements() > deviceLargeSgemmOperandWords ||
      outputTensor.type.getNumElements() > deviceWideSgemmOutputWords ||
      (k > deviceSgemmMaxK &&
       outputTensor.type.getNumElements() > deviceLargeSgemmOutputWords))
    return std::nullopt;
  int64_t leftBatches = leftTensor.type.getNumElements() / (m * k);
  int64_t rightBatches = rightTensor.type.getNumElements() / (k * n);
  int64_t outputBatches = outputTensor.type.getNumElements() / (m * n);
  if (outputBatches < 1 || (leftBatches != 1 && leftBatches != outputBatches) ||
      (rightBatches != 1 && rightBatches != outputBatches))
    return std::nullopt;
  return DeviceMatMulShape{m, n, k, leftBatches, rightBatches, outputBatches};
}

bool isSynthesizedMatMulNode(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "MatMul" || node.provider != "udonblasSgemm" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return false;
  RankedTensorType left = graph.tensors[node.inputs[0]].type;
  RankedTensorType right = graph.tensors[node.inputs[1]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  if (!left.getElementType().isF32() || !right.getElementType().isF32() ||
      !output.getElementType().isF32() || !left.hasStaticShape() ||
      !right.hasStaticShape() || !output.hasStaticShape() ||
      left.getRank() < 2 || right.getRank() < 2 ||
      output.getRank() != std::max(left.getRank(), right.getRank()))
    return false;
  int64_t rank = output.getRank();
  int64_t k = left.getShape().back();
  if (k < 1 || k > deviceSynthesizedMaxReduction ||
      right.getDimSize(right.getRank() - 2) != k ||
      output.getDimSize(rank - 2) != left.getDimSize(left.getRank() - 2) ||
      output.getDimSize(rank - 1) != right.getShape().back() ||
      left.getNumElements() > deviceSynthesizedSurfaceWords ||
      right.getNumElements() > deviceSynthesizedSurfaceWords ||
      output.getNumElements() < 1 ||
      output.getNumElements() > deviceSynthesizedSurfaceWords)
    return false;
  // NumPy broadcasting of the batch axes of each operand to the output's.
  for (RankedTensorType operand : {left, right}) {
    int64_t offset = rank - operand.getRank();
    for (int64_t axis = 0; axis + 2 < operand.getRank(); ++axis) {
      int64_t extent = operand.getDimSize(axis);
      if (extent != 1 && extent != output.getDimSize(axis + offset))
        return false;
    }
  }
  return true;
}

BatchedSgemmKernel batchedSgemmKernel(const DeviceMatMulShape &shape) {
  if (shape.k > deviceSgemmMaxK)
    return BatchedSgemmKernel::Deep;
  if (shape.outputBatches * shape.m * shape.n > deviceLargeSgemmOutputWords)
    return BatchedSgemmKernel::Wide;
  return needsLargeBatchedSgemm(shape) ? BatchedSgemmKernel::Large
                                       : BatchedSgemmKernel::Small;
}

bool needsLargeBatchedSgemm(const DeviceMatMulShape &shape) {
  // The words each operand spans over all batches; a broadcast operand
  // (one batch) spans one matrix.
  int64_t left = shape.leftBatches * shape.m * shape.k;
  int64_t right = shape.rightBatches * shape.k * shape.n;
  return left > deviceBatchedSgemmOperandWords ||
         right > deviceBatchedSgemmOperandWords ||
         shape.outputBatches * shape.m * shape.n >
             deviceBatchedSgemmOutputWords;
}

bool hasDeviceQ4ZeroPoints(const NodeRecord &node) {
  return node.inputs.size() > 3 && node.inputs[3] >= 0;
}

bool isDeviceQ4Node(const GraphRecord &graph, const NodeRecord &node) {
  // Optional packed uint8 zero points (input 3); no g_idx or bias.
  if (node.operation != "MatMulNBits" ||
      node.provider != "udononnxMatMulNBits" || node.inputs.size() < 3 ||
      node.inputs[0] < 0 || node.inputs[1] < 0 || node.inputs[2] < 0 ||
      llvm::any_of(
          ArrayRef<int64_t>(node.inputs)
              .drop_front(std::min<size_t>(4, node.inputs.size())),
          [](int64_t input) { return input >= 0; }))
    return false;
  const TensorRecord &activation = graph.tensors[node.inputs[0]];
  const TensorRecord &packed = graph.tensors[node.inputs[1]];
  const TensorRecord &scales = graph.tensors[node.inputs[2]];
  const TensorRecord &output = graph.tensors[node.output];
  int64_t k = integerAttribute(node, "K", 0);
  int64_t n = integerAttribute(node, "N", 0);
  int64_t blockSize = integerAttribute(node, "block_size", 0);
  int64_t bits = integerAttribute(node, "bits", 0);
  if (!activation.type.getElementType().isF32() ||
      !packed.type.getElementType().isInteger(8) ||
      !scales.type.getElementType().isF32() ||
      !output.type.getElementType().isF32() || packed.staticResourceId < 0 ||
      scales.staticResourceId < 0 || k < 1 || k > UDONCL_Q4_MAX_DEPTH ||
      n < 1 || n > UDONCL_Q4_MAX_COLUMNS ||
      blockSize != UDONCL_Q4_BLOCK_ELEMENTS || bits != 4 ||
      activation.type.getNumElements() % k)
    return false;
  int64_t m = activation.type.getNumElements() / k;
  int64_t blocks = (k + 31) / 32;
  if (hasDeviceQ4ZeroPoints(node)) {
    // ONNX Runtime packs two 4-bit zero points per byte: [N, ceil(blocks/2)].
    const TensorRecord &zeroPoints = graph.tensors[node.inputs[3]];
    if (!zeroPoints.type.getElementType().isInteger(8) ||
        zeroPoints.staticResourceId < 0 ||
        zeroPoints.type.getNumElements() != n * ((blocks + 1) / 2))
      return false;
  }
  return m >= 1 && m <= UDONCL_Q4_MAX_ROWS && m * n <= q4SurfaceWords &&
         output.type.getNumElements() == m * n &&
         packed.type.getNumElements() == n * blocks * 16 &&
         scales.type.getNumElements() == n * blocks;
}

bool isDeviceGatherBlockQuantizedNode(const GraphRecord &graph,
                                      const NodeRecord &node) {
  if (node.operation != "GatherBlockQuantized" ||
      node.provider != "udononnxGatherBlockQuantized" ||
      node.inputs.size() != 4 ||
      llvm::any_of(node.inputs, [](int64_t input) { return input < 0; }))
    return false;
  const TensorRecord &data = graph.tensors[node.inputs[0]];
  const TensorRecord &indices = graph.tensors[node.inputs[1]];
  const TensorRecord &scales = graph.tensors[node.inputs[2]];
  const TensorRecord &zeroPoints = graph.tensors[node.inputs[3]];
  const TensorRecord &output = graph.tensors[node.output];
  if (!data.type.getElementType().isInteger(8) || data.type.getRank() != 2 ||
      data.staticResourceId < 0 || scales.staticResourceId < 0 ||
      zeroPoints.staticResourceId < 0 ||
      !scales.type.getElementType().isF32() ||
      !zeroPoints.type.getElementType().isInteger(8) ||
      !indices.type.getElementType().isInteger(64) ||
      !output.type.getElementType().isF32() ||
      integerAttribute(node, "bits", 4) != 4 ||
      integerAttribute(node, "block_size", 128) != UDONCL_GBQ_BLOCK_ELEMENTS ||
      integerAttribute(node, "gather_axis", 0) != 0 ||
      integerAttribute(node, "quantize_axis", 1) != 1)
    return false;
  int64_t rows = data.type.getDimSize(0);
  int64_t columns = 2 * data.type.getDimSize(1);
  int64_t blocks = columns / UDONCL_GBQ_BLOCK_ELEMENTS;
  int64_t positions = indices.type.getNumElements();
  return rows >= 1 && rows <= UDONCL_GBQ_MAX_ROWS && columns >= 1 &&
         columns <= UDONCL_GBQ_MAX_COLUMNS &&
         columns % UDONCL_GBQ_BLOCK_ELEMENTS == 0 && positions >= 1 &&
         positions * columns <= UDONCL_GBQ_MAX_WORDS &&
         scales.type.getNumElements() == rows * blocks &&
         zeroPoints.type.getNumElements() == rows * ((blocks + 1) / 2) &&
         output.type.getNumElements() == positions * columns;
}

// Split-K cost model. A Blit of a GEMV-shaped kernel is latency-bound when it
// launches few fragments: each fragment's reduction is one dependent chain
// that the GPU cannot hide behind other fragments. The model estimates one
// dispatch, in GPU cycles, as
//   dispatch overhead + max(throughput, chain * waves)
// where throughput is the dispatch's total statements and Loads over the
// GPU's ALU lanes and texture units, chain the statement and Load latency of
// the longest fragment, and waves the number of times the launched fragments
// fill the GPU. It is the latency/throughput model of
// docs/investigations/2026-11-21-tinyllama-decode-gpu-bound.md (a current
// desktop GPU: 60 SMs, 240 texture units, latencies calibrated to the gate13
// Unity trace). The dispatch overhead is the cost of one more Blit: about
// 10 us of GPU and about 24 us of Host issue (the Udon emulator counts about
// 150 more Udon instructions per added sum dispatch, at the gate13 Host rate
// of about 160 ns per instruction), so a split must pay for its sum dispatch.
// The inputs are only the output count, the reduction length and the
// kernel's per-unit statements and Loads; nothing depends on a model.
namespace {
/// Fragments the GPU keeps in flight.
constexpr int64_t splitKResidentFragments = 65536;
/// Statements and texel Loads the GPU issues per cycle (60 SMs x 128 lanes
/// at two cycles per statement, and 240 texture units).
constexpr int64_t splitKStatementLanes = 3840;
constexpr int64_t splitKTextureUnits = 240;
/// Dependent latency of one statement and one texel Load, in cycles.
constexpr int64_t splitKStatementCycles = 24;
constexpr int64_t splitKLoadCycles = 120;
/// Cycles one more dispatch costs (GPU Blit and Host issue, about 34 us).
constexpr int64_t splitKDispatchCycles = 90000;
/// Statements of a fragment besides its reduction (indexing and the output
/// write), and statements per partial the ordered sum adds.
constexpr int64_t splitKFragmentStatements = 20;
constexpr int64_t splitKSumStatements = 6;

int64_t ceilDivide(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

/// One dispatch of `fragments` fragments whose longest one executes
/// `chainStatements` statements and `chainLoads` Loads.
int64_t splitKPassCycles(int64_t fragments, int64_t statements, int64_t loads,
                         int64_t chainStatements, int64_t chainLoads) {
  int64_t waves = ceilDivide(fragments, splitKResidentFragments);
  int64_t throughput = ceilDivide(statements, splitKStatementLanes) +
                       ceilDivide(loads, splitKTextureUnits);
  int64_t chain =
      chainStatements * splitKStatementCycles + chainLoads * splitKLoadCycles;
  return splitKDispatchCycles + std::max(throughput, chain * waves);
}
} // namespace

std::optional<DeviceSplitK>
chooseDeviceSplitK(const DeviceSplitKProblem &problem) {
  if (problem.outputs < 1 || problem.units < 1 || problem.loadsPerUnit < 0 ||
      problem.statementsPerUnit < 0 || problem.maxUnitsPerSplit < 1 ||
      problem.maxSplits < 1)
    return std::nullopt;
  int64_t outputs = problem.outputs;
  int64_t statements = outputs * (problem.units * problem.statementsPerUnit +
                                  splitKFragmentStatements);
  int64_t loads = outputs * problem.units * problem.loadsPerUnit;
  std::optional<DeviceSplitK> best;
  int64_t bestCycles = 0;
  for (int64_t candidate = 1;
       candidate <= std::min(problem.maxSplits, problem.units); ++candidate) {
    // Only the smallest split count for each slice length: every split is
    // non-empty and the last one is the shortest.
    int64_t unitsPerSplit = ceilDivide(problem.units, candidate);
    int64_t splits = ceilDivide(problem.units, unitsPerSplit);
    if (splits != candidate || unitsPerSplit > problem.maxUnitsPerSplit ||
        (splits > 1 && splits * outputs > problem.partialWords))
      continue;
    int64_t cycles;
    if (splits == 1) {
      cycles = splitKPassCycles(outputs, statements, loads,
                                problem.units * problem.statementsPerUnit +
                                    splitKFragmentStatements,
                                problem.units * problem.loadsPerUnit);
    } else {
      // The partial pass writes every partial once; the sum pass loads them
      // in ascending split order.
      int64_t partials = splits * outputs;
      cycles = splitKPassCycles(partials,
                                statements + (partials - outputs) *
                                                 splitKFragmentStatements,
                                loads,
                                unitsPerSplit * problem.statementsPerUnit +
                                    splitKFragmentStatements,
                                unitsPerSplit * problem.loadsPerUnit) +
               splitKPassCycles(outputs,
                                partials * splitKSumStatements +
                                    outputs * splitKFragmentStatements,
                                partials,
                                splits * splitKSumStatements +
                                    splitKFragmentStatements,
                                splits);
    }
    // Strictly faster only: a tie keeps fewer splits.
    if (!best || cycles < bestCycles) {
      best = DeviceSplitK{splits, unitsPerSplit};
      bestCycles = cycles;
    }
  }
  return best;
}

std::optional<DeviceSplitK> deviceQ4SplitK(const GraphRecord &graph,
                                           const NodeRecord &node) {
  if (!isDeviceQ4Node(graph, node))
    return std::nullopt;
  int64_t k = integerAttribute(node, "K", 0);
  int64_t n = integerAttribute(node, "N", 0);
  int64_t m = graph.tensors[node.inputs[0]].type.getNumElements() / k;
  // One 32-element block of udononnx_matmul_nbits_q4 executes 37 Loads (1
  // scale, 4 packed words, 32 activations) and about 583 HLSL statements
  // (counted on the generated kernel).
  return chooseDeviceSplitK(
      DeviceSplitKProblem{m * n, (k + 31) / 32, 37, 583, deviceQ4DispatchBlocks,
                          deviceQ4MaxSplits, q4SurfaceWords});
}

// The row-reduction schedule uses the split-K model above. Each row element
// is one evaluation of the row operand; the one-pass kernel evaluates the
// whole row twice in every fragment (maximum, then the sum of exponentials)
// and its own element once. The two-pass schedule runs
//  1. a statistics pass of 2 x rows x chunks fragments: the first plane holds
//     the maximum of each chunk, the second the sum of exp(sample - chunk
//     maximum), which re-derives the chunk maximum first, and
//  2. the elementwise pass, whose fragments combine the chunk partials of
//     their row (three Loads per chunk) and evaluate their own element.
namespace {
/// Statements of a row element besides its operand: the compare and select
/// of the maximum, and the subtraction, exponential and addition of the sum.
constexpr int64_t rowMaximumStatements = 2;
constexpr int64_t rowSumStatements = 4;
/// Statements and Loads with which the elementwise pass combines one chunk.
constexpr int64_t rowCombineStatements = 44;
constexpr int64_t rowCombineLoads = 3;
} // namespace

DeviceRowReduction
chooseDeviceRowReduction(const DeviceRowReductionProblem &problem) {
  DeviceRowReduction onePass{0, problem.extent};
  if (problem.rows < 1 || problem.extent < 2 || problem.loadsPerElement < 0 ||
      problem.statementsPerElement < 0)
    return onePass;
  int64_t rows = problem.rows, extent = problem.extent;
  int64_t loads = problem.loadsPerElement;
  int64_t maximum = problem.statementsPerElement + rowMaximumStatements;
  int64_t sum = problem.statementsPerElement + rowSumStatements;
  int64_t outputs = rows * extent;
  int64_t onePassChain = extent * (maximum + sum) +
                         problem.statementsPerElement +
                         splitKFragmentStatements;
  int64_t bestCycles = splitKPassCycles(outputs, outputs * onePassChain,
                                        outputs * (2 * extent + 1) * loads,
                                        onePassChain, (2 * extent + 1) * loads);
  DeviceRowReduction best = onePass;
  for (int64_t candidate = 2;
       candidate <= std::min(extent, deviceRowReductionMaxChunks);
       ++candidate) {
    int64_t chunkLength = ceilDivide(extent, candidate);
    int64_t chunks = ceilDivide(extent, chunkLength);
    if (chunks != candidate || 2 * rows * chunks > problem.statisticsWords)
      continue;
    int64_t partials = rows * chunks;
    int64_t sumChain = chunkLength * (maximum + sum) + splitKFragmentStatements;
    int64_t statistics = splitKPassCycles(
        2 * partials,
        outputs * (2 * maximum + sum) + 2 * partials * splitKFragmentStatements,
        3 * outputs * loads, sumChain, 2 * chunkLength * loads);
    int64_t combineChain = chunks * rowCombineStatements +
                           problem.statementsPerElement + rowSumStatements +
                           splitKFragmentStatements;
    int64_t combineLoads = chunks * rowCombineLoads + loads;
    int64_t elementwise =
        splitKPassCycles(outputs, outputs * combineChain,
                         outputs * combineLoads, combineChain, combineLoads);
    // The second pass must save more than a tenth of the one-pass time, about
    // the resolution of the model; among two-pass schedules a tie keeps fewer
    // chunks.
    int64_t cycles = statistics + elementwise;
    if (best.chunks ? cycles < bestCycles : cycles * 10 < bestCycles * 9) {
      best = DeviceRowReduction{chunks, chunkLength};
      bestCycles = statistics + elementwise;
    }
  }
  return best;
}

std::optional<DeviceSoftmaxRows> deviceSoftmaxRows(const GraphRecord &graph,
                                                   const NodeRecord &node) {
  if (!isDeviceSoftmaxNode(graph, node, DeviceKernelLimits::Synthesized))
    return std::nullopt;
  RankedTensorType type = graph.tensors[node.inputs[0]].type;
  int64_t axis = integerAttribute(node, "axis", -1);
  if (axis < 0)
    axis += type.getRank();
  DeviceSoftmaxRows rows{1, type.getDimSize(axis), 1};
  for (int64_t extent : type.getShape().take_front(axis))
    rows.outer *= extent;
  for (int64_t extent : type.getShape().drop_front(axis + 1))
    rows.inner *= extent;
  return rows;
}

DeviceRowReduction deviceSoftmaxSchedule(const GraphRecord &graph,
                                         const NodeRecord &node) {
  std::optional<DeviceSoftmaxRows> rows = deviceSoftmaxRows(graph, node);
  if (!rows)
    return DeviceRowReduction{0, 0};
  // A fused Softmax evaluates an operand of at most
  // deviceFusionMaxReductionOperandLoads Loads per element; one Load
  // decodes a texel in about 12 statements, and indexing adds about 3.
  int64_t loads = deviceFusionMaxReductionOperandLoads;
  return chooseDeviceRowReduction(
      DeviceRowReductionProblem{rows->rows(), rows->extent, loads,
                                12 * loads + 3, deviceRowStatisticsWords});
}

/// The rows of a LayerNormalization: the leading axes before `axis` index
/// the rows, the trailing axes from it are one contiguous row. Nothing for
/// a node outside the contract the Device implements (see the graph
/// validation): f32, static shapes, a result of the input's type, and a
/// scale and bias that broadcast to the input.
static std::optional<DeviceSoftmaxRows>
layerNormRowShape(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation != "LayerNormalization" ||
      node.provider != "udonatenLayerNorm" || node.inputs.size() != 3 ||
      llvm::any_of(node.inputs, [](int64_t input) { return input < 0; }) ||
      integerAttribute(node, "stash_type", 1) != 1)
    return std::nullopt;
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  if (!input.getElementType().isF32() || !input.hasStaticShape() ||
      input != output || input.getRank() < 1 || input.getNumElements() < 1 ||
      input.getNumElements() > deviceSynthesizedSurfaceWords)
    return std::nullopt;
  for (unsigned operand : {1u, 2u}) {
    RankedTensorType type = graph.tensors[node.inputs[operand]].type;
    int64_t offset = input.getRank() - type.getRank();
    if (!type.getElementType().isF32() || !type.hasStaticShape() || offset < 0)
      return std::nullopt;
    for (int64_t index = 0; index < type.getRank(); ++index)
      if (type.getDimSize(index) != 1 &&
          type.getDimSize(index) != input.getDimSize(index + offset))
        return std::nullopt;
  }
  int64_t axis = integerAttribute(node, "axis", -1);
  if (axis < 0)
    axis += input.getRank();
  if (axis < 0 || axis >= input.getRank())
    return std::nullopt;
  DeviceSoftmaxRows rows{1, 1, 1};
  for (int64_t extent : input.getShape().take_front(axis))
    rows.outer *= extent;
  for (int64_t extent : input.getShape().drop_front(axis))
    rows.extent *= extent;
  return rows;
}

/// The schedule of a LayerNormalization of `rows`: the cost model of the
/// Softmax rows (a row is folded twice, for the mean and for the squared
/// deviations), but a row longer than one counted loop may fold always runs
/// in two passes, with the fewest chunks of at most that length.
static DeviceRowReduction layerNormSchedule(const DeviceSoftmaxRows &rows) {
  int64_t loads = deviceFusionMaxReductionOperandLoads;
  if (rows.extent <= deviceSynthesizedMaxReduction)
    return chooseDeviceRowReduction(
        DeviceRowReductionProblem{rows.rows(), rows.extent, loads,
                                  12 * loads + 3, deviceRowStatisticsWords});
  int64_t chunks = ceilDivide(rows.extent, deviceSynthesizedMaxReduction);
  int64_t chunkLength = ceilDivide(rows.extent, chunks);
  chunks = ceilDivide(rows.extent, chunkLength);
  if (chunks > deviceRowReductionMaxChunks ||
      2 * rows.rows() * chunks > deviceRowStatisticsWords)
    return DeviceRowReduction{0, 0};
  return DeviceRowReduction{chunks, chunkLength};
}

bool isDeviceLayerNormNode(const GraphRecord &graph, const NodeRecord &node) {
  std::optional<DeviceSoftmaxRows> rows = layerNormRowShape(graph, node);
  return rows && (rows->extent <= deviceSynthesizedMaxReduction ||
                  layerNormSchedule(*rows).chunks > 0);
}

std::optional<DeviceSoftmaxRows>
deviceRowReductionRows(const GraphRecord &graph, const NodeRecord &node) {
  if (node.operation == "LayerNormalization")
    return isDeviceLayerNormNode(graph, node) ? layerNormRowShape(graph, node)
                                              : std::nullopt;
  return deviceSoftmaxRows(graph, node);
}

DeviceRowReduction deviceRowReductionSchedule(const GraphRecord &graph,
                                              const NodeRecord &node) {
  if (node.operation == "LayerNormalization") {
    std::optional<DeviceSoftmaxRows> rows = deviceRowReductionRows(graph, node);
    return rows ? layerNormSchedule(*rows) : DeviceRowReduction{0, 0};
  }
  return deviceSoftmaxSchedule(graph, node);
}

namespace {
std::string stringAttribute(const NodeRecord &node, StringRef name,
                            StringRef fallback) {
  if (node.attributes)
    if (auto value = node.attributes.getAs<StringAttr>(name))
      return value.str();
  return fallback.str();
}

/// The input coordinate ONNX Resize (opset 19, mode nearest) reads for
/// output coordinate `x` of an axis, before clamping.
std::optional<int64_t> nearestSource(StringRef transform, StringRef rounding,
                                     int64_t x, int64_t in, int64_t out,
                                     double scale) {
  double original;
  if (transform == "half_pixel")
    original = (x + 0.5) / scale - 0.5;
  else if (transform == "half_pixel_symmetric") {
    double adjustment = out / (scale * in);
    double center = in / 2.0;
    double offset = center * (1 - adjustment);
    original = offset + (x + 0.5) / scale - 0.5;
  } else if (transform == "pytorch_half_pixel")
    original = out > 1 ? (x + 0.5) / scale - 0.5 : 0.0;
  else if (transform == "align_corners")
    original = out == 1 ? 0.0 : x * (in - 1) / static_cast<double>(out - 1);
  else if (transform == "asymmetric")
    original = x / scale;
  else
    return std::nullopt;
  double whole = std::floor(original);
  double fraction = original - whole;
  if (rounding == "floor")
    return static_cast<int64_t>(whole);
  if (rounding == "ceil")
    return static_cast<int64_t>(std::ceil(original));
  if (rounding == "round_prefer_floor")
    return static_cast<int64_t>(fraction <= 0.5 ? whole : whole + 1);
  if (rounding == "round_prefer_ceil")
    return static_cast<int64_t>(fraction < 0.5 ? whole : whole + 1);
  return std::nullopt;
}
} // namespace

FailureOr<SmallVector<DeviceResizeAxis>>
deviceResizeAxes(const GraphRecord &graph, const NodeRecord &node,
                 std::string *reason) {
  auto reject =
      [&](const Twine &why) -> FailureOr<SmallVector<DeviceResizeAxis>> {
    if (reason)
      *reason = ("ONNX Resize " + why).str();
    return failure();
  };
  if (node.operation != "Resize" || node.inputs.size() != 4 ||
      node.inputs[0] < 0)
    return reject("needs its input");
  std::string mode = stringAttribute(node, "mode", "nearest");
  if (mode != "nearest")
    return reject("with mode " + mode + " is not supported");
  if (integerAttribute(node, "antialias", 0) != 0)
    return reject("with antialias is not supported");
  if (node.attributes && node.attributes.get("axes"))
    return reject("with axes is not supported");
  std::string transform =
      stringAttribute(node, "coordinate_transformation_mode", "half_pixel");
  if (transform == "tf_crop_and_resize")
    return reject("with tf_crop_and_resize is not supported");
  std::string rounding =
      stringAttribute(node, "nearest_mode", "round_prefer_floor");
  if (stringAttribute(node, "keep_aspect_ratio_policy", "stretch") != "stretch")
    return reject("with a keep_aspect_ratio_policy other than stretch is not "
                  "supported");
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  if (!input.hasStaticShape() || !output.hasStaticShape() ||
      input.getRank() != output.getRank() || input.getNumElements() < 1)
    return reject("needs static shapes");
  int64_t rank = input.getRank();
  SmallVector<double> scales;
  if (node.inputs[2] >= 0) {
    const TensorRecord &tensor = graph.tensors[node.inputs[2]];
    if (!tensor.initialValue || !tensor.type.getElementType().isF32() ||
        tensor.type.getNumElements() != rank)
      return reject("needs constant scales or sizes");
    for (APFloat value : tensor.initialValue.getValues<APFloat>())
      scales.push_back(value.convertToFloat());
  } else if (node.inputs[3] >= 0) {
    std::optional<SmallVector<int64_t>> sizes =
        staticI64Values(graph.tensors[node.inputs[3]]);
    if (!sizes || static_cast<int64_t>(sizes->size()) != rank)
      return reject("needs constant scales or sizes");
    for (int64_t axis = 0; axis < rank; ++axis)
      scales.push_back(static_cast<double>((*sizes)[axis]) /
                       input.getDimSize(axis));
  } else {
    return reject("needs constant scales or sizes");
  }
  SmallVector<DeviceResizeAxis> axes;
  for (int64_t axis = 0; axis < rank; ++axis) {
    int64_t in = input.getDimSize(axis), out = output.getDimSize(axis);
    if (out < 1 || scales[axis] <= 0)
      return reject("needs a positive scale and output extent");
    SmallVector<int64_t> sources;
    for (int64_t x = 0; x < out; ++x) {
      std::optional<int64_t> source =
          nearestSource(transform, rounding, x, in, out, scales[axis]);
      if (!source)
        return reject("with coordinate_transformation_mode " + transform +
                      " or nearest_mode " + rounding + " is not supported");
      sources.push_back(std::clamp<int64_t>(*source, 0, in - 1));
    }
    auto matches = [&](DeviceResizeAxis map) {
      for (int64_t x = 0; x < out; ++x) {
        int64_t expected = map.kind == DeviceResizeAxis::Identity ? x
                           : map.kind == DeviceResizeAxis::Upsample
                               ? x / map.factor
                               : x * map.factor + map.offset;
        if (sources[x] != expected)
          return false;
      }
      return true;
    };
    DeviceResizeAxis identity{DeviceResizeAxis::Identity};
    DeviceResizeAxis upsample{DeviceResizeAxis::Upsample,
                              in > 0 ? out / in : 1};
    DeviceResizeAxis downsample{DeviceResizeAxis::Downsample,
                                out > 0 ? in / out : 1, sources[0]};
    if (in == out && matches(identity))
      axes.push_back(identity);
    else if (out % in == 0 && matches(upsample))
      axes.push_back(upsample);
    else if (in % out == 0 && downsample.factor > 0 && matches(downsample))
      axes.push_back(downsample);
    else
      return reject("whose nearest mapping is not an integer up- or "
                    "downsampling is not supported");
  }
  return axes;
}

static bool hasTwoPassRowReduction(const GraphRecord &graph) {
  return llvm::any_of(graph.nodes, [&](const NodeRecord &node) {
    return deviceRowReductionSchedule(graph, node).chunks > 0;
  });
}

static bool hasDeviceQ4(const GraphRecord &graph) {
  return llvm::any_of(graph.nodes, [&](const NodeRecord &node) {
    return isDeviceQ4Node(graph, node);
  });
}

int64_t operatorScratchBytes(const GraphRecord &graph) {
  int64_t bytes = hasDeviceQ4(graph) ? q4SurfaceBytes : 0;
  if (hasDeviceRmsNorm(graph))
    bytes = std::max(bytes, rmsScratchBytes);
  if (hasTwoPassRowReduction(graph))
    bytes = std::max(bytes, deviceRowStatisticsWords * 4);
  for (const NodeRecord &node : graph.nodes)
    if (node.operation == "Gemm" && node.inputs.size() >= 3 &&
        node.inputs[2] >= 0)
      bytes = std::max(bytes, deviceAllocationBytes(graph, node.output));
  return bytes;
}

namespace {
/// The ONNX name of an element type: int8, uint8, int32, ...
std::string onnxElementName(Type type) {
  if (type.isUnsignedInteger())
    return ("uint" + Twine(type.getIntOrFloatBitWidth())).str();
  if (type.isInteger())
    return ("int" + Twine(type.getIntOrFloatBitWidth())).str();
  if (type.isF16())
    return "float16";
  if (type.isBF16())
    return "bfloat16";
  if (type.isF32())
    return "float32";
  std::string name;
  llvm::raw_string_ostream os(name);
  os << type;
  return name;
}
} // namespace

FailureOr<DeviceDequantize> deviceDequantize(const GraphRecord &graph,
                                             const NodeRecord &node,
                                             std::string *reason) {
  auto reject = [&](const Twine &why) -> FailureOr<DeviceDequantize> {
    if (reason)
      *reason = ("ONNX DequantizeLinear " + why).str();
    return failure();
  };
  if (node.operation != "DequantizeLinear" || node.inputs.size() < 2 ||
      node.inputs[0] < 0 || node.inputs[1] < 0)
    return reject("needs its values and scale");
  const TensorRecord &values = graph.tensors[node.inputs[0]];
  const TensorRecord &scale = graph.tensors[node.inputs[1]];
  const TensorRecord &output = graph.tensors[node.output];
  DeviceDequantize result;
  // The frontend writes an int4 or blocked DequantizeLinear (which
  // ONNX-MLIR cannot import) as com.lemolatoon.udoncl DequantizeLinear of
  // the values' bytes, with their ONNX type and shape as attributes.
  bool packed = node.attributes && node.attributes.get("element_type");
  Type element = values.type.getElementType();
  if (packed) {
    int64_t type = integerAttribute(node, "element_type", 0);
    // ONNX data types: UINT8 2, INT8 3, UINT4 21, INT4 22.
    if (type != 2 && type != 3 && type != 21 && type != 22)
      return reject("of ONNX data type " + Twine(type) +
                    " values is not supported");
    result.bits = type == 21 || type == 22 ? 4 : 8;
    result.isUnsigned = type == 2 || type == 21;
    result.shape = integerArrayAttribute(node, "shape", {});
    if (!element.isInteger(8))
      return reject("needs its values as bytes");
  } else {
    if (!element.isInteger(8))
      return reject("of " + onnxElementName(element) +
                    " values is not supported");
    result.shape.assign(values.type.getShape().begin(),
                        values.type.getShape().end());
    // udoncl-materialize-onnx-constants makes unsigned constants signless
    // and marks the DequantizeLinear that reads them.
    result.isUnsigned =
        element.isUnsignedInteger() ||
        (node.attributes && node.attributes.get("udoncl.unsigned_values"));
  }
  if (!scale.type.getElementType().isF32())
    return reject("with a " + onnxElementName(scale.type.getElementType()) +
                  " scale is not supported");
  if (!output.type.getElementType().isF32() ||
      output.type.getShape() != ArrayRef<int64_t>(result.shape))
    return reject("must produce float32 values of its input's shape");
  int64_t count = 1;
  for (int64_t extent : result.shape)
    count *= extent;
  if (packed && values.type.getNumElements() !=
                    (result.bits == 4 ? (count + 1) / 2 : count))
    return reject("bytes do not hold its values");
  // The values are read as the packed bytes of their static tensor.
  if (values.staticResourceId < 0)
    return reject("of values that are not a constant is not supported");
  int64_t rank = result.shape.size();
  int64_t block = integerAttribute(node, "block_size", 0);
  if (block < 0)
    return reject("block_size " + Twine(block) + " is negative");
  if (block > 0 || scale.type.getNumElements() != 1) {
    int64_t axis = integerAttribute(node, "axis", 1);
    if (axis < -rank || axis >= rank)
      return reject("axis " + Twine(axis) + " is outside its input");
    if (axis < 0)
      axis += rank;
    result.axis = axis;
    result.channels = result.shape[axis];
    for (int64_t index = axis + 1; index < rank; ++index)
      result.inner *= result.shape[index];
    if (block > 0) {
      // One scale per block of `block` elements along the axis: the scale
      // has the values' shape with ceil(extent / block) along the axis.
      SmallVector<int64_t> expected(result.shape);
      expected[axis] = (expected[axis] + block - 1) / block;
      if (scale.type.getShape() != ArrayRef<int64_t>(expected))
        return reject("scale must have one element per block along its axis");
      result.block = block;
    } else if (scale.type.getRank() != 1 ||
               scale.type.getDimSize(0) != result.shape[axis]) {
      return reject("scale must have one element or one per index of its "
                    "axis");
    }
  } else if (scale.type.getRank() > 1) {
    return reject("scale must be a scalar or a 1-D tensor");
  }
  if (node.inputs.size() > 2 && node.inputs[2] >= 0) {
    const TensorRecord &zeroPoint = graph.tensors[node.inputs[2]];
    if (zeroPoint.staticResourceId < 0)
      return reject("with a zero point that is not a constant is not "
                    "supported");
    if (packed) {
      int64_t scales = scale.type.getNumElements();
      if (!zeroPoint.type.getElementType().isInteger(8) ||
          zeroPoint.type.getNumElements() !=
              (result.bits == 4 ? (scales + 1) / 2 : scales))
        return reject("zero point must have the type and shape of its scale");
    } else {
      if (zeroPoint.type.getElementType() != element)
        return reject("zero point must have the type of its values");
      if (zeroPoint.type.getShape() != scale.type.getShape())
        return reject("zero point must have the shape of its scale");
    }
    result.hasZeroPoint = true;
  }
  return result;
}

FailureOr<DeviceReduceMean> deviceReduceMean(const GraphRecord &graph,
                                             const NodeRecord &node,
                                             std::string *reason) {
  auto reject = [&](const Twine &why) -> FailureOr<DeviceReduceMean> {
    if (reason)
      *reason = ("ONNX ReduceMean " + why).str();
    return failure();
  };
  // An opset 18 ReduceMean left by udoncl-fold-onnx-reduce-mean-axes has
  // axes computed at run time.
  if (node.operation == "ReduceMean")
    return reject("needs constant axes");
  if (node.operation != "ReduceMeanV13" || node.inputs.empty() ||
      node.inputs[0] < 0)
    return reject("needs its input");
  RankedTensorType input = graph.tensors[node.inputs[0]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  if (!input.getElementType().isF32() || !output.getElementType().isF32() ||
      !input.hasStaticShape() || !output.hasStaticShape() ||
      input.getNumElements() < 1)
    return reject("needs static f32 shapes");
  int64_t rank = input.getRank();
  DeviceReduceMean result;
  result.reduced.assign(rank, false);
  ArrayAttr axes =
      node.attributes ? node.attributes.getAs<ArrayAttr>("axes") : ArrayAttr();
  if (!axes || axes.empty()) {
    result.reduced.assign(rank, true);
  } else {
    for (Attribute attribute : axes) {
      auto integer = dyn_cast<IntegerAttr>(attribute);
      int64_t axis = integer ? integer.getInt() : rank;
      if (axis < -rank || axis >= rank)
        return reject("axis " + Twine(axis) + " is outside its input");
      if (axis < 0)
        axis += rank;
      if (result.reduced[axis])
        return reject("repeats axis " + Twine(axis));
      result.reduced[axis] = true;
    }
  }
  bool keep = integerAttribute(node, "keepdims", 1) != 0;
  SmallVector<int64_t> shape;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (result.reduced[axis])
      result.count *= input.getDimSize(axis);
    if (!result.reduced[axis])
      shape.push_back(input.getDimSize(axis));
    else if (keep)
      shape.push_back(1);
  }
  if (output.getShape() != ArrayRef<int64_t>(shape))
    return reject("result shape does not match its axes and keepdims");
  if (result.count > deviceSynthesizedMaxReduction)
    return reject("of " + Twine(result.count) +
                  " elements per output is beyond the Device reduction loop");
  if (input.getNumElements() > deviceSynthesizedSurfaceWords)
    return reject("input is beyond the Device surface");
  return result;
}

std::optional<int64_t> synthesizedGatherAxis(const GraphRecord &graph,
                                             const NodeRecord &node) {
  if (node.operation != "Gather" || node.provider != "udononnxGather" ||
      node.inputs.size() != 2 || node.inputs[0] < 0 || node.inputs[1] < 0)
    return std::nullopt;
  RankedTensorType data = graph.tensors[node.inputs[0]].type;
  RankedTensorType indices = graph.tensors[node.inputs[1]].type;
  RankedTensorType output = graph.tensors[node.output].type;
  int64_t rank = data.getRank();
  int64_t axis = integerAttribute(node, "axis", 0);
  if (axis < 0)
    axis += rank;
  if (!data.getElementType().isF32() || !output.getElementType().isF32() ||
      !data.hasStaticShape() || !indices.hasStaticShape() ||
      !output.hasStaticShape() || axis < 0 || axis >= rank ||
      (!indices.getElementType().isInteger(32) &&
       !indices.getElementType().isInteger(64)) ||
      data.getNumElements() < 1 ||
      data.getNumElements() > deviceSynthesizedSurfaceWords ||
      output.getNumElements() < 1 ||
      output.getNumElements() > deviceSynthesizedSurfaceWords ||
      deviceTensorWords(graph, node.inputs[1]) > deviceSynthesizedSurfaceWords)
    return std::nullopt;
  SmallVector<int64_t> shape(data.getShape().take_front(axis));
  llvm::append_range(shape, indices.getShape());
  llvm::append_range(shape, data.getShape().drop_front(axis + 1));
  if (output.getShape() != ArrayRef<int64_t>(shape))
    return std::nullopt;
  return axis;
}

int64_t deviceTensorWords(const GraphRecord &graph, unsigned tensorIndex) {
  RankedTensorType type = graph.tensors[tensorIndex].type;
  if (type.getElementType().isInteger(8))
    return (type.getNumElements() + 3) / 4;
  if (type.getElementType().isInteger(64))
    return 2 * type.getNumElements();
  return type.getNumElements();
}

bool needsQ4Surface(const GraphRecord &graph, unsigned tensorIndex) {
  return llvm::any_of(graph.nodes, [&](const NodeRecord &node) {
    return isDeviceQ4Node(graph, node) && node.output == tensorIndex;
  });
}

int64_t deviceAllocationBytes(const GraphRecord &graph, unsigned tensorIndex) {
  const TensorRecord &tensor = graph.tensors[tensorIndex];
  int64_t elementBytes =
      tensor.type.getElementType().isInteger(1)
          ? 4
          : planElementByteSize(tensor.type.getElementType());
  int64_t bytes = tensor.type.getNumElements() * elementBytes;
  return needsQ4Surface(graph, tensorIndex) ? std::max(bytes, q4SurfaceBytes)
                                            : bytes;
}

namespace {
/// NumPy broadcasting of `input` to `output` on the real shapes, as a
/// synthesized kernel evaluates it.
bool broadcastsTo(RankedTensorType input, RankedTensorType output) {
  int64_t offset = output.getRank() - input.getRank();
  if (offset < 0)
    return false;
  for (int64_t axis = 0; axis < input.getRank(); ++axis) {
    int64_t extent = input.getDimSize(axis);
    if (extent != 1 && extent != output.getDimSize(axis + offset))
      return false;
  }
  return true;
}

/// supportsDeviceNode within the element limits of `limits`. Only the
/// per-element, re-indexing and Softmax nodes a synthesized kernel can
/// evaluate have synthesized limits; every other node needs its library
/// kernel.
bool supportsDeviceNodeWithin(const GraphRecord &graph, const NodeRecord &node,
                              DeviceKernelLimits limits) {
  bool synthesized = limits == DeviceKernelLimits::Synthesized;
  auto isF32 = [&](int64_t index) {
    return index >= 0 && static_cast<size_t>(index) < graph.tensors.size() &&
           graph.tensors[static_cast<unsigned>(index)]
               .type.getElementType()
               .isF32();
  };
  auto hasF32InputsAndOutput = [&](unsigned inputCount) {
    return node.inputs.size() >= inputCount &&
           llvm::all_of(ArrayRef<int64_t>(node.inputs).take_front(inputCount),
                        isF32) &&
           isF32(node.output);
  };
  auto supportsLargePointwise = [&]() {
    if (!hasF32InputsAndOutput(2))
      return false;
    if (synthesized) {
      RankedTensorType output = graph.tensors[node.output].type;
      return output.getNumElements() >= 1 &&
             output.getNumElements() <= deviceSynthesizedSurfaceWords &&
             llvm::all_of(ArrayRef<int64_t>(node.inputs).take_front(2),
                          [&](int64_t input) {
                            RankedTensorType type = graph.tensors[input].type;
                            return type.hasStaticShape() &&
                                   type.getNumElements() >= 1 &&
                                   broadcastsTo(type, output);
                          });
    }
    SmallVector<int64_t, 4> output =
        broadcastTensor4d(graph.tensors[node.output].type);
    if (graph.tensors[node.output].type.getNumElements() > 131072)
      return false;
    for (int64_t inputIndex : ArrayRef<int64_t>(node.inputs).take_front(2)) {
      const TensorRecord &input = graph.tensors[inputIndex];
      if (input.type.getNumElements() > 131072)
        return false;
      SmallVector<int64_t, 4> inputShape = broadcastTensor4d(input.type);
      for (auto [inputDimension, outputDimension] :
           llvm::zip_equal(inputShape, output))
        if (inputDimension != 1 && inputDimension != outputDimension)
          return false;
    }
    return llvm::all_of(output, [](int64_t dimension) {
      return dimension > 0 && dimension <= 65535;
    });
  };
  auto supportsLargeActivation = [&](int64_t libraryWords) {
    if (!hasF32InputsAndOutput(1))
      return false;
    const TensorRecord &input = graph.tensors[node.inputs[0]];
    const TensorRecord &output = graph.tensors[node.output];
    return input.type.getNumElements() == output.type.getNumElements() &&
           output.type.getNumElements() > 0 &&
           output.type.getNumElements() <= elementLimit(limits, libraryWords);
  };
  if (isMetadataOnlyAlias(node))
    return !synthesized && isDeviceAlias(graph, node);
  if (node.operation == "Conv")
    return synthesized ? isSynthesizedConvolutionNode(graph, node)
                       : isDeviceConvolutionNode(graph, node);
  if (node.operation == "LayerNormalization")
    return synthesized && isDeviceLayerNormNode(graph, node);
  if (node.operation == "Resize")
    return synthesized && node.provider == "udonatenUpsampleNearest" &&
           hasF32InputsAndOutput(1) &&
           graph.tensors[node.output].type.getNumElements() <=
               deviceSynthesizedSurfaceWords &&
           succeeded(deviceResizeAxes(graph, node));
  if (node.operation == "Add")
    return node.provider == "udonatenAdd" && supportsLargePointwise();
  if (node.operation == "Mul")
    return node.provider == "udonatenMul" && supportsLargePointwise();
  // ATen true division has no library Device kernel; it is a per-element
  // node of the synthesized kernels.
  if (node.operation == "Div")
    return synthesized && node.provider == "udononnxDiv" &&
           supportsLargePointwise();
  // ATen sub (alpha 1) has no library Device kernel of its own; it is a
  // per-element node of the synthesized kernels.
  if (node.operation == "Sub")
    return synthesized && node.provider == "udonatenSub" &&
           supportsLargePointwise();
  // ATen pow (tensor-tensor or tensor-scalar) likewise.
  if (node.operation == "Pow")
    return synthesized && node.provider == "udonatenPow" &&
           supportsLargePointwise();
  // ATen dequantize of a per-tensor or per-channel affine quantized tensor
  // has no library Device kernel; it is a per-element node of the
  // synthesized kernels that reads the packed bytes of its constant.
  // ATen mean.dim has no library Device kernel; it is a row-reduction root
  // of the synthesized kernels.
  if (node.operation == "ReduceMeanV13" || node.operation == "ReduceMean")
    return synthesized && node.provider == "udonatenMean" &&
           succeeded(deviceReduceMean(graph, node));
  if (node.operation == "DequantizeLinear")
    return synthesized && node.provider == "udonatenDequantize" &&
           succeeded(deviceDequantize(graph, node)) &&
           graph.tensors[node.output].type.getNumElements() <=
               deviceSynthesizedSurfaceWords;
  if (node.operation == "Relu")
    return node.provider == "udonatenRelu" && supportsLargeActivation(32768);
  if (node.operation == "Sigmoid")
    return node.provider == "udonatenSigmoid" && supportsLargeActivation(32768);
  if (node.operation == "Tanh")
    return node.provider == "udonatenTanh" && supportsLargeActivation(32768);
  if (node.operation == "AveragePool")
    return !synthesized && node.provider == "udondnnPoolingForward" &&
           hasF32InputsAndOutput(1);
  // ATen erf has no library Device kernel; it is a per-element node of the
  // synthesized kernels.
  if (node.operation == "Erf")
    return synthesized && node.provider == "udonatenErf" &&
           supportsLargeActivation(16384);
  // ATen sqrt likewise.
  if (node.operation == "Sqrt")
    return synthesized && node.provider == "udonatenSqrt" &&
           supportsLargeActivation(16384);
  if (node.operation == "Cos" || node.operation == "Sin" ||
      node.operation == "Neg")
    return node.provider == "udononnx" + node.operation &&
           supportsLargeActivation(16384);
  if (node.operation == "Softmax")
    return isDeviceSoftmaxNode(graph, node, limits);
  if (node.operation == "Transpose")
    return deviceTransposePermutation(graph, node, limits).has_value();
  if (node.operation == "Slice")
    return deviceSliceShape(graph, node, limits).has_value();
  if (node.operation == "Expand")
    return isDeviceExpandNode(graph, node, limits);
  if (node.operation == "Concat")
    return deviceConcatShape(graph, node, limits).has_value();
  if (node.operation == "MatMul" && synthesized)
    return isSynthesizedMatMulNode(graph, node);
  // A Gather beyond the library kernel is a re-indexing node of the
  // synthesized kernels.
  if (node.operation == "Gather" && synthesized)
    return synthesizedGatherAxis(graph, node).has_value();
  if (synthesized)
    return false;
  if (node.operation == "MatMulNBits")
    return isDeviceQ4Node(graph, node);
  if (node.operation == "GatherBlockQuantized")
    return isDeviceGatherBlockQuantizedNode(graph, node);
  if (node.operation == "RmsNorm")
    return isDeviceRmsNormNode(graph, node);
  if (node.operation == "Gather")
    return deviceGatherShape(graph, node).has_value();
  if (node.operation == "Cast")
    return isDeviceCastI64F32Node(graph, node);
  if (node.operation == "Equal")
    return isDeviceEqualNode(graph, node);
  if (node.operation == "Where")
    return isDeviceWhereNode(graph, node);
  if (node.operation == "ScatterND")
    return deviceScatterNDShape(graph, node).has_value();
  if (node.operation == "MatMul")
    return deviceMatMulShape(graph, node).has_value();
  if (node.operation == "Gemm") {
    if (node.provider != "udonblasSgemm" || !hasF32InputsAndOutput(2))
      return false;
    const TensorRecord &left = graph.tensors[node.inputs[0]];
    const TensorRecord &right = graph.tensors[node.inputs[1]];
    const TensorRecord &output = graph.tensors[node.output];
    // The arena SGEMM kernels bound K, the operand capacities and the output
    // surface; anything larger must not reach them.
    return left.type.getRank() == 2 && right.type.getRank() == 2 &&
           left.type.getDimSize(1) >= 1 &&
           left.type.getDimSize(1) <= deviceSgemmMaxK &&
           left.type.getNumElements() <= 131072 &&
           right.type.getNumElements() <= 131072 &&
           output.type.getNumElements() <= 16384;
  }
  return false;
}
} // namespace

bool supportsDeviceNode(const GraphRecord &graph, const NodeRecord &node) {
  return supportsDeviceNodeWithin(graph, node, DeviceKernelLimits::Library) ||
         isSynthesizedDeviceNode(graph, node);
}

/// Whether `node` reads or writes a tensor with an axis of a bounded
/// dimension.
static bool hasDynamicTensor(const GraphRecord &graph, const NodeRecord &node) {
  if (graph.tensors[node.output].dynamic)
    return true;
  return llvm::any_of(node.inputs, [&](int64_t input) {
    return input >= 0 && graph.tensors[input].dynamic;
  });
}

/// The per-element, re-indexing and Softmax nodes a synthesized kernel
/// evaluates with run-time extents. With a dynamic extent they always run
/// that way, so their library kernels keep static contracts.
static bool runsSynthesizedWhenDynamic(const NodeRecord &node) {
  return llvm::is_contained(ArrayRef<StringRef>{"Add", "Mul", "Relu", "Sigmoid",
                                                "Tanh", "Cos", "Sin", "Neg",
                                                "Slice", "Concat", "Expand",
                                                "Transpose", "Softmax"},
                            node.operation);
}

bool isSynthesizedDeviceNode(const GraphRecord &graph, const NodeRecord &node) {
  if (runsSynthesizedWhenDynamic(node) && hasDynamicTensor(graph, node))
    return supportsDeviceNodeWithin(graph, node,
                                    DeviceKernelLimits::Synthesized);
  return !supportsDeviceNodeWithin(graph, node, DeviceKernelLimits::Library) &&
         supportsDeviceNodeWithin(graph, node, DeviceKernelLimits::Synthesized);
}

bool supportsDeviceGraph(const GraphRecord &graph) {
  return llvm::all_of(graph.nodes, [&](const NodeRecord &node) {
    return supportsDeviceNode(graph, node);
  });
}

SmallVector<unsigned> deviceStorage(const GraphRecord &graph,
                                    ArrayRef<unsigned> fusionRoots,
                                    ArrayRef<ONNXAttentionTilePlan> attention) {
  SmallVector<unsigned> storage(graph.tensors.size());
  std::iota(storage.begin(), storage.end(), 0u);
  for (const NodeRecord &node : graph.nodes)
    if (isDeviceAlias(graph, node))
      storage[node.output] = storage[static_cast<unsigned>(node.inputs[0])];

  // Assign non-overlapping intermediate lifetimes to the same physical
  // allocation. A dispatch may read every input while writing its output, so
  // a slot becomes reusable only after the last input use, never at that same
  // node. Graph outputs remain live through the final public-buffer copy.
  // An interior node of a fusion group has no dispatch of its own: the
  // dispatch of the group's root reads the node's operands, which therefore
  // stay live until the root. A result only takes a slot whose last reader
  // dispatched earlier, so the root never shares a buffer with such an
  // operand and a fused kernel never reads the buffer it writes.
  SmallVector<int64_t> dispatchIndex(fusionRoots.begin(), fusionRoots.end());
  for (const auto &plan : attention)
    for (unsigned node : plan.chain)
      dispatchIndex[node] = plan.chain.back();
  SmallVector<int64_t> lastUse(graph.tensors.size(), -1);
  for (auto [nodeIndex, node] : llvm::enumerate(graph.nodes))
    for (int64_t input : node.inputs)
      if (input >= 0) {
        unsigned root = storage[static_cast<unsigned>(input)];
        lastUse[root] = std::max(lastUse[root], dispatchIndex[nodeIndex]);
      }
  for (unsigned output : graph.outputs)
    lastUse[storage[output]] = static_cast<int64_t>(graph.nodes.size());

  struct Slot {
    unsigned root;
    int64_t bytes;
    int64_t availableAfter;
  };
  SmallVector<Slot> slots;
  for (auto [nodeIndex, node] : llvm::enumerate(graph.nodes)) {
    if (isDeviceAlias(graph, node))
      continue;
    unsigned output = node.output;
    if (dispatchIndex[nodeIndex] != static_cast<int64_t>(nodeIndex)) {
      // Never written or read on the Device; it shares the root's result.
      storage[output] = graph.nodes[dispatchIndex[nodeIndex]].output;
      continue;
    }
    const TensorRecord &tensor = graph.tensors[output];
    if (tensor.staticResourceId >= 0 ||
        llvm::is_contained(graph.inputs, output) ||
        llvm::is_contained(graph.outputs, output) ||
        isONNXAttentionOutput(graph, attention, output))
      continue;
    int64_t bytes = deviceAllocationBytes(graph, output);
    Slot *best = nullptr;
    for (Slot &slot : slots)
      if (slot.availableAfter < static_cast<int64_t>(nodeIndex) &&
          slot.bytes >= bytes && (!best || slot.bytes < best->bytes))
        best = &slot;
    if (best) {
      storage[output] = best->root;
      best->availableAfter = lastUse[output];
    } else {
      slots.push_back({output, bytes, lastUse[output]});
    }
  }
  for (unsigned &root : storage)
    while (storage[root] != root)
      root = storage[root];
  return storage;
}

int64_t bindingCapacityBytes(const GraphRecord &graph, unsigned tensorIndex) {
  const TensorRecord &tensor = graph.tensors[tensorIndex];
  return std::max<int64_t>(planElementByteSize(tensor.type.getElementType()),
                           deviceAllocationBytes(graph, tensorIndex));
}

bool isONNXAttentionOutput(const GraphRecord &graph,
                           ArrayRef<ONNXAttentionTilePlan> attention,
                           unsigned tensor) {
  return llvm::any_of(attention, [&](const auto &plan) {
    return graph.nodes[plan.chain.back()].output == tensor;
  });
}

SmallVector<int64_t>
mutableBufferBytes(const GraphRecord &graph, bool deviceGraph,
                   ArrayRef<unsigned> storage,
                   ArrayRef<ONNXAttentionTilePlan> attention,
                   ArrayRef<int64_t> attentionScratch) {
  // The buffers of the graph inputs and outputs are the caller's: a session
  // binds buffers its Host allocated (and plans) itself.
  SmallVector<int64_t> bytes;
  if (!deviceGraph)
    return bytes;

  for (unsigned tensor :
       ownedDeviceBuffers(graph, deviceGraph, storage, attention))
    bytes.push_back(isONNXAttentionOutput(graph, attention, tensor)
                        ? 4 * attentionTileSurface(
                                  graph.tensors[tensor].type.getNumElements())
                                  .words()
                        : deviceAllocationBytes(graph, tensor));
  if (int64_t scratchBytes = operatorScratchBytes(graph))
    bytes.push_back(scratchBytes);
  for (int64_t words : attentionScratch)
    bytes.push_back(4 * attentionTileSurface(words).words());
  return bytes;
}

SmallVector<unsigned> resolvedRunTensors(const GraphRecord &graph,
                                         const HostPlanRecord &plan) {
  llvm::SetVector<unsigned> tensors;
  if (!plan.deviceGraph)
    return {};
  tensors.insert(graph.inputs.begin(), graph.inputs.end());
  tensors.insert(graph.outputs.begin(), graph.outputs.end());
  tensors.insert(plan.ownedDeviceBuffers.begin(),
                 plan.ownedDeviceBuffers.end());
  return SmallVector<unsigned>(tensors.begin(), tensors.end());
}

SmallVector<unsigned>
ownedDeviceBuffers(const GraphRecord &graph, bool deviceGraph,
                   ArrayRef<unsigned> storage,
                   ArrayRef<ONNXAttentionTilePlan> attention) {
  SmallVector<unsigned> owned;
  if (!deviceGraph)
    return owned;
  for (auto [tensorIndex, tensor] : llvm::enumerate(graph.tensors))
    if (storage[tensorIndex] == tensorIndex && tensor.staticResourceId < 0 &&
        !llvm::is_contained(graph.inputs, tensorIndex) &&
        (!llvm::is_contained(graph.outputs, tensorIndex) ||
         needsQ4Surface(graph, tensorIndex) ||
         isONNXAttentionOutput(graph, attention, tensorIndex)))
      owned.push_back(tensorIndex);
  return owned;
}

FailureOr<HostPlanRecord> readHostPlan(ModuleOp module,
                                       const GraphRecord &graph) {
  auto plan = module->getAttrOfType<DictionaryAttr>(hostGraphPlanAttr);
  auto deviceGraph = plan ? plan.getAs<BoolAttr>("device_graph") : BoolAttr();
  auto storage = plan ? plan.getAs<DenseI64ArrayAttr>("device_storage")
                      : DenseI64ArrayAttr();
  auto fusionRoots = plan ? plan.getAs<DenseI64ArrayAttr>("device_fusion_roots")
                          : DenseI64ArrayAttr();
  auto owned = plan ? plan.getAs<DenseI64ArrayAttr>("owned_device_buffers")
                    : DenseI64ArrayAttr();
  auto scratch =
      plan ? plan.getAs<IntegerAttr>("operator_scratch_bytes") : IntegerAttr();
  auto bufferBytes = plan
                         ? plan.getAs<DenseI64ArrayAttr>("mutable_buffer_bytes")
                         : DenseI64ArrayAttr();
  auto handleCapacity =
      plan ? plan.getAs<IntegerAttr>("mutable_handle_capacity") : IntegerAttr();
  if (!deviceGraph || !storage || !fusionRoots || !owned || !scratch ||
      !bufferBytes || !handleCapacity ||
      storage.size() != graph.tensors.size() ||
      fusionRoots.size() != graph.nodes.size() || scratch.getInt() < 0 ||
      handleCapacity.getInt() < 0 ||
      static_cast<int64_t>(bufferBytes.size()) != handleCapacity.getInt())
    return module.emitError("ONNX Host graph plan is malformed");
  HostPlanRecord result{
      deviceGraph.getValue(), {}, {}, {}, scratch.getInt(), {},
      handleCapacity.getInt()};
  result.deviceStorage.reserve(storage.size());
  for (int64_t value : storage.asArrayRef()) {
    if (value < 0 || value >= static_cast<int64_t>(graph.tensors.size()))
      return module.emitError("ONNX Host graph plan has invalid storage");
    result.deviceStorage.push_back(static_cast<unsigned>(value));
  }
  for (auto [nodeIndex, root] : llvm::enumerate(fusionRoots.asArrayRef())) {
    if (root < 0 || root >= static_cast<int64_t>(graph.nodes.size()) ||
        (!result.deviceGraph && root != static_cast<int64_t>(nodeIndex)))
      return module.emitError("ONNX Host graph plan has invalid fusion roots");
    result.deviceFusionRoots.push_back(static_cast<unsigned>(root));
  }
  if (!DeviceFusion::isValid(graph, result.deviceFusionRoots))
    return module.emitError("ONNX Host graph plan has invalid fusion roots");
  llvm::SmallDenseSet<unsigned> seenOwned;
  for (int64_t value : owned.asArrayRef()) {
    if (!result.deviceGraph || value < 0 ||
        value >= static_cast<int64_t>(graph.tensors.size()) ||
        result.deviceStorage[value] != static_cast<unsigned>(value) ||
        !seenOwned.insert(static_cast<unsigned>(value)).second)
      return module.emitError(
          "ONNX Host graph plan has invalid owned device buffers");
    result.ownedDeviceBuffers.push_back(static_cast<unsigned>(value));
  }
  for (int64_t value : bufferBytes.asArrayRef())
    result.mutableBufferBytes.push_back(value);
  auto attention = readONNXAttentionTilePlans(module, graph);
  if (failed(attention))
    return failure();
  if (!attention->empty()) {
    result.attentionTiles = std::move(*attention);
    result.attentionScratchWords =
        planONNXAttentionScratch(graph, result.attentionTiles);
    if (!result.deviceGraph ||
        result.deviceStorage != deviceStorage(graph, result.deviceFusionRoots,
                                              result.attentionTiles) ||
        result.ownedDeviceBuffers !=
            ownedDeviceBuffers(graph, true, result.deviceStorage,
                               result.attentionTiles) ||
        result.mutableBufferBytes !=
            mutableBufferBytes(graph, true, result.deviceStorage,
                               result.attentionTiles,
                               result.attentionScratchWords))
      return module.emitError(
          "ONNX attention scratch plan does not match the graph");
  }
  return result;
}
} // namespace vrc
