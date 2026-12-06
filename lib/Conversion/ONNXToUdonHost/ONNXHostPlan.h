#ifndef VRC_CONVERSION_ONNXTOUDONHOST_ONNXHOSTPLAN_H
#define VRC_CONVERSION_ONNXTOUDONHOST_ONNXHOSTPLAN_H

#include "ONNXAttentionTilePlan.h"
#include "ONNXHostGraph.h"

#include "VRC/Dialect/VRCGPU/GatherLimits.h"
#include "udoncl/onnx_device_limits.h"

#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"

#include <optional>
#include <string>

namespace vrc {
struct ONNXHostPlan {
  bool deviceGraph;
  llvm::SmallVector<unsigned> deviceStorage;
  /// Root of the fusion group of every node; see ONNXHostFusion.h.
  llvm::SmallVector<unsigned> deviceFusionRoots;
  llvm::SmallVector<unsigned> ownedDeviceBuffers;
  int64_t operatorScratchBytes;
  llvm::SmallVector<int64_t> mutableBufferBytes;
  int64_t mutableHandleCapacity;
  llvm::SmallVector<ONNXAttentionTilePlan, 1> attentionTiles;
  llvm::SmallVector<int64_t> attentionScratchWords;
};

struct ONNXHostDeviceSliceShape {
  llvm::SmallVector<int64_t> starts;
  llvm::SmallVector<int64_t> steps;
};

struct ONNXHostDeviceConcatShape {
  int64_t innerWords;
  int64_t leftExtent;
  int64_t rightExtent;
};

struct ONNXHostDeviceGatherShape {
  int64_t innerWords;
  int64_t axisExtent;
  int64_t indexWords;
};

struct ONNXHostDeviceScatterNDShape {
  int64_t tupleRank;
  int64_t updateCount;
  int64_t sliceWords;
  int64_t indexWords;
};

struct ONNXHostDeviceMatMulShape {
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t leftBatches;
  int64_t rightBatches;
  int64_t outputBatches;
};

/// Whose element limits a Device node must meet. A library kernel addresses a
/// fixed number of words per operand and launches a fixed surface; a
/// synthesized kernel (ONNXHostFusionKernel.h) launches the rows its result
/// needs, so only the gather surface bounds it.
enum class DeviceKernelLimits { Library, Synthesized };
/// Words of the largest tensor a synthesized kernel reads or writes as a
/// whole Device buffer.
inline constexpr int64_t deviceSynthesizedSurfaceWords = vrcgpu::gatherMaxWords;
/// Elements of the longest axis a synthesized reduction loops over.
inline constexpr int64_t deviceSynthesizedMaxReduction =
    vrcgpu::gatherMaxTripCount;

using HostPlanRecord = ONNXHostPlan;
using DeviceSliceShape = ONNXHostDeviceSliceShape;
using DeviceConcatShape = ONNXHostDeviceConcatShape;
using DeviceGatherShape = ONNXHostDeviceGatherShape;
using DeviceScatterNDShape = ONNXHostDeviceScatterNDShape;
using DeviceMatMulShape = ONNXHostDeviceMatMulShape;

inline constexpr llvm::StringLiteral onnxHostPlanAttr = "udoncl.onnx_host_plan";
inline constexpr llvm::StringLiteral hostGraphPlanAttr = onnxHostPlanAttr;

llvm::SmallVector<int64_t, 4> tensor4d(mlir::RankedTensorType type);
llvm::SmallVector<int64_t, 4> broadcastTensor4d(mlir::RankedTensorType type);
int64_t integerAttribute(const NodeRecord &node, llvm::StringRef name,
                         int64_t fallback);
llvm::SmallVector<int64_t>
integerArrayAttribute(const NodeRecord &node, llvm::StringRef name,
                      llvm::ArrayRef<int64_t> fallback);
bool isMetadataOnlyAlias(const NodeRecord &node);
/// The largest extent of the bounded dimension `symbol` on any graph input
/// or output: the largest pitch a bound buffer may give its axis.
int64_t dimensionCapacity(const GraphRecord &graph, llvm::StringRef symbol);
/// How the buffer that holds a tensor with an axis of a bounded dimension
/// lays out that axis. A Device buffer a node writes holds the tensor dense
/// at its run-time extent (pitch = extent), which keeps the library kernels'
/// contiguous contracts; a constant (a bounded prefix) is planned at the
/// bound (pitch = largest extent); a graph input or output has the pitch its
/// binding gave (buffer_dims).
struct DynamicLayout {
  enum Kind { Dense, Bound, Binding };
  Kind kind;
  /// For a Binding: the graph output (or input) index.
  bool output = false;
  unsigned binding = 0;
};
/// The layout of the buffer that holds `tensor`, following metadata aliases
/// to the tensor that owns the buffer. Nothing for a tensor without a
/// dynamic axis.
std::optional<DynamicLayout> dynamicLayout(const GraphRecord &graph,
                                           unsigned tensor);
/// Whether every element of `tensor` is where a dense layout puts it at any
/// extent: its layout is dense, or no axis before the dynamic one has more
/// than one element.
bool hasDenseDynamicLayout(const GraphRecord &graph, unsigned tensor);
/// The index of the bounded dimension `symbol` in GraphRecord::dimensionBounds.
unsigned dimensionIndex(const GraphRecord &graph, llvm::StringRef symbol);
/// A graph output that is Concat(graph input, x) along an axis of a bounded
/// dimension, with that input as the first operand: the same element type
/// and the same extents on every other axis. When a session binds both to
/// the same buffer with the same pitch, the input is the leading block of
/// the output, and the run writes only the rows of `x` (in-place Concat).
/// A row (the words after the axis) is a multiple of four words, so the
/// rows are whole texels in every Device texel format.
struct InPlaceConcat {
  unsigned input;
  unsigned output;
  int64_t axis;
  unsigned node;
};
llvm::SmallVector<InPlaceConcat> inPlaceConcats(const GraphRecord &graph);
/// Why `node` cannot run with the dynamic extents of its tensors (axes of a
/// bounded dimension), or nothing when it has none or supports them.
std::optional<std::string> unsupportedDynamicExtent(const GraphRecord &graph,
                                                    const NodeRecord &node);
bool isDeviceAlias(const GraphRecord &graph, const NodeRecord &node);
std::optional<float> scalarF32(const TensorRecord &tensor);
std::optional<llvm::SmallVector<int64_t>>
staticI64Values(const TensorRecord &tensor);
// The shape contracts below accept the node within the element limits of
// `limits`; the library kernel's by default.
std::optional<DeviceSliceShape>
deviceSliceShape(const GraphRecord &graph, const NodeRecord &node,
                 DeviceKernelLimits limits = DeviceKernelLimits::Library);
bool isDeviceExpandNode(
    const GraphRecord &graph, const NodeRecord &node,
    DeviceKernelLimits limits = DeviceKernelLimits::Library);
std::optional<DeviceConcatShape>
deviceConcatShape(const GraphRecord &graph, const NodeRecord &node,
                  DeviceKernelLimits limits = DeviceKernelLimits::Library);
std::optional<DeviceGatherShape> deviceGatherShape(const GraphRecord &graph,
                                                   const NodeRecord &node);
bool isDeviceCastI64F32Node(const GraphRecord &graph, const NodeRecord &node);
bool isDeviceEqualNode(const GraphRecord &graph, const NodeRecord &node);
bool isDeviceWhereNode(const GraphRecord &graph, const NodeRecord &node);
std::optional<DeviceScatterNDShape>
deviceScatterNDShape(const GraphRecord &graph, const NodeRecord &node);
/// Words of the input and of the filter udondnn_large_convolution_forward
/// addresses, words of its output surface (8192 x 2 fragments) and products
/// it sums per output word.
inline constexpr int64_t deviceConvolutionOperandWords = 16384;
inline constexpr int64_t deviceConvolutionOutputWords = 16384;
inline constexpr int64_t deviceConvolutionMaxReduction = 256;
/// The explicit padding (begin H, begin W, end H, end W), strides and
/// dilations of an f32 2D Conv (rank-4 NCHW input, filter and output) the
/// Device computes: no bias, group 1, auto_pad NOTSET or VALID, and the
/// output extents ONNX defines for them. Nothing for any other Conv.
struct DeviceConvolutionGeometry {
  llvm::SmallVector<int64_t> pads;
  llvm::SmallVector<int64_t> strides;
  llvm::SmallVector<int64_t> dilations;
};
std::optional<DeviceConvolutionGeometry>
deviceConvolutionGeometry(const GraphRecord &graph, const NodeRecord &node);
/// A Conv of deviceConvolutionGeometry that
/// udondnn_large_convolution_forward computes: symmetric padding, every
/// extent and attribute within 16 bits and the operands, output and
/// reduction within the limits above.
bool isDeviceConvolutionNode(const GraphRecord &graph, const NodeRecord &node);
/// A Conv of deviceConvolutionGeometry that a synthesized kernel computes:
/// input, filter and output within deviceSynthesizedSurfaceWords and at most
/// deviceSynthesizedMaxReduction products per output word.
bool isSynthesizedConvolutionNode(const GraphRecord &graph,
                                  const NodeRecord &node);
bool isDeviceRmsNormNode(const GraphRecord &graph, const NodeRecord &node);
bool isDeviceSoftmaxNode(
    const GraphRecord &graph, const NodeRecord &node,
    DeviceKernelLimits limits = DeviceKernelLimits::Library);
std::optional<llvm::SmallVector<int64_t>> deviceTransposePermutation(
    const GraphRecord &graph, const NodeRecord &node,
    DeviceKernelLimits limits = DeviceKernelLimits::Library);
/// K bound of the udonblas_arena_sgemm kernels (32 guarded chunks of 256).
inline constexpr int64_t deviceSgemmMaxK = 8192;
/// Operand words the non-batched udonblas_arena_sgemm kernel addresses; a
/// larger operand goes through the strided-batched kernel with one batch.
inline constexpr int64_t deviceSgemmOperandWords = 16384;
/// Operand and output words of udonblas_arena_sgemm_strided_batched. A
/// product beyond either runs udonblas_arena_sgemm_strided_batched_large,
/// whose operands may be whole Device buffer textures and whose launch
/// surface is 8192 x 16 words.
inline constexpr int64_t deviceBatchedSgemmOperandWords = 131072;
inline constexpr int64_t deviceBatchedSgemmOutputWords = 16384;
inline constexpr int64_t deviceLargeSgemmOperandWords = vrcgpu::gatherMaxWords;
inline constexpr int64_t deviceLargeSgemmOutputWords = 131072;
/// udonblas_arena_sgemm_strided_batched_wide launches 8192 x 128 words, and
/// udonblas_arena_sgemm_strided_batched_deep reduces K <= 32768 (512 chunks
/// of 64); both take the large kernel's operands. They cover the attention
/// of a 32768-token context, scores and values.
inline constexpr int64_t deviceWideSgemmOutputWords = 1048576;
inline constexpr int64_t deviceDeepSgemmMaxK = 32768;
/// An f32 MatMul of operands of rank at least two, with batch axes that
/// broadcast (NumPy) to the output's, that a synthesized kernel computes: K
/// at most deviceSynthesizedMaxReduction and the operands and the output
/// within deviceSynthesizedSurfaceWords.
bool isSynthesizedMatMulNode(const GraphRecord &graph, const NodeRecord &node);
std::optional<DeviceMatMulShape> deviceMatMulShape(const GraphRecord &graph,
                                                   const NodeRecord &node);
/// The strided-batched SGEMM kernel that holds `shape`: the small one, else
/// the large one for operands or outputs beyond it, else the wide one for
/// outputs beyond the large surface or the deep one for K beyond 8192.
enum class BatchedSgemmKernel { Small, Large, Wide, Deep };
BatchedSgemmKernel batchedSgemmKernel(const DeviceMatMulShape &shape);
/// True if the strided-batched SGEMM of `shape` exceeds the operand or output
/// words of udonblas_arena_sgemm_strided_batched.
bool needsLargeBatchedSgemm(const DeviceMatMulShape &shape);
bool isDeviceQ4Node(const GraphRecord &graph, const NodeRecord &node);
/// A com.microsoft::GatherBlockQuantized node that
/// udononnx_gather_block_quantized_q4 runs: 4-bit uint8 data, block size 32,
/// gather_axis 0, quantize_axis 1, explicit packed zero points, INT64
/// indices, within the limits of udoncl/onnx_device_limits.h.
bool isDeviceGatherBlockQuantizedNode(const GraphRecord &graph,
                                      const NodeRecord &node);
/// Whether a Device Q4 MatMulNBits node has explicit packed uint8 zero
/// points (udononnx_matmul_nbits_q4_zero_points) instead of the implicit 8.
bool hasDeviceQ4ZeroPoints(const NodeRecord &node);
/// K blocks of 32 that one udononnx_matmul_nbits_q4 fragment accumulates and
/// partial planes one dispatch writes or sums (udoncl/onnx_device_limits.h).
inline constexpr int64_t deviceQ4DispatchBlocks = UDONCL_Q4_DISPATCH_BLOCKS;
inline constexpr int64_t deviceQ4MaxSplits = UDONCL_Q4_MAX_SPLITS;

/// A reduction-heavy Device kernel in which one fragment computes one output
/// word by a serial reduction (a GEMV-shaped kernel). Split-K runs it as S
/// partial fragments per output, each over `unitsPerSplit` consecutive units
/// of the reduction, followed by one ordered sum pass over the S partials.
struct DeviceSplitKProblem {
  /// Output words, i.e. fragments of the unsplit kernel.
  int64_t outputs;
  /// Serial reduction length of one output word, in kernel units.
  int64_t units;
  /// Texel Loads and shader statements one fragment executes per unit.
  int64_t loadsPerUnit;
  int64_t statementsPerUnit;
  /// Kernel limits: units one fragment may reduce, partial planes one
  /// dispatch may write or sum, and words of the partial surface.
  int64_t maxUnitsPerSplit;
  int64_t maxSplits;
  int64_t partialWords;
};
struct DeviceSplitK {
  /// 1 runs the unsplit kernel in one dispatch.
  int64_t splits;
  int64_t unitsPerSplit;
};
/// Chooses the split count with the smallest modelled GPU time; see the
/// definition for the model. Returns nothing when no schedule fits the
/// kernel limits.
std::optional<DeviceSplitK>
chooseDeviceSplitK(const DeviceSplitKProblem &problem);
/// The split-K schedule of a Device Q4 MatMulNBits node (isDeviceQ4Node).
std::optional<DeviceSplitK> deviceQ4SplitK(const GraphRecord &graph,
                                           const NodeRecord &node);

/// A row reduction followed by an elementwise pass over the row (Softmax).
/// The one-pass kernel re-reduces the whole row in every output fragment, so
/// its work grows with the square of the row length. The two-pass schedule
/// instead writes `chunks` partial statistics per row once, each over
/// `chunkLength` consecutive elements, and the elementwise pass combines the
/// partials of its row.
struct DeviceRowReductionProblem {
  /// Rows, and elements of one row (the reduced axis).
  int64_t rows;
  int64_t extent;
  /// Texel Loads and statements of one evaluation of the row operand.
  int64_t loadsPerElement;
  int64_t statementsPerElement;
  /// Words of the statistics surface (two words per partial).
  int64_t statisticsWords;
};
struct DeviceRowReduction {
  /// 0 runs the one-pass kernel.
  int64_t chunks;
  int64_t chunkLength;
};
/// Chooses between the one-pass kernel and the two-pass schedule with the
/// split-K latency/throughput model (chooseDeviceSplitK). Two passes must
/// save more than a tenth of the one-pass time.
DeviceRowReduction
chooseDeviceRowReduction(const DeviceRowReductionProblem &problem);
/// Most partial statistics per row of a two-pass row reduction.
inline constexpr int64_t deviceRowReductionMaxChunks = 64;
/// Words of the operator scratch a statistics pass may write: two rows of
/// the 8192-word surface, so its whole launch surface fits.
inline constexpr int64_t deviceRowStatisticsWords = 16384;
/// Shape of the rows a Device Softmax node (isDeviceSoftmaxNode within
/// synthesized limits) normalizes:
/// `outer` x `extent` x `inner`, reducing the middle axis.
struct DeviceSoftmaxRows {
  int64_t outer;
  int64_t extent;
  int64_t inner;
  int64_t rows() const { return outer * inner; }
};
std::optional<DeviceSoftmaxRows> deviceSoftmaxRows(const GraphRecord &graph,
                                                   const NodeRecord &node);
/// The schedule of a Device Softmax node, assuming the largest operand a
/// fused Softmax may read; chunks 0 is the one-pass kernel.
DeviceRowReduction deviceSoftmaxSchedule(const GraphRecord &graph,
                                         const NodeRecord &node);
/// A LayerNormalization (opset 17) a synthesized kernel computes: f32 rows
/// over the trailing axes from `axis` (stash_type 1), scale and bias that
/// broadcast to the input, the input within the synthesized surface, and a
/// row that one counted loop folds or that two passes of at most
/// deviceRowReductionMaxChunks chunks of such loops fold.
bool isDeviceLayerNormNode(const GraphRecord &graph, const NodeRecord &node);
/// The rows of a Device row reduction: a Softmax over its axis, or a
/// LayerNormalization over its trailing axes (outer rows, inner 1).
std::optional<DeviceSoftmaxRows>
deviceRowReductionRows(const GraphRecord &graph, const NodeRecord &node);
/// The schedule of a Device row reduction; chunks 0 is the one-pass kernel.
DeviceRowReduction deviceRowReductionSchedule(const GraphRecord &graph,
                                              const NodeRecord &node);
/// How a nearest Resize maps an output coordinate o of one axis to an input
/// coordinate: o (an axis it keeps), o / factor (an integer upsampling) or
/// o * factor + offset (an integer downsampling).
struct DeviceResizeAxis {
  enum Kind { Identity, Upsample, Downsample };
  Kind kind;
  int64_t factor = 1;
  int64_t offset = 0;
};
/// The axis maps of an ONNX Resize (opset 19) with mode nearest, or why it is
/// not one the Device computes. The input coordinate of every output
/// coordinate is evaluated at compile time with the ONNX definition of the
/// coordinate transformation and nearest rounding, clamped to the input,
/// and the Resize is accepted only when every axis is one of the maps of
/// DeviceResizeAxis exactly. Scales or sizes are constants; antialias, axes,
/// tf_crop_and_resize and a keep_aspect_ratio_policy other than stretch are
/// rejected.
llvm::FailureOr<llvm::SmallVector<DeviceResizeAxis>>
deviceResizeAxes(const GraphRecord &graph, const NodeRecord &node,
                 std::string *reason = nullptr);
/// An ONNX DequantizeLinear the Device computes: (x - zero_point) * scale of
/// a constant int8/uint8 (or, as the frontend writes it, int4/uint4) tensor
/// x packed four bytes to a word, with one f32 scale (and zero point of x's
/// type) for the tensor (axis -1), one per index of `axis` (repeating every
/// `inner` elements of x), or one per block of `block` elements along it.
struct DeviceDequantize {
  int64_t axis = -1;
  int64_t channels = 1;
  int64_t inner = 1;
  bool isUnsigned = false;
  bool hasZeroPoint = false;
  /// Bits per value: 8, or 4 (two values to a byte, low nibble first).
  unsigned bits = 8;
  /// Elements along `axis` that share a scale (opset 21 blocks), or 0.
  int64_t block = 0;
  /// The shape of the values (and of the result).
  llvm::SmallVector<int64_t> shape;
};
/// The DequantizeLinear contract the Device implements (opsets 10 to 23
/// without blocks), or why `node` is outside it: x is a constant int8 or
/// uint8 tensor, the scale f32 with one element or one per index of the
/// normalized axis, an optional zero point of x's type and the scale's
/// shape, block_size 0 and an f32 result.
llvm::FailureOr<DeviceDequantize>
deviceDequantize(const GraphRecord &graph, const NodeRecord &node,
                 std::string *reason = nullptr);
/// An ONNX ReduceMean the Device computes: the mean of the input elements
/// at the reduced axes (`reduced`, one flag per input axis) of every output
/// element, `count` of them.
struct DeviceReduceMean {
  llvm::SmallVector<bool> reduced;
  int64_t count = 1;
};
/// The ReduceMean contract of the synthesized kernels (opset 13 with an
/// axes attribute, which udoncl-fold-onnx-reduce-mean-axes makes of opset
/// 18 with constant axes), or why `node` is outside it: f32 static shapes,
/// distinct axes inside the input (none: every axis), the output shape
/// keepdims gives, and at most deviceSynthesizedMaxReduction elements per
/// output.
llvm::FailureOr<DeviceReduceMean>
deviceReduceMean(const GraphRecord &graph, const NodeRecord &node,
                 std::string *reason = nullptr);
/// A Gather a synthesized kernel evaluates: an f32 tensor of static shape
/// gathered along any axis by int32 or int64 indices (a negative index
/// counts from the end), its result within the synthesized surface.
std::optional<int64_t> synthesizedGatherAxis(const GraphRecord &graph,
                                             const NodeRecord &node);
/// Device words of the buffer of `tensorIndex`: elements, or bytes / 4
/// rounded up for a byte tensor packed four to a word.
int64_t deviceTensorWords(const GraphRecord &graph, unsigned tensorIndex);
int64_t operatorScratchBytes(const GraphRecord &graph);
bool needsQ4Surface(const GraphRecord &graph, unsigned tensorIndex);
/// Bytes of the Device buffer that holds `tensorIndex`.
int64_t deviceAllocationBytes(const GraphRecord &graph, unsigned tensorIndex);
int64_t bindingCapacityBytes(const GraphRecord &graph, unsigned tensorIndex);
/// True if the Device runs `node`: a library kernel holds it, or it is a node
/// a synthesized kernel evaluates (isSynthesizedDeviceNode).
bool supportsDeviceNode(const GraphRecord &graph, const NodeRecord &node);
/// True if `node` is beyond the limits of its library kernel but a per-element,
/// re-indexing or Softmax node a synthesized kernel evaluates within the gather
/// surface. It runs inside its fusion group or, outside every group, as a
/// synthesized kernel of its own.
bool isSynthesizedDeviceNode(const GraphRecord &graph, const NodeRecord &node);
bool supportsDeviceGraph(const GraphRecord &graph);
/// Assigns every tensor the tensor whose Device buffer holds it.
/// `fusionRoots` maps every node to the node whose dispatch computes it: the
/// operands of a fused node stay live until that dispatch, and its result
/// has no buffer of its own.
llvm::SmallVector<unsigned>
deviceStorage(const GraphRecord &graph, llvm::ArrayRef<unsigned> fusionRoots,
              llvm::ArrayRef<ONNXAttentionTilePlan> attention = {});
bool isONNXAttentionOutput(const GraphRecord &graph,
                           llvm::ArrayRef<ONNXAttentionTilePlan> attention,
                           unsigned tensor);
llvm::SmallVector<unsigned>
ownedDeviceBuffers(const GraphRecord &graph, bool deviceGraph,
                   llvm::ArrayRef<unsigned> storage,
                   llvm::ArrayRef<ONNXAttentionTilePlan> attention = {});
/// The tensors whose physical buffer token a Device graph run resolves at
/// run time, in resolution order without repeats: the bound inputs, the
/// bound outputs, and the Device buffers the session owns.
llvm::SmallVector<unsigned> resolvedRunTensors(const GraphRecord &graph,
                                               const HostPlanRecord &plan);
/// Bytes of every Device buffer the session itself allocates: the ones it
/// owns (ownedDeviceBuffers) and the operator scratch. The buffers bound to
/// the graph inputs and outputs belong to the caller.
llvm::SmallVector<int64_t>
mutableBufferBytes(const GraphRecord &graph, bool deviceGraph,
                   llvm::ArrayRef<unsigned> storage,
                   llvm::ArrayRef<ONNXAttentionTilePlan> attention = {},
                   llvm::ArrayRef<int64_t> attentionScratch = {});
mlir::FailureOr<HostPlanRecord> readHostPlan(mlir::ModuleOp module,
                                             const GraphRecord &graph);
} // namespace vrc

#endif
