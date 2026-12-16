// Describes the library Device kernels a Unity Host dispatches: the
// `device_kernels` entries of the Unity library config. Each entry takes the
// launch (argument kinds, NDRange, words) from the `vrc.dispatch` sites of a
// kernel and the access contract (input words, argument bounds, fragment
// cost) from the library kernel contract below, which holds the element
// limits the ONNX Host planner and the OpenCL AOT runtime check before they
// dispatch the kernel.
#include "VRC/ABI/DeviceWordLimits.h"
#include "VRC/Conversion/Passes.h"
#include "VRC/Dialect/VRC/VRCDialect.h"
#include "udoncl/onnx_device_limits.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace mlir;

namespace vrc {
#define GEN_PASS_DEF_DESCRIBEUNITYDEVICEKERNELSPASS
#include "VRC/Conversion/Passes.h.inc"

namespace {
namespace runtime = ::vrc::vrc;

constexpr StringLiteral descriptionAttribute = "vrc.unity_device_kernels";

struct ArgumentBound {
  int index;
  int64_t minimum;
  int64_t maximum;
};

struct ArgumentLoads {
  int index;
  int64_t loads;
};

struct FragmentCost {
  int64_t loads;
  std::vector<int> active;
  std::vector<ArgumentLoads> perArgument;
};

/// How a contract depends on the static operands of its dispatch sites.
enum class SiteContract {
  /// The access contract is the same for every dispatch.
  Fixed,
  /// udononnx_gather_axis0_f32 reads an immutable table of any shape the
  /// planner accepts: its inner and axis bounds, and so the table capacity,
  /// are the largest constant table shape its sites gather from (the
  /// TinyLlama embedding is 32000 x 2048 words, the LFM2 rotary caches
  /// 128000 x 32). A fixed floor per dimension would combine the widest
  /// table with the longest one into a capacity no word-texel input holds.
  GatherAxis0,
  /// Shorten the source only when every transpose site proves a permutation
  /// over a dense shape whose product equals the number of words it emits.
  StaticTranspose,
};

/// A guarded logical prefix in words. Packed dimensions read one or both
/// positive unsigned halfwords of an i32 argument. The physical draw may
/// also zero padding on its output.
struct BufferWordLimit {
  unsigned bufferArg;
  std::vector<unsigned> factors;
  std::optional<unsigned> ceilDivisor = std::nullopt;
  std::vector<unsigned> scaleFactors = {};
  std::vector<PackedU16Factor> packedU16Factors = {};
  std::vector<PackedU16Factor> packedU16Divisors = {};
  std::vector<PackedU16Factor> packedU16ScaleFactors = {};
  std::optional<unsigned> zeroF32DisablesRead = std::nullopt;
  std::optional<StridedBatch> stridedBatch = std::nullopt;
  std::optional<ConcatPartition> concatPartition = std::nullopt;
  std::optional<SliceInput> sliceInput = std::nullopt;
  std::optional<BroadcastInput> broadcastInput = std::nullopt;
  uint32_t constantDivisor = 1;
  uint32_t constantMultiplier = 1;
  uint32_t finalConstantDivisor = 1;
};

BufferWordLimit concatInputLimit(unsigned buffer, ConcatPartition::Side side) {
  BufferWordLimit limit{buffer, {3}};
  limit.concatPartition = ConcatPartition{4, 5, 6, side};
  return limit;
}

BufferWordLimit sliceInputLimit() {
  BufferWordLimit limit{0, {2}};
  limit.sliceInput = SliceInput{3, 4, 7, 10, 13};
  return limit;
}

BufferWordLimit expandInputLimit() {
  BufferWordLimit limit{0, {2}};
  limit.broadcastInput = BroadcastInput{3, 0, 0, 4, 8, 7};
  return limit;
}

std::vector<BufferWordLimit> quantizedMatMulWordLimits(bool hasZeroPoints) {
  const unsigned previous = hasZeroPoints ? 4 : 3;
  const unsigned output = previous + 1;
  const unsigned m = output + 1;
  const unsigned n = m + 1, k = m + 2;
  const unsigned splits = m + 4, previousPartials = m + 5;
  std::vector<BufferWordLimit> limits{{0, {m, k}}, {1, {k}}, {2, {k}}};
  // The weight and scale start of each column use ceil(K / 32) blocks.
  limits[1].scaleFactors = {n};
  limits[1].constantDivisor = UDONCL_Q4_BLOCK_ELEMENTS;
  limits[1].constantMultiplier = UDONCL_Q4_BLOCK_WORDS;
  limits[2].scaleFactors = {n};
  limits[2].constantDivisor = UDONCL_Q4_BLOCK_ELEMENTS;
  if (hasZeroPoints) {
    // Every column starts on a byte boundary and packs two zero points per
    // byte. Round the full byte payload to words only after including every
    // column.
    BufferWordLimit &zeroPoints = limits.emplace_back(BufferWordLimit{3, {k}});
    zeroPoints.scaleFactors = {n};
    zeroPoints.constantDivisor = 2 * UDONCL_Q4_BLOCK_ELEMENTS;
    zeroPoints.finalConstantDivisor = sizeof(uint32_t);
  }
  limits.push_back({previous, {m, n, previousPartials}});
  limits.push_back({output, {m, n, splits}});
  return limits;
}

std::vector<BufferWordLimit> quantizedGatherWordLimits() {
  std::vector<BufferWordLimit> limits{
      {0, {5}, 6}, {1, {6, 7}}, {2, {6}}, {3, {6}}, {4, {5}}};
  // Use two words for each INT64 index and unpack eight weights per data word.
  limits[0].constantMultiplier = 2;
  limits[1].constantDivisor = 8;
  limits[2].constantDivisor = UDONCL_GBQ_BLOCK_ELEMENTS;
  limits[2].scaleFactors = {7};
  // Zero point bytes round per row. Word padding is added once to the table.
  limits[3].constantDivisor = 2 * UDONCL_GBQ_BLOCK_ELEMENTS;
  limits[3].scaleFactors = {7};
  limits[3].finalConstantDivisor = sizeof(uint32_t);
  return limits;
}

std::vector<BufferWordLimit> stridedSgemmWordLimits() {
  // Each transposed or untransposed input occupies the same dense matrix.
  // A zero input stride broadcasts that matrix to all batches.
  std::vector<BufferWordLimit> limits{{0, {3, 5}}, {1, {4, 5}}, {2, {3, 4, 9}}};
  limits[0].stridedBatch = StridedBatch{9, 6};
  limits[1].stridedBatch = StridedBatch{9, 7};
  return limits;
}

std::vector<BufferWordLimit> castI64WordLimits() {
  // Each active output reads two consecutive little-endian input words.
  BufferWordLimit input{0, {2}};
  input.constantMultiplier = 2;
  return {input, {1, {2}}};
}

std::vector<BufferWordLimit> broadcastWordLimits(unsigned inputs) {
  const unsigned active = inputs + 1;
  const unsigned ranks = active + 1;
  const unsigned shapes = ranks + 1;
  std::vector<BufferWordLimit> limits;
  for (unsigned index = 0; index < inputs; ++index) {
    BufferWordLimit limit{index, {active}};
    limit.broadcastInput = BroadcastInput{
        ranks, index * 3, inputs * 3, shapes + index * 2, shapes + inputs * 2};
    limits.push_back(limit);
  }
  limits.push_back({inputs, {active}});
  return limits;
}

/// The Unity access contract of one UdonCL Device library kernel, which the
/// OpenCL AOT intrinsic lowering dispatches by its fixed kernel id
/// (LowerOpenCLAOTIntrinsics, OpenCLAOT.c `udoncl_kernel_id`). The bounds and
/// capacities are the element limits the ONNX Host planner and the OpenCL AOT
/// runtime enforce before they dispatch the kernel (ONNXHostPlan.h).
struct LibraryKernelContract {
  int32_t id;
  const char *kernel;
  std::vector<int64_t> inputWords;
  std::vector<ArgumentBound> bounds;
  std::optional<FragmentCost> fragmentCost;
  SiteContract site = SiteContract::Fixed;
  std::vector<BufferWordLimit> bufferWordLimits = {};
};

const std::vector<LibraryKernelContract> &libraryKernelContracts() {
  static const std::vector<LibraryKernelContract> contracts = {
      {1, "udonblas_sgemm", {}, {}, std::nullopt},
      {2, "udonblas_sgemv", {}, {}, std::nullopt},
      {207, "udonaten_embedding", {}, {}, std::nullopt},
      {217,
       "udonaten_arena_rms_norm_reduce",
       {},
       {{2, 1, 16384}, {3, 1, 4096}},
       FragmentCost{1, {2}, {}},
       SiteContract::Fixed,
       // Every input sample comes from a complete normalized row below words.
       {{0, {2}}}},
      {218,
       "udonaten_arena_rms_norm_finalize",
       {16384, 16384, 4096},
       {{4, 1, 16384}, {5, 1, 4096}, {7, 1, 1}},
       FragmentCost{66, {4}, {}},
       SiteContract::Fixed,
       // The gid guard covers the data, and the affine weight uses gid % row.
       // Retain the full partials surface shared with the reduction pass.
       {{0, {4}}, {2, {5}}, {3, {4}}}},
      {219, "udononnx_matmul_nbits", {}, {}, std::nullopt},
      {220, "udononnx_gather_copy", {}, {}, std::nullopt},
      {221,
       "udonblas_arena_sgemm",
       {},
       {{3, 1, 16384}, {4, 1, 16384}, {5, 1, 8192}, {6, 0, 1}, {7, 0, 1}},
       FragmentCost{0, {3, 4}, {{5, 2}}},
       SiteContract::Fixed,
       // arena_sgemm.cl reads m*k and n*k words, with either transpose
       // flag, and writes m*n meaningful words.
       {{0, {3, 5}}, {1, {4, 5}}, {2, {3, 4}}}},
      {222, "udononnx_unary_f32", {}, {}, std::nullopt},
      {231, "udondnn_large_pooling_forward", {}, {}, std::nullopt},
      {232,
       "udondnn_large_convolution_forward",
       {},
       {},
       std::nullopt,
       SiteContract::Fixed,
       // large_convolution.cl reads complete input batches up to the highest
       // output batch touched. The filter spans the selected output channels.
       // Previous is sampled only when beta is nonzero.
       {{0, {4}, 8, {6}, {}, {{7}}, {{5}}},
        {1,
         {},
         std::nullopt,
         {},
         {{5, PackedU16Factor::Part::Low},
          {7, PackedU16Factor::Part::Low},
          {9}}},
        {2, {4}, std::nullopt, {}, {}, {}, {}, 15},
        {3, {4}}}},
      // large_pointwise.cl masks the input and previous reads with words
      // and zeroes the physical padding of its output.
      {233,
       "udondnn_large_activation_forward",
       {},
       {},
       std::nullopt,
       SiteContract::Fixed,
       {{0, {3}}, {1, {3}}, {2, {3}}}},
      {234,
       "udondnn_large_op_tensor",
       {131072, 131072, 131072},
       {},
       std::nullopt,
       SiteContract::Fixed,
       // large_pointwise.cl derives each input index from that input's packed
       // N/C and H/W extents. The previous value and output are linear.
       {{0, {}, std::nullopt, {}, {{5}, {6}}},
        {1, {}, std::nullopt, {}, {{7}, {8}}},
        {2, {4}},
        {3, {4}}}},
      // (activation, packed weights, scales, previous partials, output, m, n,
      //  k, k blocks, splits, previous partial planes): the planner and the
      // runtime accept the limits of udoncl/onnx_device_limits.h
      // (isDeviceQ4Node), a K block holds 32 nibbles in four words, and
      // split-K uses at most UDONCL_Q4_MAX_SPLITS planes of the Device
      // surface.
      {235,
       "udononnx_matmul_nbits_q4",
       {UDONCL_Q4_MAX_ROWS * UDONCL_Q4_MAX_DEPTH,
        int64_t{UDONCL_Q4_MAX_COLUMNS} * UDONCL_Q4_MAX_BLOCKS *
            UDONCL_Q4_BLOCK_WORDS,
        int64_t{UDONCL_Q4_MAX_COLUMNS} * UDONCL_Q4_MAX_BLOCKS,
        UDONCL_Q4_SURFACE_WORDS},
       {{5, 1, UDONCL_Q4_MAX_ROWS},
        {6, 1, UDONCL_Q4_MAX_COLUMNS},
        {7, 1, UDONCL_Q4_MAX_DEPTH},
        {8, 0, UDONCL_Q4_MAX_BLOCKS},
        {9, 1, UDONCL_Q4_MAX_SPLITS},
        {10, 0, UDONCL_Q4_MAX_SPLITS}},
       FragmentCost{0, {5, 6, 9}, {{8, 37}, {10, 1}}},
       SiteContract::Fixed,
       quantizedMatMulWordLimits(false)},
      // udononnx_matmul_nbits_q4 with the packed uint8 zero points as
      // input 3: [N, ceil(blocks / 2)] bytes, four to a word.
      {250,
       "udononnx_matmul_nbits_q4_zero_points",
       {UDONCL_Q4_MAX_ROWS * UDONCL_Q4_MAX_DEPTH,
        int64_t{UDONCL_Q4_MAX_COLUMNS} * UDONCL_Q4_MAX_BLOCKS *
            UDONCL_Q4_BLOCK_WORDS,
        int64_t{UDONCL_Q4_MAX_COLUMNS} * UDONCL_Q4_MAX_BLOCKS,
        (int64_t{UDONCL_Q4_MAX_COLUMNS} * ((UDONCL_Q4_MAX_BLOCKS + 1) / 2) +
         3) /
            4,
        UDONCL_Q4_SURFACE_WORDS},
       {{6, 1, UDONCL_Q4_MAX_ROWS},
        {7, 1, UDONCL_Q4_MAX_COLUMNS},
        {8, 1, UDONCL_Q4_MAX_DEPTH},
        {9, 0, UDONCL_Q4_MAX_BLOCKS},
        {10, 1, UDONCL_Q4_MAX_SPLITS},
        {11, 0, UDONCL_Q4_MAX_SPLITS}},
       FragmentCost{0, {6, 7, 10}, {{9, 38}, {11, 1}}},
       SiteContract::Fixed,
       quantizedMatMulWordLimits(true)},
      // (indices, packed data, scales, packed zero points, output, words,
      //  columns, rows): INT64 indices of at most UDONCL_GBQ_MAX_WORDS
      // outputs, and a table of the limits of udoncl/onnx_device_limits.h.
      {251,
       "udononnx_gather_block_quantized_q4",
       {2 * UDONCL_GBQ_MAX_WORDS / UDONCL_GBQ_BLOCK_ELEMENTS,
        int64_t{UDONCL_GBQ_MAX_ROWS} * UDONCL_GBQ_MAX_COLUMNS / 8,
        int64_t{UDONCL_GBQ_MAX_ROWS} * UDONCL_GBQ_MAX_COLUMNS /
            UDONCL_GBQ_BLOCK_ELEMENTS,
        (int64_t{UDONCL_GBQ_MAX_ROWS} *
             ((UDONCL_GBQ_MAX_COLUMNS / UDONCL_GBQ_BLOCK_ELEMENTS + 1) / 2) +
         3) /
            4},
       {{5, 1, UDONCL_GBQ_MAX_WORDS},
        {6, UDONCL_GBQ_BLOCK_ELEMENTS, UDONCL_GBQ_MAX_COLUMNS},
        {7, 1, UDONCL_GBQ_MAX_ROWS}},
       std::nullopt,
       SiteContract::Fixed,
       quantizedGatherWordLimits()},
      {236,
       "udondnn_arena_softmax_forward",
       {},
       {{2, 1, 16384},
        {3, 1, 512},
        {4, 1, 16384},
        {5, 1, 16384},
        {6, 0, 2},
        {7, 0, 1}},
       FragmentCost{1, {2, 3, 4, 5}, {{3, 2}}}},
      {237,
       "udonblas_arena_sgemm_strided_batched",
       {131072, 131072},
       {{3, 1, 16384},
        {4, 1, 16384},
        {5, 1, 8192},
        {6, 0, 131072},
        {7, 0, 131072},
        {8, 1, 16384},
        {9, 1, 16384},
        {10, 0, 1},
        {11, 0, 1}},
       FragmentCost{0, {3, 4, 9}, {{5, 2}}},
       SiteContract::Fixed,
       stridedSgemmWordLimits()},
      {238,
       "udononnx_transpose_f32",
       {131072},
       {{2, 1, 131072}, {3, 1, 5}},
       std::nullopt,
       SiteContract::StaticTranspose,
       {{0, {2}}, {1, {2}}}},
      {239,
       "udononnx_slice_f32",
       {16384},
       {{2, 1, 16384}, {3, 1, 5}},
       std::nullopt,
       SiteContract::Fixed,
       {sliceInputLimit(), {1, {2}}}},
      {240,
       "udononnx_expand_f32",
       {16384},
       {{2, 1, 131072}, {3, 0, 5}, {7, 1, 5}},
       std::nullopt,
       SiteContract::Fixed,
       {expandInputLimit(), {1, {2}}}},
      {241,
       "udononnx_concat2_f32",
       {16384, 16384},
       {{3, 1, 16384}, {4, 1, 16384}, {5, 1, 65535}, {6, 1, 65535}},
       std::nullopt,
       SiteContract::Fixed,
       {concatInputLimit(0, ConcatPartition::Side::Left),
        concatInputLimit(1, ConcatPartition::Side::Right),
        {2, {3}}}},
      {242,
       "udononnx_gather_axis0_f32",
       {},
       {},
       std::nullopt,
       SiteContract::GatherAxis0,
       // reindex.cl reads ceil(words / inner_words) indices, with each
       // index occupying index_words words. The table keeps its full bound.
       {{1, {3}, 4, {6}}, {2, {3}}}},
      {243,
       "udononnx_cast_i64_f32",
       {32768},
       {{2, 1, 16384}},
       std::nullopt,
       SiteContract::Fixed,
       castI64WordLimits()},
      {244,
       "udononnx_equal_f32",
       {16384, 16384},
       // The rank code packs three ranks of at most four.
       {{3, 1, 16384}, {4, 0, 4 | 4 << 3 | 4 << 6}},
       std::nullopt,
       SiteContract::Fixed,
       broadcastWordLimits(2)},
      {245,
       "udononnx_where_f32",
       {16384, 16384, 16384},
       // The rank code packs four ranks of at most four.
       {{4, 1, 16384}, {5, 0, 4 | 4 << 3 | 4 << 6 | 4 << 9}},
       std::nullopt,
       SiteContract::Fixed,
       broadcastWordLimits(3)},
      {246,
       "udononnx_scatter_nd_f32",
       {16384, 2048, 16384},
       {{4, 1, 16384},
        {5, 1, 4},
        {8, 1, 4},
        {9, 1, 256},
        {10, 1, 16384},
        {11, 1, 2}},
       FragmentCost{2, {4}, {{9, 6}}}},
      {247,
       "udonaten_argmax_reduce",
       {131072},
       {{2, 0, 0}, {3, 1, 131072}},
       FragmentCost{256, {}, {}}},
      {248,
       "udonaten_argmax_finalize",
       {131072, 512},
       {{3, 0, 0}, {4, 1, 131072}, {5, 0, 1}},
       FragmentCost{512, {}, {}}},
      {249,
       "udonblas_arena_sgemm_strided_batched_large",
       {67108864, 67108864},
       {{3, 1, 131072},
        {4, 1, 131072},
        {5, 1, 8192},
        {6, 0, 67108864},
        {7, 0, 67108864},
        {8, 1, 131072},
        {9, 1, 131072},
        {10, 0, 1},
        {11, 0, 1}},
       FragmentCost{0, {3, 4, 9}, {{5, 2}}},
       SiteContract::Fixed,
       stridedSgemmWordLimits()},
      // The wide and deep variants of the large kernel (the attention of a
      // 32768-token context): 1048576 output words on a launch surface of
      // 8192 x 128 words, or K up to 32768 in 512 chunks of 64.
      {252,
       "udonblas_arena_sgemm_strided_batched_wide",
       {67108864, 67108864},
       {{3, 1, 1048576},
        {4, 1, 1048576},
        {5, 1, 8192},
        {6, 0, 67108864},
        {7, 0, 67108864},
        {8, 1, 1048576},
        {9, 1, 1048576},
        {10, 0, 1},
        {11, 0, 1}},
       FragmentCost{0, {3, 4, 9}, {{5, 2}}},
       SiteContract::Fixed,
       stridedSgemmWordLimits()},
      {253,
       "udonblas_arena_sgemm_strided_batched_deep",
       {67108864, 67108864},
       {{3, 1, 131072},
        {4, 1, 131072},
        {5, 1, 32768},
        {6, 0, 67108864},
        {7, 0, 67108864},
        {8, 1, 131072},
        {9, 1, 131072},
        {10, 0, 1},
        {11, 0, 1}},
       FragmentCost{0, {3, 4, 9}, {{5, 2}}},
       SiteContract::Fixed,
       stridedSgemmWordLimits()},
      // ATen normal_: numel and the PyTorch thread count within one
      // 16384-word row; the previous words past numel are its input.
      {254,
       "udonaten_normal",
       {16384},
       {{2, 1, 16384}, {3, 1, 16384}},
       std::nullopt},
  };
  return contracts;
}

const LibraryKernelContract *findContract(int64_t id) {
  for (const LibraryKernelContract &contract : libraryKernelContracts())
    if (contract.id == id)
      return &contract;
  return nullptr;
}

Value stripCasts(Value value) {
  while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getNumOperands() != 1)
      break;
    value = cast.getOperand(0);
  }
  return value;
}

/// The value of scalar kernel argument `index` at `dispatch`, when the site
/// passes a compile-time constant.
std::optional<int64_t> constantArgument(runtime::DispatchOp dispatch,
                                        int index) {
  ArrayRef<Attribute> kinds = dispatch.getArgumentKinds().getValue();
  if (index < 0 || index >= static_cast<int>(kinds.size()) ||
      cast<StringAttr>(kinds[index]).getValue() == "buffer")
    return std::nullopt;
  unsigned scalar = 0;
  for (Attribute kind : kinds.take_front(index))
    if (cast<StringAttr>(kind).getValue() != "buffer")
      ++scalar;
  auto descriptor = stripCasts(dispatch.getDesc())
                        .getDefiningOp<runtime::DispatchDescCreateOp>();
  if (!descriptor || scalar >= descriptor.getScalars().size())
    return std::nullopt;
  APInt value;
  if (!matchPattern(stripCasts(descriptor.getScalars()[scalar]),
                    m_ConstantInt(&value)))
    return std::nullopt;
  return value.getSExtValue();
}

LogicalResult verifyBufferWordLimit(runtime::DispatchOp dispatch,
                                    const BufferWordLimit &limit,
                                    uint64_t launchWords) {
  ArrayAttr kinds = dispatch.getArgumentKinds();
  auto hasKind = [&](unsigned index, StringRef kind) {
    return index < kinds.size() &&
           cast<StringAttr>(kinds[index]).getValue() == kind;
  };
  auto isI32 = [&](unsigned index) { return hasKind(index, "i32"); };
  auto isPackedI32 = [&](PackedU16Factor factor) {
    return isI32(factor.argument);
  };
  if (!hasKind(limit.bufferArg, "buffer") ||
      (limit.factors.empty() && limit.packedU16Factors.empty()) ||
      !llvm::all_of(limit.factors, isI32) ||
      !llvm::all_of(limit.scaleFactors, isI32) ||
      !llvm::all_of(limit.packedU16Factors, isPackedI32) ||
      !llvm::all_of(limit.packedU16Divisors, isPackedI32) ||
      !llvm::all_of(limit.packedU16ScaleFactors, isPackedI32) ||
      (limit.zeroF32DisablesRead &&
       !hasKind(*limit.zeroF32DisablesRead, "f32")) ||
      (limit.stridedBatch && (!isI32(limit.stridedBatch->countArgument) ||
                              !isI32(limit.stridedBatch->strideArgument))) ||
      (limit.ceilDivisor && !isI32(*limit.ceilDivisor)))
    return dispatch.emitError(
        "Device buffer word limit ABI does not match the kernel");

  auto multiply = [&](std::optional<uint64_t> &product,
                      ArrayRef<unsigned> factors, int64_t minimum) {
    for (unsigned index : factors) {
      auto value = constantArgument(dispatch, index);
      if (!value) {
        product.reset();
        continue;
      }
      if (*value < minimum) {
        dispatch.emitError(
            "Device buffer word limit has an invalid scalar factor");
        return failure();
      }
      if (!product)
        continue;
      if (*value && *product > UINT64_MAX / uint64_t(*value)) {
        dispatch.emitError("Device buffer word limit overflows");
        return failure();
      }
      *product *= *value;
    }
    return success();
  };
  auto multiplyPacked = [&](std::optional<uint64_t> &product,
                            ArrayRef<PackedU16Factor> factors) {
    for (PackedU16Factor factor : factors) {
      auto value = constantArgument(dispatch, factor.argument);
      if (!value) {
        product.reset();
        continue;
      }
      uint64_t dimensions = factor.value(static_cast<uint32_t>(*value));
      if (!dimensions) {
        dispatch.emitError(
            "Device buffer word limit has a zero packed dimension");
        return failure();
      }
      if (product) {
        if (*product > UINT64_MAX / dimensions) {
          dispatch.emitError("Device buffer word limit overflows");
          return failure();
        }
        *product *= dimensions;
      }
    }
    return success();
  };
  std::optional<uint64_t> product = 1;
  if (failed(multiply(product, limit.factors, 0)) ||
      failed(multiplyPacked(product, limit.packedU16Factors)))
    return failure();
  std::optional<uint64_t> divisor = limit.constantDivisor;
  if (limit.ceilDivisor) {
    auto factor = constantArgument(dispatch, *limit.ceilDivisor);
    if (factor && *factor <= 0)
      return dispatch.emitError(
          "Device buffer word limit divisor is not positive");
    divisor = factor ? std::optional<uint64_t>(*factor * limit.constantDivisor)
                     : std::nullopt;
  }
  if (failed(multiplyPacked(divisor, limit.packedU16Divisors)))
    return failure();
  if (!divisor)
    product.reset();
  else if (product)
    *product = *product / *divisor + (*product % *divisor != 0);
  if (failed(multiply(product, limit.scaleFactors, 1)) ||
      failed(multiplyPacked(product, limit.packedU16ScaleFactors)))
    return failure();
  if (product) {
    if (*product > UINT64_MAX / limit.constantMultiplier)
      return dispatch.emitError("Device buffer word limit overflows");
    *product *= limit.constantMultiplier;
    *product = *product / limit.finalConstantDivisor +
               (*product % limit.finalConstantDivisor != 0);
  }
  unsigned resource = llvm::count_if(
      kinds.getValue().take_front(limit.bufferArg), [](Attribute kind) {
        return cast<StringAttr>(kind).getValue() == "buffer";
      });
  const auto access =
      cast<StringAttr>(dispatch.getResourceAccesses()[resource]).getValue();
  if (limit.zeroF32DisablesRead && access != "read")
    return dispatch.emitError(
        "Device float read guard requires a read argument");
  if (limit.concatPartition) {
    const auto &partition = *limit.concatPartition;
    if (access != "read" || !isI32(partition.innerArgument) ||
        !isI32(partition.leftArgument) || !isI32(partition.rightArgument))
      return dispatch.emitError(
          "Device Concat partition has invalid arguments");
    const auto inner = constantArgument(dispatch, partition.innerArgument);
    const auto left = constantArgument(dispatch, partition.leftArgument);
    const auto right = constantArgument(dispatch, partition.rightArgument);
    if ((inner && *inner <= 0) || (left && *left <= 0) ||
        (right && *right <= 0) ||
        (product && inner && left && right &&
         !partition.words(*product, *inner, *left, *right)))
      return dispatch.emitError("Device Concat partition has invalid extents");
  }
  if (limit.sliceInput) {
    const auto &slice = *limit.sliceInput;
    auto packedI32 = [&](unsigned first) {
      return isI32(first) && isI32(first + 1) && isI32(first + 2);
    };
    if (access != "read" || !isI32(slice.rankArgument) ||
        !packedI32(slice.sourceShapeArgument) ||
        !packedI32(slice.destinationShapeArgument) ||
        !packedI32(slice.startsArgument) || !packedI32(slice.stepsArgument))
      return dispatch.emitError(
          "Device Slice input has invalid shape arguments");
    auto packedConstant =
        [&](unsigned first) -> std::optional<SliceInput::PackedDimensions> {
      const auto x = constantArgument(dispatch, first);
      const auto y = constantArgument(dispatch, first + 1);
      const auto z = constantArgument(dispatch, first + 2);
      if (!x || !y || !z)
        return std::nullopt;
      return SliceInput::PackedDimensions{uint32_t(*x), uint32_t(*y),
                                          uint32_t(*z)};
    };
    const auto rank = constantArgument(dispatch, slice.rankArgument);
    const auto source = packedConstant(slice.sourceShapeArgument);
    const auto destination = packedConstant(slice.destinationShapeArgument);
    const auto starts = packedConstant(slice.startsArgument);
    const auto steps = packedConstant(slice.stepsArgument);
    if ((rank && (*rank <= 0 || *rank > 5)) ||
        (product && rank && source && destination && starts && steps &&
         !SliceInput::words(*product, *rank, *source, *destination, *starts,
                            *steps)))
      return dispatch.emitError("Device Slice input has invalid coordinates");
  }
  if (limit.broadcastInput) {
    const auto &broadcast = *limit.broadcastInput;
    auto packedI32 = [&](unsigned first) {
      for (unsigned index = 0; index < broadcast.shapeWords(); ++index)
        if (!isI32(first + index))
          return false;
      return true;
    };
    const auto outputRankArg =
        broadcast.outputRankArgument.value_or(broadcast.ranksArgument);
    if (access != "read" || !broadcast.validRankFields() ||
        !isI32(broadcast.ranksArgument) || !isI32(outputRankArg) ||
        !packedI32(broadcast.sourceShapeArgument) ||
        !packedI32(broadcast.outputShapeArgument))
      return dispatch.emitError("Device broadcast input has invalid arguments");
    const auto packedConstant =
        [&](unsigned first) -> std::optional<BroadcastInput::PackedDimensions> {
      BroadcastInput::PackedDimensions shape{};
      for (unsigned index = 0; index < broadcast.shapeWords(); ++index) {
        const auto field = constantArgument(dispatch, first + index);
        if (!field)
          return std::nullopt;
        shape[index] = uint32_t(*field);
      }
      return shape;
    };
    const auto sourceRanks =
        constantArgument(dispatch, broadcast.ranksArgument);
    const auto outputRanks = constantArgument(dispatch, outputRankArg);
    const auto source = packedConstant(broadcast.sourceShapeArgument);
    const auto output = packedConstant(broadcast.outputShapeArgument);
    if (product && sourceRanks && outputRanks && source && output &&
        !broadcast.words(*product, *sourceRanks, *outputRanks, *source,
                         *output))
      return dispatch.emitError(
          "Device broadcast input does not match the output shape");
  }
  if (limit.stridedBatch) {
    const auto count =
        constantArgument(dispatch, limit.stridedBatch->countArgument);
    const auto stride =
        constantArgument(dispatch, limit.stridedBatch->strideArgument);
    if (access != "read" || (count && *count <= 0) || (stride && *stride < 0))
      return dispatch.emitError(
          "Device buffer word limit has an invalid batch stride");
    if (product && count && stride) {
      const uint64_t offset = uint64_t(*count - 1) * uint64_t(*stride);
      if (*product > UINT64_MAX - offset)
        return dispatch.emitError("Device buffer word limit overflows");
    }
  }
  if (product && *product > launchWords && access == "write")
    return dispatch.emitError(
        "guarded Device word count is outside its launch extent");
  return success();
}

FailureOr<bool> verifyStaticTransposeShape(runtime::DispatchOp dispatch) {
  const auto words = constantArgument(dispatch, 2);
  const auto rank = constantArgument(dispatch, 3);
  const auto shape01 = constantArgument(dispatch, 4);
  const auto shape23 = constantArgument(dispatch, 5);
  const auto shape4 = constantArgument(dispatch, 6);
  const auto permutation = constantArgument(dispatch, 7);
  if (!words || !rank || !shape01 || !shape23 || !shape4 || !permutation)
    return false;
  if (*rank < 1 || *rank > 5 || *words <= 0)
    return dispatch.emitError("invalid static Device transpose rank or length");
  const uint32_t shape[] = {static_cast<uint32_t>(*shape01),
                            static_cast<uint32_t>(*shape23),
                            static_cast<uint32_t>(*shape4)};
  const uint32_t axes = static_cast<uint32_t>(*permutation);
  int64_t product = 1;
  uint32_t seen = 0;
  for (int64_t axis = 0; axis < *rank; ++axis) {
    uint32_t dimension = (shape[axis / 2] >> ((axis % 2) * 16)) & 0xffffu;
    if (!dimension || product > *words / dimension)
      return dispatch.emitError(
          "static Device transpose shape does not match its length");
    product *= dimension;
    const uint32_t inputAxis = (axes >> (axis * 3)) & 7u;
    if (inputAxis >= *rank || (seen & (1u << inputAxis)))
      return dispatch.emitError(
          "static Device transpose axis map is not a permutation");
    seen |= 1u << inputAxis;
  }
  if (product != *words)
    return dispatch.emitError(
        "static Device transpose shape does not match its length");
  return true;
}

/// The capacity in bytes of every static Device allocation, by resource id.
std::map<int64_t, int64_t> allocationCapacities(ModuleOp module) {
  std::map<int64_t, int64_t> capacities;
  if (auto requirements = module->getAttrOfType<DictionaryAttr>(
          "vrc.static_device_resource_requirements"))
    if (auto resources = requirements.getAs<ArrayAttr>("resources"))
      for (Attribute attribute : resources)
        if (auto resource = dyn_cast<DictionaryAttr>(attribute)) {
          auto resourceId = resource.getAs<IntegerAttr>("resource_id");
          auto bytes = resource.getAs<IntegerAttr>("capacity_bytes");
          if (resourceId && bytes)
            capacities[resourceId.getInt()] = bytes.getInt();
        }
  return capacities;
}

/// The capacities of the allocations a user kernel launch (a
/// `__vrc_enqueue_user_<id>_*` call, whose operand i + 1 is kernel argument
/// i) may pass as buffer argument `argument`, by its static Device resource
/// provenance. None when the launch may pass a buffer of unknown capacity.
std::optional<SmallVector<int64_t>>
launchedCapacities(func::CallOp call, unsigned argument,
                   const std::map<int64_t, int64_t> &capacities) {
  auto provenance =
      call->getAttrOfType<ArrayAttr>("vrc.static_device_operand_provenance");
  for (Attribute attribute : provenance ? provenance : ArrayAttr()) {
    auto entry = dyn_cast<DictionaryAttr>(attribute);
    auto index = entry ? entry.getAs<IntegerAttr>("index") : nullptr;
    auto cases = entry ? entry.getAs<ArrayAttr>("cases") : nullptr;
    if (!index || !cases || index.getInt() != argument + 1)
      continue;
    SmallVector<int64_t> result;
    for (Attribute value : cases) {
      auto item = dyn_cast<DictionaryAttr>(value);
      auto ids = item ? item.getAs<ArrayAttr>("resource_ids") : nullptr;
      auto unknown = item ? item.getAs<BoolAttr>("unknown") : nullptr;
      if (!ids || ids.empty() || !unknown || unknown.getValue())
        return std::nullopt;
      for (Attribute resource : ids) {
        auto capacity = capacities.find(cast<IntegerAttr>(resource).getInt());
        if (capacity == capacities.end())
          return std::nullopt;
        result.push_back(capacity->second);
      }
    }
    return result;
  }
  return std::nullopt;
}

/// The launches of user OpenCL C kernel `id`.
SmallVector<func::CallOp> userKernelLaunches(ModuleOp module, int64_t id) {
  std::string prefix = "__vrc_enqueue_user_" + std::to_string(id) + "_";
  SmallVector<func::CallOp> launches;
  module.walk([&](func::CallOp call) {
    if (call.getCallee().starts_with(prefix))
      launches.push_back(call);
  });
  return launches;
}

/// The indices of the buffer arguments among the argument `kinds`.
SmallVector<unsigned> bufferArguments(ArrayRef<Attribute> kinds) {
  SmallVector<unsigned> buffers;
  for (auto [index, kind] : llvm::enumerate(kinds))
    if (cast<StringAttr>(kind).getValue() == "buffer")
      buffers.push_back(index);
  return buffers;
}

/// The words of each input buffer of user OpenCL C kernel `id` with the
/// argument `kinds`: the largest capacity of the allocations its launches
/// pass for it, by their static Device resource provenance and requirements.
/// Empty when a launch passes an unknown buffer. The last buffer argument is
/// the output.
std::vector<int64_t> userKernelInputWords(ModuleOp module, int64_t id,
                                          ArrayRef<Attribute> kinds) {
  std::map<int64_t, int64_t> capacities = allocationCapacities(module);
  SmallVector<unsigned> inputs = bufferArguments(kinds);
  if (inputs.empty())
    return {};
  inputs.pop_back();
  SmallVector<func::CallOp> launches = userKernelLaunches(module, id);
  if (launches.empty())
    return {};
  std::vector<int64_t> words(inputs.size(), 0);
  for (func::CallOp call : launches)
    for (auto [input, argument] : llvm::enumerate(inputs)) {
      std::optional<SmallVector<int64_t>> passed =
          launchedCapacities(call, argument, capacities);
      if (!passed)
        return {};
      for (int64_t capacity : *passed)
        words[input] = std::max<int64_t>(words[input], (capacity + 3) / 4);
    }
  return words;
}

/// Every launch of user OpenCL C kernel `id` passes an output buffer (the
/// last buffer argument) that holds the `words` words its NDRange writes,
/// one per work item. A launch that may pass a buffer of unknown capacity is
/// not checked here.
LogicalResult verifyUserKernelOutput(ModuleOp module, int64_t id,
                                     StringRef kernel,
                                     ArrayRef<Attribute> kinds, int64_t words) {
  std::map<int64_t, int64_t> capacities = allocationCapacities(module);
  SmallVector<unsigned> buffers = bufferArguments(kinds);
  if (buffers.empty())
    return success();
  unsigned output = buffers.back();
  for (func::CallOp call : userKernelLaunches(module, id)) {
    std::optional<SmallVector<int64_t>> passed =
        launchedCapacities(call, output, capacities);
    for (int64_t capacity : passed ? *passed : SmallVector<int64_t>())
      if (capacity < words * 4)
        return call.emitError()
               << "OpenCL kernel " << kernel << " (id " << id << ") writes "
               << words * 4 << " bytes to output argument " << output
               << ", one 4-byte word per work item of its NDRange, but a "
                  "launch passes a cl_mem of "
               << capacity << " bytes; create that buffer with at least "
               << words * 4 << " bytes or launch at most " << capacity / 4
               << " work items";
  }
  return success();
}

LogicalResult verifyNamedDeviceBufferSizes(ModuleOp module, int64_t id,
                                           StringRef kernel,
                                           ArrayRef<Attribute> kinds) {
  auto layouts =
      module->getAttrOfType<DictionaryAttr>("vrc.named_device_buffer_sizes");
  auto sizes = layouts ? layouts.getAs<DenseI64ArrayAttr>(kernel) : nullptr;
  if (!sizes)
    return success();
  SmallVector<unsigned> buffers = bufferArguments(kinds);
  if (buffers.size() != sizes.size())
    return module.emitError(
               "invalid buffer size contract for named Device kernel '")
           << kernel << "'";
  auto capacities = allocationCapacities(module);
  for (func::CallOp call : userKernelLaunches(module, id))
    for (auto [argument, required] :
         llvm::zip_equal(buffers, sizes.asArrayRef()))
      if (auto passed = launchedCapacities(call, argument, capacities))
        for (int64_t capacity : *passed)
          if (capacity < required)
            return call.emitError("named Device kernel ")
                   << kernel << " requires " << required
                   << " bytes in buffer argument " << argument
                   << ", but a launch passes " << capacity << " bytes";
  return success();
}

/// The dispatch sites of one kernel id, which must agree on its launch.
struct KernelSites {
  SmallVector<runtime::DispatchOp> dispatches;
};

struct DescribeUnityDeviceKernelsPass
    : impl::DescribeUnityDeviceKernelsPassBase<DescribeUnityDeviceKernelsPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    module->removeAttr(descriptionAttribute);
    if (userKernelIds.size() != userKernelNames.size()) {
      module.emitError("user-kernel-ids and user-kernel-names differ in "
                       "length");
      return signalPassFailure();
    }
    std::map<int64_t, std::string> userKernels;
    for (auto [id, name] : llvm::zip(userKernelIds, userKernelNames))
      userKernels[id] = name;
    FailureOr<ArrayAttr> kernels = describe(module, userKernels);
    if (failed(kernels))
      return signalPassFailure();
    module->setAttr(descriptionAttribute, *kernels);
  }

  FailureOr<ArrayAttr>
  describe(ModuleOp module, const std::map<int64_t, std::string> &userKernels) {
    std::map<int64_t, KernelSites> sites;
    module.walk([&](runtime::DispatchOp dispatch) {
      int64_t id = dispatch.getKernelId();
      if (llvm::is_contained(synthesizedKernelIds, id))
        return;
      sites[id].dispatches.push_back(dispatch);
    });
    Builder builder(module.getContext());
    auto integer = [&](int64_t value) -> Attribute {
      return builder.getI64IntegerAttr(value);
    };
    auto integers = [&](auto values) -> Attribute {
      SmallVector<Attribute> result;
      for (auto value : values)
        result.push_back(integer(static_cast<int64_t>(value)));
      return builder.getArrayAttr(result);
    };
    SmallVector<Attribute> result;
    for (auto &item : sites) {
      int64_t id = item.first;
      const KernelSites &kernelSites = item.second;
      runtime::DispatchOp first = kernelSites.dispatches.front();
      const LibraryKernelContract *contract = findContract(id);
      // A user OpenCL C kernel has no access contract beyond its launch: the
      // gather proof bounds every input by the output words.
      auto user = userKernels.find(id);
      std::optional<LibraryKernelContract> userContract;
      if (!contract && user != userKernels.end()) {
        userContract = LibraryKernelContract{static_cast<int32_t>(id),
                                             user->second.c_str(),
                                             {},
                                             {},
                                             std::nullopt};
        contract = &*userContract;
      }
      if (!contract)
        return first.emitError()
               << "the Unity Host dispatches Device kernel id " << id
               << ", which is neither a UdonCL Device library kernel nor an "
                  "OpenCL C kernel of the Host's Device libraries";
      for (runtime::DispatchOp dispatch : kernelSites.dispatches)
        if (dispatch.getArgumentKindsAttr() != first.getArgumentKindsAttr() ||
            dispatch.getGlobalSizeAttr() != first.getGlobalSizeAttr() ||
            dispatch.getLocalSizeAttr() != first.getLocalSizeAttr() ||
            dispatch.getGlobalOffsetAttr() != first.getGlobalOffsetAttr())
          return dispatch.emitError()
                 << "the dispatches of Device kernel " << contract->kernel
                 << " (id " << id
                 << ") disagree on its argument kinds or NDRange";
      std::vector<int64_t> inputWords = contract->inputWords;
      std::vector<ArgumentBound> bounds = contract->bounds;
      // A user kernel may read every word of the buffers its launches pass.
      if (userContract)
        inputWords = userKernelInputWords(module, id,
                                          first.getArgumentKinds().getValue());
      if (contract->site == SiteContract::GatherAxis0) {
        // (data, indices, output, output words, inner words, axis extent,
        //  index words): at most 16384 output words and INT64 indices.
        int64_t inner = 1, axis = 1;
        for (runtime::DispatchOp dispatch : kernelSites.dispatches) {
          std::optional<int64_t> siteInner = constantArgument(dispatch, 4);
          std::optional<int64_t> siteAxis = constantArgument(dispatch, 5);
          if (!siteInner || !siteAxis)
            return dispatch.emitError()
                   << "Device kernel " << contract->kernel << " (id " << id
                   << ") reads a table whose shape (arguments 4 and 5) is "
                      "not a compile-time constant at every dispatch site, "
                      "so its input_words and argument_bounds cannot be "
                      "derived";
          inner = std::max(inner, *siteInner);
          axis = std::max(axis, *siteAxis);
        }
        inputWords = {axis * inner, 32768};
        bounds = {{3, 1, 16384}, {4, 1, inner}, {5, 1, axis}, {6, 1, 2}};
      }
      // A site must stay within the contract the kernel is compiled against.
      for (runtime::DispatchOp dispatch : kernelSites.dispatches)
        for (const ArgumentBound &bound : bounds) {
          std::optional<int64_t> value =
              constantArgument(dispatch, bound.index);
          if (value && (*value < bound.minimum || *value > bound.maximum))
            return dispatch.emitError()
                   << "a dispatch of Device kernel " << contract->kernel
                   << " (id " << id << ") passes " << *value << " as argument "
                   << bound.index << ", outside its library contract ["
                   << bound.minimum << ", " << bound.maximum << "]";
        }
      int64_t words = 1;
      for (int32_t extent : first.getGlobalSize())
        words *= extent;
      if (userContract && failed(verifyUserKernelOutput(
                              module, id, contract->kernel,
                              first.getArgumentKinds().getValue(), words)))
        return failure();
      if (userContract && failed(verifyNamedDeviceBufferSizes(
                              module, id, contract->kernel,
                              first.getArgumentKinds().getValue())))
        return failure();
      SmallVector<NamedAttribute> entry{
          builder.getNamedAttr("schema_version", integer(1)),
          builder.getNamedAttr("kernel",
                               builder.getStringAttr(contract->kernel)),
          builder.getNamedAttr("kernel_id", integer(id)),
          builder.getNamedAttr("argument_kinds", first.getArgumentKindsAttr()),
          builder.getNamedAttr("global_size", integers(first.getGlobalSize())),
          builder.getNamedAttr("local_size", integers(first.getLocalSize())),
          builder.getNamedAttr("global_offset",
                               integers(first.getGlobalOffset())),
      };
      // A user kernel that reads no buffer is one invocation writing its
      // output, not a gather of its inputs.
      if (!userContract ||
          llvm::count_if(first.getArgumentKinds(), [](Attribute kind) {
            return cast<StringAttr>(kind).getValue() == "buffer";
          }) >= 2) {
        entry.push_back(builder.getNamedAttr(
            "profile", builder.getStringAttr("gather-f32")));
        entry.push_back(builder.getNamedAttr("words", integer(words)));
      }
      if (!inputWords.empty())
        entry.push_back(
            builder.getNamedAttr("input_words", integers(inputWords)));
      if (!contract->bufferWordLimits.empty()) {
        bool transposeReadsProven = true;
        if (contract->site == SiteContract::StaticTranspose) {
          for (runtime::DispatchOp dispatch : kernelSites.dispatches) {
            auto proof = verifyStaticTransposeShape(dispatch);
            if (failed(proof))
              return failure();
            transposeReadsProven &= *proof;
          }
        }
        auto packed = [&](ArrayRef<PackedU16Factor> factors) {
          SmallVector<Attribute> attributes;
          for (PackedU16Factor factor : factors) {
            if (factor.part == PackedU16Factor::Part::Both)
              attributes.push_back(integer(factor.argument));
            else
              attributes.push_back(builder.getDictionaryAttr({
                  builder.getNamedAttr("arg", integer(factor.argument)),
                  builder.getNamedAttr(
                      "half",
                      builder.getStringAttr(
                          factor.part == PackedU16Factor::Part::Low ? "low"
                                                                    : "high")),
              }));
          }
          return builder.getArrayAttr(attributes);
        };
        SmallVector<Attribute> limits;
        for (const auto &limit : contract->bufferWordLimits) {
          if (!transposeReadsProven && limit.bufferArg == 0)
            continue;
          for (runtime::DispatchOp dispatch : kernelSites.dispatches)
            if (failed(verifyBufferWordLimit(dispatch, limit, words)))
              return failure();
          SmallVector<NamedAttribute> fields{
              builder.getNamedAttr("buffer_arg", integer(limit.bufferArg)),
              builder.getNamedAttr("factors", integers(limit.factors))};
          if (limit.ceilDivisor)
            fields.push_back(builder.getNamedAttr("ceil_divisor",
                                                  integer(*limit.ceilDivisor)));
          if (!limit.scaleFactors.empty())
            fields.push_back(builder.getNamedAttr(
                "scale_factors", integers(limit.scaleFactors)));
          if (!limit.packedU16Factors.empty())
            fields.push_back(builder.getNamedAttr(
                "packed_u16_factors", packed(limit.packedU16Factors)));
          if (!limit.packedU16Divisors.empty())
            fields.push_back(builder.getNamedAttr(
                "packed_u16_divisors", packed(limit.packedU16Divisors)));
          if (!limit.packedU16ScaleFactors.empty())
            fields.push_back(
                builder.getNamedAttr("packed_u16_scale_factors",
                                     packed(limit.packedU16ScaleFactors)));
          if (limit.zeroF32DisablesRead)
            fields.push_back(builder.getNamedAttr(
                "zero_f32_disables_read", integer(*limit.zeroF32DisablesRead)));
          if (limit.stridedBatch)
            fields.push_back(builder.getNamedAttr(
                "strided_batch",
                builder.getDictionaryAttr({
                    builder.getNamedAttr(
                        "count", integer(limit.stridedBatch->countArgument)),
                    builder.getNamedAttr(
                        "stride", integer(limit.stridedBatch->strideArgument)),
                })));
          if (limit.constantDivisor != 1)
            fields.push_back(builder.getNamedAttr(
                "constant_divisor", integer(limit.constantDivisor)));
          if (limit.constantMultiplier != 1)
            fields.push_back(builder.getNamedAttr(
                "constant_multiplier", integer(limit.constantMultiplier)));
          if (limit.finalConstantDivisor != 1)
            fields.push_back(builder.getNamedAttr(
                "final_constant_divisor", integer(limit.finalConstantDivisor)));
          if (limit.concatPartition) {
            const auto &concat = *limit.concatPartition;
            fields.push_back(builder.getNamedAttr(
                "concat_partition",
                builder.getDictionaryAttr({
                    builder.getNamedAttr("inner",
                                         integer(concat.innerArgument)),
                    builder.getNamedAttr("left", integer(concat.leftArgument)),
                    builder.getNamedAttr("right",
                                         integer(concat.rightArgument)),
                    builder.getNamedAttr(
                        "side", builder.getStringAttr(
                                    concat.side == ConcatPartition::Side::Left
                                        ? "left"
                                        : "right")),
                })));
          }
          if (limit.sliceInput) {
            const auto &slice = *limit.sliceInput;
            fields.push_back(builder.getNamedAttr(
                "slice_input",
                builder.getDictionaryAttr({
                    builder.getNamedAttr("rank", integer(slice.rankArgument)),
                    builder.getNamedAttr("source_shape",
                                         integer(slice.sourceShapeArgument)),
                    builder.getNamedAttr(
                        "destination_shape",
                        integer(slice.destinationShapeArgument)),
                    builder.getNamedAttr("starts",
                                         integer(slice.startsArgument)),
                    builder.getNamedAttr("steps", integer(slice.stepsArgument)),
                })));
          }
          if (limit.broadcastInput) {
            const auto &broadcast = *limit.broadcastInput;
            SmallVector<NamedAttribute> shapeFields{
                builder.getNamedAttr("ranks", integer(broadcast.ranksArgument)),
                builder.getNamedAttr("source_rank_shift",
                                     integer(broadcast.sourceRankShift)),
                builder.getNamedAttr("output_rank_shift",
                                     integer(broadcast.outputRankShift)),
                builder.getNamedAttr("source_shape",
                                     integer(broadcast.sourceShapeArgument)),
                builder.getNamedAttr("output_shape",
                                     integer(broadcast.outputShapeArgument))};
            if (broadcast.outputRankArgument)
              shapeFields.push_back(builder.getNamedAttr(
                  "output_rank", integer(*broadcast.outputRankArgument)));
            fields.push_back(builder.getNamedAttr(
                "broadcast_input", builder.getDictionaryAttr(shapeFields)));
          }
          limits.push_back(builder.getDictionaryAttr(fields));
        }
        entry.push_back(builder.getNamedAttr("buffer_word_limits",
                                             builder.getArrayAttr(limits)));
      }
      if (!bounds.empty()) {
        SmallVector<Attribute> values;
        for (const ArgumentBound &bound : bounds)
          values.push_back(builder.getDictionaryAttr(
              {builder.getNamedAttr("index", integer(bound.index)),
               builder.getNamedAttr("min", integer(bound.minimum)),
               builder.getNamedAttr("max", integer(bound.maximum))}));
        entry.push_back(builder.getNamedAttr("argument_bounds",
                                             builder.getArrayAttr(values)));
      }
      if (contract->fragmentCost) {
        SmallVector<NamedAttribute> cost{builder.getNamedAttr(
            "loads", integer(contract->fragmentCost->loads))};
        if (!contract->fragmentCost->active.empty())
          cost.push_back(builder.getNamedAttr(
              "active", integers(contract->fragmentCost->active)));
        if (!contract->fragmentCost->perArgument.empty()) {
          SmallVector<Attribute> perArgument;
          for (const ArgumentLoads &term : contract->fragmentCost->perArgument)
            perArgument.push_back(builder.getDictionaryAttr(
                {builder.getNamedAttr("index", integer(term.index)),
                 builder.getNamedAttr("loads", integer(term.loads))}));
          cost.push_back(builder.getNamedAttr(
              "per_argument", builder.getArrayAttr(perArgument)));
        }
        entry.push_back(builder.getNamedAttr("fragment_cost",
                                             builder.getDictionaryAttr(cost)));
      }
      result.push_back(builder.getDictionaryAttr(entry));
    }
    return builder.getArrayAttr(result);
  }
};
} // namespace
} // namespace vrc
