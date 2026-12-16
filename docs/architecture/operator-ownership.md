# Operator ownership

Public APIs follow the component that implements the corresponding PyTorch
CUDA operation. GPU execution alone does not make an operation cuBLAS or
cuDNN.

| Operation | PyTorch CUDA owner | Udon public owner | Interface contract |
| --- | --- | --- | --- |
| GEMM, GEMV, and DOT | cuBLAS-shaped ATen backend calls | UdonBLAS | CUDA 13.0 cuBLAS argument, layout, enum, and status semantics |
| Explicit cuDNN convolution, activation, pooling, softmax, batch normalization, and OpTensor calls | cuDNN Legacy API | UdonDNN | matching cuDNN API after the prefix |
| Add, subtract, multiply, ReLU, sigmoid, tanh | ATen pointwise schemas and TensorIterator CUDA kernels | UdonATen | corresponding ATen tensor argument order, alpha, broadcasting, and unary semantics |
| Embedding lookup | ATen `embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)`; implemented through `index_select` | UdonATen | weight and indices first, followed by the three ATen options |
| Gather/indexing | ATen CUDA scatter/gather and indexing kernels | UdonATen | ATen gather/index-select semantics; do not disguise it as cuDNN |
| RMSNorm | ATen `rms_norm(input, normalized_shape, weight=None, eps=None)` and the fused CUDA layer-norm kernel | UdonATen | normalized shape and optional weight/epsilon semantics; no cuDNN alpha/beta |
| LayerNorm (ONNX LayerNormalization; InstanceNormalization and exported GroupNorm after the frontend's canonicalization) | ATen `native_layer_norm(input, normalized_shape, weight, bias, eps)` and its CUDA kernel | UdonATen | normalized shape from `axis`, weight and bias, epsilon; ONNX scale and bias broadcast to the input |
| Tile/repeat | ATen tensor-shape/repeat implementation | UdonATen | `tile(input, dims)` semantics |
| Nearest resize (ONNX Resize, mode nearest) | ATen `upsample_nearest{1,2,3}d` (`UpSampleNearest*.cu`) | UdonATen | ONNX Resize 19 attributes; integer up- or downsampling per axis only |
| Mean reduction (ONNX ReduceMean) | ATen `mean.dim` (the CUDA reduce kernel `mean_kernel_cuda`, `ReduceMomentKernel.cu`) | UdonATen | ONNX axes (attribute, or a constant input in opset 18), keepdims, noop_with_empty_axes |
| Power (ONNX Pow) | ATen `pow.Tensor_Tensor` / `pow.Tensor_Scalar` (`PowKernel.cu`) | UdonATen | f32 base and exponent with NumPy broadcasting; C `pow` semantics |
| Square root (ONNX Sqrt) | ATen `sqrt` (TensorIterator CUDA `sqrt_kernel_cuda`) | UdonATen | f32 `sqrt(x)` per element |
| Error function (ONNX Erf) | ATen `erf` (TensorIterator CUDA `erf_kernel_cuda`, `UnarySpecialOpsKernel.cu`) | UdonATen | f32 `erf(x)` per element |
| Dequantization (ONNX DequantizeLinear) | ATen `dequantize` of a per-tensor or per-channel affine quantized tensor (`dequantize_tensor_per_{tensor,channel}_affine`, CUDA in `quantized/cuda/AffineQuantizer.cu`); blocks as TorchAO's groupwise affine dequantization | UdonATen | `(x - zero_point) * scale` in float32 with ONNX `axis` and `block_size`; constant int8/uint8/int4/uint4 values, f32 scale |
| ONNX Runtime weight-only linear | `com.microsoft::MatMulNBits` extension | UdonONNXOperators | ONNX Runtime bits/block-size, packed or unpacked zero point, optional `g_idx`/bias, and FP32/FP16/BF16 activation contract |
| ONNX Runtime quantized gather | `com.microsoft::GatherBlockQuantized` extension (no PyTorch CUDA kernel) | UdonONNXOperators | ONNX Runtime bits/block-size, gather/quantize axis, packed uint8 zero point contract |
| Normal sampling (`Tensor.normal_`, `torch.randn`) | ATen `normal_` (`normal_kernel` in `cuda/DistributionTemplates.h`) over the curand device API, `curandStatePhilox4_32_10_t` | UdonATen | `normal_(mean, std, generator)` with the CUDA generator's seed and Philox offset; the same values as PyTorch on CUDA |

Authoritative sources:

- NVIDIA CUDA 13.0 cuBLAS Level-2 and Level-3 APIs:
  <https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html>
- PyTorch ATen native operator registration and dispatch:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md>
- PyTorch CUDA BLAS backend declarations (`gemm`, `gemv`, and `dot`), which
  preserve the cuBLAS-shaped argument contracts:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/CUDABlas.h>
- ATen pointwise schemas, including `add.Tensor`, `sub.Tensor`, `relu`, `tanh`,
  and their TensorIterator dispatch:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml>
- ATen ReLU's `clamp_min(self, 0)` implementation:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Activation.cpp>
- ATen CUDA multiply, sigmoid, and tanh kernels:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/BinaryMulKernel.cu>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/UnarySpecialOpsKernel.cu>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/UnaryGeometricTanhKernel.cu>
- Embedding implementation:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Embedding.cpp>
- ATen CUDA `normal_kernel` (curand Philox4x32-10 and `curand_normal4`) and
  the CPU Philox engine with its known-answer test:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/DistributionTemplates.h>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/core/PhiloxRNGEngine.h>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/test/cpu_generator_test.cpp>
- CUDA gather/scatter implementation:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/ScatterGatherKernel.cu>
- RMSNorm frontend and fused implementation:
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/layer_norm.cpp>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu>
- ATen `tile` schema and its `repeat` decomposition (leading-one promotion,
  followed by a parallel copy):
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/TensorShape.cpp>
- TorchAO INT4 weight-only configuration and dispatch:
  <https://github.com/pytorch/ao/blob/main/torchao/quantization/quant_api.py>
- ATen INT4 schema and CUDA implementation (`[M,K]` input, `[M,N]` output,
  group sizes 32/64/128/256):
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml>
  and
  <https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/int4mm.cu>

Embedding now exposes only `udonatenEmbedding`; the former public
`udondnnExtGatherForward` shortcut has been removed. Its Device kernel is named
and packaged as UdonATen, following PyTorch's `embedding` delegation to
CUDA `index_select`. ONNX plans and generated Host code expose that same
UdonATen contract. Both the small packed RMSNorm kernel and the large two-pass
path are UdonATen-owned and are no longer named or packaged as UdonDNN
extensions. Its arena
profile executes up to 16,384 words with normalized rows up to 4,096 words as
an UdonATen-owned two-pass reduction and normalization, without CPU readback.
The optional ATen weight is a separate readonly texture input rather than a
packed-state offset. The same rule applies
to pointwise Add, Sub, Mul, ReLU, Sigmoid, and Tanh: their public calls are
UdonATen-shaped. Large ONNX pointwise tensors use the private
`udonaten_arena_pointwise` Device backend; this is an ATen execution detail and
does not add an UdonDNN extension or public API. Smaller validated paths may
still reuse compatible UdonDNN kernels privately. ONNX Gemm and Softmax arena
profiles are private Device backends of the existing `udonblasSgemm` and
`udondnnSoftmaxForward` contracts; they do not add public APIs. Tile is implemented directly
as the ATen-shaped `udonatenTile` operation. ONNX Tile uses the private
`udonaten_arena_tile` backend to write at texture-arena offset zero, without
adding a UdonDNN extension. ONNX Runtime extension `MatMulNBits` belongs to
`UdonONNXOperators`; its packed weights and zero-point formats are not exposed
as an ATen, UdonBLAS, or UdonDNN public extension. The superseded
`udonatenWeightInt4packMm` and private `udonblasBackendSgemvQ4` paths were
removed rather than retained as competing quantized-matrix APIs.
The Device-resident Q4 kernel `udononnx_matmul_nbits_q4` is a private
UdonONNXOperators schedule of that ONNX Runtime contract, not a public API.
It runs split-K: a partial dispatch gives each output word S fragments, each
accumulating a slice of at most 256 K blocks in ascending K order into a
scratch plane, and an ordered sum dispatch adds the S planes in ascending
plane order into the output (S = 1 is one serial whole-K dispatch). The Host
chooses S at compile time with the generic cost model `chooseDeviceSplitK`
from the output count, K and the kernel's per-block cost only, so results
are deterministic run to run but not bit-identical to the serial K order.
Changing that schedule keeps the `MatMulNBits` semantics and adds no `Ext`
entry point. `udononnx_matmul_nbits_q4_zero_points` is the same private
schedule for a node with explicit zero points: the ONNX Runtime packed
uint8 `[N, ceil(blocks / 2)]` tensor, two 4-bit zero points per byte with
the even block in the low nibble, so every weight is
`(q - zero point) * scale` instead of `(q - 8) * scale` (the LFM2
lm_head). Its limits, and those of the implicit kernel, are defined once in
`include/udoncl/onnx_device_limits.h` (M <= 4, N <= 65536, K <= 8192).
`udoncl-simplify-onnx-views` turns an ONNX `ScatterND` without reduction
whose constant indices overwrite every element of its data once, in
row-major order, into a `Reshape` of its updates: by the ONNX definition its
result is then exactly the updates. Such a ScatterND (the attention-mask
reshaping of exported decoder graphs) stays an UdonONNXOperators node until
then; the rewrite only removes a dispatch whose library kernel addresses at
most 256 index tuples, which bounded the Context Capacity.

`udoncl-decompose-onnx-conv-bias` is a graph rewrite between two existing
owners, not an API. ONNX `Conv(X, W, B)` maps to `udondnnConvolutionForward`
(cuDNN `cudnnConvolutionForward`, which has no bias argument); PyTorch's
`at::_convolution` adds the bias after the cuDNN call with ATen
`add_(bias.reshape({1, M, 1, ...}))`. The rewrite does the same: the Conv
loses its bias input and an ONNX `Add` of the bias as an `[M, 1, ..., 1]`
tensor follows it, which lowers to UdonATen `udonatenAdd`. Graph validation
still rejects a Conv that reaches lowering with a bias.

`udoncl-split-onnx-oversized-batched-products` changes no owner either. A
batched MatMul whose result exceeds one Device buffer (attention scores of
a 512 x 512 diffusion UNet: [2, 8, 4096, 4096]) and the chain that reads
it up to the MatMul that reduces it (per-element operations and a Softmax
over a trailing axis) are repeated per chunk of the flattened batch axes,
with Reshape, Slice and Concat re-indexing around them; every chunk keeps
the UdonBLAS, UdonDNN and UdonATen operators of the chain and computes what
they compute for its batches.

`udoncl-decompose-onnx-gemm` is a graph rewrite between existing owners as
well. ONNX `Gemm(A, B, C)` is `alpha * op(A) op(B) + beta * C`; PyTorch
computes a Linear layer (exported as Gemm with transB = 1 and a 1-D bias)
as ATen `addmm(bias, input, weight.t())`, a cuBLAS GEMM over the bias, and
the UdonBLAS SGEMM contract has no broadcast bias. The rewrite writes the
Gemm as an ONNX `MatMul` of `op(A)` and `op(B)` (UdonBLAS SGEMM, or the
synthesized product beyond the arena kernels; a constant transpose is
folded, a run-time one is a re-indexing `Transpose`), a `Mul` by alpha when
alpha is not 1 and an `Add` of `C` (times beta when beta is not 1, folded
for a constant C), both UdonATen pointwise operators. C broadcasts to
`[M, N]` with NumPy rules, which include every unidirectional broadcast
Gemm allows.

A Conv beyond `udondnn_large_convolution_forward` (more than 16384 input,
filter or output words, more than 256 products per output, or asymmetric
padding) runs as a synthesized kernel of the ONNX Host instead: a private
schedule of the same `udondnnConvolutionForward` contract (cross
correlation, no bias, group 1), not an API. One fragment per output word
sums input times filter over the input channels and filter taps in the
library kernel's ascending order and arithmetic, skipping the taps in the
padding.

ONNX `LayerNormalization` maps to the UdonATen layer norm `udonatenLayerNorm`,
after ATen `native_layer_norm` (`aten/src/ATen/native/layer_norm.cpp` and
`cuda/layer_norm_kernel.cu`), not to cuDNN. It has no Host library function
and no library Device kernel: it runs as a synthesized kernel, a private
schedule of that contract. ONNX-MLIR canonicalizes `InstanceNormalization`
to a `LayerNormalization` over the spatial axes, so PyTorch's exported
GroupNorm (Reshape, InstanceNormalization, Reshape, Mul, Add) reaches it as
a LayerNormalization of the group rows. A row the one-pass kernel folds
twice (mean, then squared deviations) is at most one counted loop long;
longer rows (a group of a large image) run as a two-pass row reduction,
whose statistics pass writes the sum and the squared deviations of each
chunk and whose elementwise pass combines the chunks (Chan et al.). Only
float32 statistics (`stash_type` 1) with a bias input are implemented;
other variants and the optional Mean/InvStdDev outputs are rejected.

ONNX `Resize` with mode nearest maps to UdonATen `udonatenUpsampleNearest`
(ATen `upsample_nearest*d`, `aten/src/ATen/native/cuda/UpSampleNearest2d.cu`),
not to cuDNN. It is a re-indexing node of the synthesized kernels, a private
schedule that fuses into its readers. The frontend upgrades the Resize of
opsets 13 and 18 to opset 19. At compile time the input coordinate of every
output coordinate of an axis is evaluated with the ONNX definition of the
coordinate transformation and nearest rounding, clamped to the input, and
the Resize is accepted only when every axis is kept, upsampled by an integer
(`o / k`) or downsampled by one (`o * k + offset`) exactly; other mappings,
other modes, `antialias`, `axes` and `tf_crop_and_resize` are rejected.

A MatMul beyond the arena SGEMM kernels (more than 1048576 output words,
more than 32768 products per output, or batch axes that broadcast in both
operands) runs as a synthesized kernel of the ONNX Host: a private schedule
of the same `udonblasSgemmStridedBatched` contract, not an API. One fragment
per output word sums the products in ascending K order, with NumPy
broadcasting of the batch axes.

ONNX `Div` of f32 tensors (ATen `div.Tensor`, true division) keeps its
`udononnxDiv` provider, which has no Host library function and no library
Device kernel; on the Device it is a per-element node of the synthesized
kernels with NumPy broadcasting, like Add and Mul. ONNX `Sub` keeps its
UdonATen `udonatenSub` provider (ATen `sub.Tensor`, alpha 1) and is such a
node as well.

A Gather beyond the UdonONNXOperators library gather kernel (more than
16384 result words, such as the token embedding of a text encoder for a
batch of prompts) keeps its `udononnxGather` provider and is a re-indexing
node of the synthesized kernels along any axis: each output element reads
its int32 index (or the low word of an int64 one), counts a negative index
from the end, clamps it into the axis (ONNX leaves an index outside it
undefined) and reads that element of the f32 data.

ONNX `Sqrt` of f32 tensors is ATen `sqrt`, owned by UdonATen as the
provider `udonatenSqrt`: a per-element node of the synthesized kernels
(HLSL `sqrt`) with no Host library function and no library Device kernel.

ONNX `Pow` of f32 tensors is ATen `pow` (`pow_tensor_tensor_kernel` and
`pow_tensor_scalar_kernel` in `PowKernel.cu`), owned by UdonATen as the
provider `udonatenPow`: a per-element node of the synthesized kernels with
NumPy broadcasting. A constant scalar exponent that ATen's
`pow_tensor_scalar` special-cases is exact arithmetic (0: 1, 1: x, 2: x x,
3: x x x, 0.5: sqrt x, -0.5: 1 / sqrt x, -1: 1 / x, -2: 1 / (x x)); any
other exponent is `exp(y log |x|)`, negated for a negative base and an
odd integer exponent, NaN for a negative base and a fractional exponent,
and 1 for a zero exponent or a base of 1, as C `pow` defines them. Its
error grows with `|y log |x||`. Native ONNX Device tests compare the
range of errors against CPU ONNX Runtime for the supported floating-point
exponents. [Native ONNX Device cases](../../tests/native/onnx/OnnxTest.cpp)

ONNX `ReduceMean` of f32 tensors is ATen `mean.dim(self, dim, keepdim)`,
a TensorIterator reduction (`mean_kernel_cuda` sums and multiplies by
1 / count). UdonATen owns it as the provider `udonatenMean`, which has no
Host library function and no library Device kernel: it is a reduction root
of the synthesized kernels. `udoncl-fold-onnx-reduce-mean-axes` makes an
opset 18 ReduceMean with constant axes the opset 13 form (axes attribute;
empty axes with `noop_with_empty_axes` are the identity, absent or empty
axes reduce every axis). Every output element sums its input elements over
the reduced axes, which may be any distinct axes, in ascending row-major
order of their coordinates, in one counted loop of at most 131072 elements,
and multiplies the sum by `1 / count`; `keepdims` only shapes the output.
Graph validation rejects axes computed at run time, repeated axes, axes
outside the input and longer reductions.

ONNX `Erf` of f32 tensors is ATen `erf` (a unary TensorIterator kernel,
`erf_kernel_cuda`, which calls CUDA's `erff`). UdonATen owns it as the
provider `udonatenErf`, which has no Host library function and no library
Device kernel: it is a per-element node of the synthesized kernels. HLSL
has no erf, so the kernel computes `x + x P(x^2)` for |x| <= 0.927734375
and `1 - exp(Q(min(|x|, 4)))` with the sign of x above it, both within
about 1.2 ulp of erf in float32 (least-squares fits, Horner's rule).
The Native ONNX tests check both regions, their boundary, saturation and
the exact GELU of a transformer against the CPU ONNX Runtime.
[Native ONNX Device cases](../../tests/native/onnx/OnnxTest.cpp)

ONNX `DequantizeLinear` is ATen `dequantize` (the PyTorch ONNX exporter
maps `aten::dequantize` to it): `AffineQuantizer.cpp` dispatches a
per-tensor or per-channel affine quantized tensor to
`dequantize_tensor_per_tensor_affine` or
`dequantize_tensor_per_channel_affine`, whose CUDA kernels in
`aten/src/ATen/native/quantized/cuda/AffineQuantizer.cu` compute
`(q - zero_point) * scale` in float. UdonATen owns it as the provider
`udonatenDequantize`, which has no Host library function and no library
Device kernel: it is a per-element node of the synthesized kernels. The
values (and the zero point) are constant int8 or uint8 tensors whose static
tensors pack four bytes to a little-endian word; the node reads byte
`e % 4` of word `e / 4`, extends it with its sign (int8) or zeros (uint8),
subtracts the zero point (0 when it is absent) exactly and multiplies by
the f32 scale of the element's index of `axis`, or by the only scale. A
graph keeps the weights quantized in its static tensors, and the node
writes (or fuses into a reader) the f32 values each run. Graph validation
rejects every other DequantizeLinear: `block_size` (opset 21 blocked
quantization), values of another type (int4, int16, int32, float8), values
or zero points that are not constants, a scale that is not f32 (the float16
and bfloat16 results of opset 19), and scale or zero point shapes outside
the per-tensor or per-axis forms. `udoncl-materialize-onnx-constants` makes
unsigned constants signless and marks the DequantizeLinear that reads them
`udoncl.unsigned_values`, so the uint8 reading survives.

Opset 21 blocks (`block_size`: `block_size` consecutive elements along
`axis` share a scale and zero point; the scale has the values' shape with
`ceil(extent / block_size)` along the axis) are TorchAO's groupwise affine
dequantization (`dequantize_affine` with a block size per dimension,
`torchao/quantization/quant_primitives.py`), which computes
`(q - zero_point) * scale` per group in the same order, so they stay this
operator. ONNX-MLIR's DequantizeLinear (opset 19) can represent neither
blocks nor int4/uint4 values (it crashes on an int4 initializer), and
ONNX-MLIR stays unmodified, so the UdonCL frontend rewrites such a
DequantizeLinear of a constant before the import: it becomes
`com.lemolatoon.udoncl` `UdonclDequantizeLinear` of the values' bytes as
ONNX stores them (int4/uint4 two to a byte, low nibble first) with the
attributes `axis`, `block_size`, `element_type` (the ONNX data type) and
`shape`, which the lowering reads as the same DequantizeLinear. The
kernel reads nibble `e % 2` of byte `e / 2` (or byte `e`), extends its
sign for int4/int8, and takes the scale and zero point of the element's
coordinates with the axis coordinate divided by the block size. A graph
keeps int4 weights at half a byte each in its static tensors.

`udoncl-merge-onnx-sibling-matmulnbits` is a graph rewrite inside that
contract, not a new operator: `MatMulNBits` nodes that read one activation
with equal K, bits and block size, constant weights and no zero points,
`g_idx` or bias become one `MatMulNBits` over the stacked weight and scale
rows, and each original result is an ONNX `Slice` of its last axis. ONNX
Runtime defines every output column from its own weight row and scales, so
the merged node computes each column from the same operands in the same
order. The ONNX lit tests check the merged graph and its column slices.
Native ONNX and packed-texel tests exercise the Device dot product and
split reduction. The Device may choose a
different split-K schedule for the merged node than for the separate ones,
which changes only the rounding order. The Slices are re-indexing nodes and fuse into
their readers like any other.

`udoncl-fold-onnx-repeated-matmul-operand` keeps ONNX `MatMul` an UdonBLAS
`udonblasSgemmStridedBatched` call and adds no API. When the right operand
of a MatMul is a Reshape of an Expand that repeats each matrix R times along
the axis merged into the batch (the grouped-query attention key/value
expansion), the R left matrices of a group multiply one matrix; the rewrite
stacks them as R * M rows of one batch and multiplies the matrices before the
Expand. Each output element is the same dot product in the same K order, and
`udonblas-arena-sgemm-kernel` checks the folded batches bit for bit against
the repeated ones. A right operand that transposes its last two axes and
scales every element by a constant scalar after the repetition (the key
operand of attention) first moves the Transpose and the Mul in front of the
Expand: every element is still the product of the same key element and the
same scalar, computed once per key instead of once per repeat, and the fold
then applies. The Mul stays an UdonATen operator and the Transpose an
UdonONNXOperators re-indexing node.

`udonblas_arena_sgemm_strided_batched_large` is a second private backend of
the same `udonblasSgemmStridedBatched` contract, not an API: the same kernel
body, operand by operand and K in the same ascending order, with operands up
to a whole Device buffer texture (8192 x 8192 words) instead of 131072 words
and a launch surface of 8192 x 16 words instead of 8192 x 2. ONNX Host
finalization selects it only for a product beyond the smaller kernel (the
attention scores and values of a 4096-token context), so every other
dispatch keeps the smaller surface and its cost. `udonblas-arena-sgemm-kernel`
checks it against a double-precision product and bit for bit against the
smaller kernel where both apply.

`udonblas_arena_sgemm_strided_batched_wide` and
`udonblas_arena_sgemm_strided_batched_deep` are two more private backends of
the same contract with the large kernel's body and one bound raised each:
the wide one launches 8192 x 128 words (outputs up to 1048576 words, the
scores of 32 query heads over a 32768-token context), the deep one reduces
K up to 32768 in 512 chunks (the weighted sum of 32768 values). Host
finalization selects them only for products beyond the large kernel
(`batchedSgemmKernel`), so TinyLlama keeps its kernels. This raises the
MatMul limits of the decomposed attention to a 32768-token capacity
without an attention kernel; `udonblas-arena-sgemm-kernel` checks both
against a double-precision product and bit for bit against the large
kernel where both apply.

The general ONNX MNIST path follows the same boundary: arena convolution and
pooling are private backends of `udondnnConvolutionForward` and
`udondnnPoolingForward`, while coordinate-aware broadcast Add remains an
UdonATen backend. These kernels only expand physical texture capacity; they do
not define alternate public signatures.
# ONNX Runtime contrib operators

The LFM2 decoder export (ONNX Runtime GenAI, `com.microsoft` opset 1 and
the ORT-registered default-domain `SimplifiedLayerNormalization`) uses ONNX
Runtime contrib operators. Each one is first rewritten by an ONNX-dialect
pass into operators UdonCL already lowers, so it keeps the owner of those
operators and adds no public API. Only an operator with no such rewrite gets
an UdonONNXOperators kernel of its own. The contracts are those of
onnxruntime 1.23.2 (`core/graph/contrib_ops/contrib_defs.cc`,
`bert_defs.cc`, `quantization_defs.cc`).

- `SimplifiedLayerNormalization(X, scale)` over the last axis (stash_type
  1) is PyTorch's `rms_norm(X, [n], scale, epsilon)`, which ATen owns
  (`aten/src/ATen/native/layer_norm.cpp`, fused CUDA kernel in
  `layer_norm_kernel.cu`). `udoncl-canonicalize-onnx-library-patterns`
  rewrites it into the UdonATen `RmsNorm` library operation with the
  epsilon attribute as its scalar operand; the per-head Q/K norm is the
  same operation on a `[..., heads, head_size]` view.
  `SkipSimplifiedLayerNormalization(input, skip, gamma)` without bias
  becomes `RmsNorm(Add(input, skip), gamma)`, the sum ONNX Runtime forms
  first even when input and skip are one value (`RMSNorm(2x)`, the LFM2
  final norm); its optional sum output is that Add.
- ONNX `Split` (ATen `split_with_sizes`, a view) is one unit-step `Slice`
  per result (`udoncl-decompose-onnx-split`); the Slices stay
  UdonONNXOperators re-indexing nodes and fuse into their readers.
- A depthwise 1-D `Conv` (group = channels, one input channel per group,
  no pads, unit strides and dilations, constant weight; the LFM2 short
  convolution) is `sum_k Slice(X, k) * W[:, 0, k]` in ascending k
  (`udoncl-decompose-onnx-depthwise-conv`). Its products and sums are the
  UdonATen pointwise operators and fuse into one synthesized kernel; no
  UdonDNN convolution backend is used or added.
- `com.microsoft::RotaryEmbedding` (non-interleaved, full head) is the
  rotate-half form of a Hugging Face Llama export,
  `x * concat(cos, cos) + concat(-x2, x1) * concat(sin, sin)` with cos and
  sin the ONNX `Gather` of the cache rows of the position ids
  (`udoncl-decompose-onnx-rotary-embedding`). ONNX Runtime's
  `RunRotaryEmbedding` forms the same two products and one sum per element.
  The rows are gathered once per cache and position ids for all layers.
  Gather keeps its UdonONNXOperators lowering, the rest the pointwise and
  re-indexing owners of the TinyLlama rotary.
- `com.microsoft::GroupQueryAttention` has no cuDNN/ATen counterpart of its
  own: PyTorch spells grouped-query attention as `repeat_kv` and
  `scaled_dot_product_attention` (ATen math attention = matmul, softmax,
  matmul when no fused backend applies). For one new position, no rotary,
  window, softcap or bias, `udoncl-decompose-onnx-group-query-attention`
  rewrites it into `Concat(past, new)` presents, the Unsqueeze/Expand/
  Reshape head repetition of a Llama export, `MatMul(Q, K^T * scale)`,
  `Softmax` and `MatMul(P, V)`: UdonBLAS SGEMM, the UdonDNN softmax and
  UdonONNXOperators re-indexing, as TinyLlama's attention. Its `seqlens_k`
  and `total_sequence_length` must be exactly `Cast(ReduceSum(mask, 1) -
  1)` and `Cast(mask.shape[1])` of one graph-input mask whose extent is the
  past extent + 1. **Contract:** the Host binds an all-ones mask of
  past + 1 positions (as the TinyLlama Hosts do), so the attention reads
  every position of `Concat(past, new)`; the mask values are never read.
  With `DIMENSION_ALIASES total_sequence_length=past_sequence_length+1` the
  presents are in-place Concats of their pasts.
- `com.microsoft::GatherBlockQuantized` (the 4-bit embedding) has no ONNX
  rewrite and gets an UdonONNXOperators kernel. Ownership check: PyTorch
  has no CUDA quantized-embedding kernel; ATen's `quantized::embedding_4bit`
  and `embedding_bag_4bit_rowwise_offsets` are CPU (FBGEMM) operators, and
  TorchAO's int4 weight-only embedding (`IntxWeightOnlyConfig`,
  `torchao/quantization/quant_api.py`) dequantizes and calls ATen
  `embedding` (`index_select`). The operator of the graph is therefore the
  ONNX Runtime contrib contract (`quantization_defs.cc`,
  `gather_block_quantized.cc`: 4-bit values two per uint8, low nibble
  first, `(q - zero point) * scale` per block of the quantize axis), owned
  like `MatMulNBits` by UdonONNXOperators. A rewrite into supported
  operators is not possible: a dequantized f32 table (the UdonATen
  embedding path) is 512 MiB for LFM2, twice the 256 MiB a static tensor
  may hold, and gathering the packed words needs integer shifts and masks
  that the f32 Device operators do not have (raw words through an f32
  Gather are not bit safe). `udononnx_gather_block_quantized_q4` is a
  private kernel of that contract (gather_axis 0, quantize_axis 1, block
  32, explicit packed zero points, INT64 indices, limits in
  `include/udoncl/onnx_device_limits.h`); it adds no public API, and an
  out-of-range index gives zeros instead of an ONNX Runtime error.

# ArgMax

`ArgMax` is owned by ATen native reduction, not cuBLAS, cuDNN, or TorchAO.
UdonATen follows PyTorch's CUDA `argmax_kernel_cuda` comparison semantics from
`aten/src/ATen/native/cuda/ReduceArgMaxKernel.cu` and
`aten/src/ATen/native/SharedReduceOps.h`: NaN wins over non-NaN and ties select
the lowest index.  The Udon backend may separately request rejection of any
non-finite input for conversation-result validation; that policy does not alter
the public ATen-compatible operation.

# Normal sampling

`normal_` is owned by ATen, not cuBLAS, cuDNN, or TorchAO: PyTorch's CUDA
`normal_kernel` (`aten/src/ATen/native/cuda/DistributionTemplates.h`) calls
the curand device API itself rather than a curand host generator, so there is
no library interface to mirror and UdonATen follows the ATen operator
`normal_(mean, std, generator)`. The kernel `udonaten_normal`
(`libraries/udonaten/device/normal.cl`) reproduces its float path:

- Thread `idx` of `threads` (256 per block times the grid) runs
  `curand_init(seed, idx, offset)`. Its `k`-th grid-stride pass draws
  `curand_normal4`, and component `ii` lands on element
  `k * 4 * threads + ii * threads + idx`.
- `curand_normal4` is Box-Muller over one Philox4x32-10 block, with curand's
  uniform scales. Components 0 and 1 are `s*sin(v)` and `s*cos(v)` of words 0
  and 1; components 2 and 3 are the same of words 2 and 3. The result is
  `rand * std + mean` (`transformation::normal`).
- The seed is the Philox key. The subsequence `idx` fills counter words 2 and
  3, and `offset / 4` fills words 0 and 1. PyTorch advances the generator
  offset by `((numel - 1) / (threads * 4) + 1) * 4` per call, so the offset
  stays a multiple of four.

The kernel computes one element per fragment, and a fragment past `numel`
copies its word of a `previous` buffer, because a Device pass writes every word
of its output. Device code has no 64-bit integers, so the kernel computes the
high word of the Philox multiply from 16-bit limbs and the counter carries from
bit operations.

PyTorch caps the grid at the resident blocks of the GPU it runs on, so its
values depend on that GPU once `numel` exceeds the cap. Below the cap,
`threads` is `numel` rounded up to 256 and the values do not depend on the
GPU. The Native Device tests in `tests/native/opencl/PackedWordTexelTest.cpp`
compare the emitted shader with Random123 known answers, PyTorch's
`TestPhiloxDeterministic` reference, and `torch.randn(10, device="cuda")` with
seed 0. They check capped grids, counter carries, coverage beyond the logical
output and the distribution of 262,144 samples. The `double` path
(`curand_normal2_double`) is not implemented.

The public call is `udonatenNormal_(handle, self_descriptor, self, mean, std,
generator)`. `udonatenGenerator_t` is the state of `at::CUDAGeneratorImpl`:
`seed` and `philox_offset_per_thread`. The call chooses `threads` as `numel`
rounded up to 256, so it leaves out PyTorch's resident-block cap. It draws into
a temporary buffer, copies it into `self`, and advances the offset by
`counter_offset`. `opencl-aot-runtime` checks PyTorch's values and the
advanced offset.

The kernel is UdonCL Device library kernel 254. The Host dispatches it with
`__vrc_enqueue_udonaten_normal_device_args(queue, previous, output, numel,
threads, seed_lo, seed_hi, offset_lo, offset_hi, mean, std, ...)`. The kernel
runs over one 16384-word row, so `numel` and `threads` are at most 16384. The
offset must be a multiple of four, `std` must not be negative, and `output`
must not alias `previous`. `PackedWordTexelTest.NormalPreservesTheTailAndMatchesPhilox`
runs both texture formats and checks the copied words past `numel`.

# Device-resident model I/O and Host transfers

Binding a model input or output to Device storage is owned by ONNX Runtime
`IOBinding` (`include/onnxruntime/core/session/onnxruntime_cxx_api.h`,
`Ort::IoBinding::BindInput` / `BindOutput` / `SynchronizeOutputs`): a bound
tensor stays on the execution provider's device across `Run`, and nothing is
copied to the CPU unless the caller asks for it. The UdonONNX counterpart is
the session binding (`udononnxBindInput`, `udononnxBindOutput`); every bound
tensor is a borrowed `cl_mem`. There is no UdonONNX read, write or
feedback facade and no `Ext` entry point: moving bytes between bound tensors,
or between the Device and the Host, is owned by OpenCL 1.2 and uses its
signatures and ordering rules unchanged.

- Output-to-input feedback is `clEnqueueCopyBuffer` between two bound
  buffers (the TinyLlama Conversation and Chat Hosts copy the Device ArgMax
  of the logits into `input_ids`). It is one Device Blit and never reaches
  the Host. A key/value cache needs no copy: its past input and present
  output share one buffer ([In-place Concat](#in-place-concat)).
- Host-known input updates are `clEnqueueWriteBuffer` / `clEnqueueFillBuffer`
  on the resolved range; small word-aligned ones are Device patches issued
  inside the current Udon event.
- Readback is explicit: `clEnqueueReadBuffer`. With `blocking_read = CL_FALSE`
  and an event the command is submitted at its position in the in-order queue
  and the Host continues; the destination is defined once the event is
  complete (`clWaitForEvents`, or any later transfer, which drains it). This
  is the OpenCL contract, so a Host decides how many steps a value may lag.

## The UdonONNX session API

The public UdonONNX API (`libraries/udononnxruntime/include/udononnxruntime.h`)
mirrors the ONNX Runtime C API **1.32** (`OrtApi`,
`include/onnxruntime/core/session/onnxruntime_c_api.h`, ORT_API_VERSION 32)
after the `Ort` -> `udononnx` substitution. The release is pinned from the
PyPI release index (onnxruntime 1.32.0, the current stable release on
2026-11-24); the signatures come from the OrtApi reference on
onnxruntime.ai, because github.com/microsoft/onnxruntime was not reachable
from the build machine. `tests/infrastructure/runtime/udononnx_api_conformance.c` pins each
signature to the ORT declaration it mirrors.

| UdonONNX | ONNX Runtime C API |
|---|---|
| `udononnxCreateSession(context, queue, model, &session)` | `CreateSession(env, model_path, options, &session)` |
| `udononnxBindInput(session, name, memory, rank, dims, buffer_dims)` | `CreateIoBinding` + `CreateTensorWithDataAsOrtValue` + `BindInput(binding, name, value)` |
| `udononnxBindOutput(...)` | `CreateIoBinding` + `CreateTensorWithDataAsOrtValue` + `BindOutput(binding, name, value)` |
| `udononnxRun(session)` | `RunWithBinding(session, run_options, binding)` |
| `udononnxReleaseSession(session)` | `ReleaseSession(session)` |

Deviations, each forced by the Udon target or stated by a test:

- The model is compiled into the Host (its weights are Unity Textures), so
  there is no environment or session options, and `model` is not a path but
  the name the build gives the model: `udoncl_add_onnx_host_library(<target>
  MODEL <name> <model.onnx>)`, or the target name for `MODEL <model.onnx>`.
  The name to model mapping lives only in the build. A name the Host has no
  model of is `UDONONNX_STATUS_INVALID_VALUE`. CreateSession takes the OpenCL
  context and in-order queue the session runs on; it allocates the Device
  buffers the session owns and enqueues nothing (no marker, no event).
- Built for Udon, the model name is a compile-time constant
  (`vrc-resolve-onnx-model-names` folds it to the model's index;
  `udononnxCreateSessionAt` is the private indexed create); another
  argument, or a name the Host has no model of, is a compile error that lists
  the Host's model names.
- One live session per model: a second CreateSession of a model before
  ReleaseSession is `UDONONNX_STATUS_INVALID_STATE`; CreateSession after
  ReleaseSession is allowed.
- A Host of several models links their ONNX Hosts into one
  (`vrc-link-onnx-hosts`); built for Udon, the session of each model is kept
  in a variable of its own, since the compiler resolves the model of every
  bind, run and release from the variable the session is loaded from
  (`vrc-resolve-onnx-tensor-names`).
- The session owns its binding; there is no `OrtIoBinding` object.
- A bound tensor is a `cl_mem` with a rank and dimensions instead of an
  `OrtValue`; the element type is the model's. A static dimension must be the
  model's (`UDONONNX_STATUS_INVALID_VALUE` otherwise). A dimension the build
  bounds (`DIMENSION_BOUNDS`; at most one per tensor) takes any extent from 0
  to its bound, beyond it `UDONONNX_STATUS_INVALID_VALUE`; Bind copies the
  dimensions as ORT copies an `OrtValue`'s shape, so a Host binds every such
  tensor again when its extent changes. Run derives each bounded dimension
  from the first binding of a tensor that has it and returns
  `UDONONNX_STATUS_INVALID_VALUE` when another binding disagrees (a present
  that is not past + 1), as `RunWithBinding` fails on a preallocated output
  of the wrong shape.
- `buffer_dims` is the layout of the buffer, as the shape of the max-length
  `OrtValue` that ONNX Runtime's shared-buffer decoding allocates and binds
  ([In-place Concat](#in-place-concat)), while `dims` is the logical extent
  ORT passes separately. NULL is `dims`. It is never smaller than `dims`
  (`UDONONNX_STATUS_INVALID_VALUE`) and may be larger only on the dynamic
  axis, whose pitch it is, up to the largest extent of that dimension on any
  graph input or output. The tensor is the leading block of the buffer:
  after a run that writes the tensor, every element of the buffer outside
  that block is undefined. A larger static axis or pitch is
  `UDONONNX_STATUS_NOT_SUPPORTED`.
- Built for Udon, every tensor name is a compile-time constant
  (`vrc-resolve-onnx-tensor-names` folds it to the graph index;
  `udononnxBindInputAt`/`udononnxBindOutputAt` are the private indexed
  binds; they, `udononnxRunAt` and `udononnxReleaseSessionAt` also take
  the model of the session, so each reaches its model's generated code
  directly), every graph input and output of a Host that calls udononnxRun is
  bound, each to exactly one Device buffer of sufficient capacity and, for a
  UDONCL_PUBLIC variable, of the tensor's element type, a constant extent of
  a bounded dimension is within its bound, and two tensors share a buffer
  only as an in-place Concat pair ([In-place Concat](#in-place-concat))
  (`vrc-verify-onnx-session-bindings`). These are compile errors.
- Every call returns a `udononnxStatus_t` instead of an `OrtStatus*`;
  ReleaseSession returns the status of releasing the session's buffers (ORT's
  returns void).
- udononnxRun returns once the run is enqueued on the session's in-order
  queue, with no Device wait, as `RunWithBinding` does with
  `disable_synchronize_execution_providers`: every later command on that
  queue (a read of an output, a write of an input) observes the run.
  `UDONONNX_STATUS_MISSING_BINDING` while a tensor is unbound,
  `UDONONNX_STATUS_NOT_INITIALIZED` before CreateSession.
- A graph the Device cannot run (the Host fallback) is
  `UDONONNX_STATUS_NOT_SUPPORTED` through the session API.

The generated binding keeps the `cl_mem` of each graph input and output, and
the extent and pitch of its dynamic axis, in memory cells
(`udononnxGeneratedBindMemory`), which the generated run reads
(`udononnxGeneratedRun`), so the static Device resource analysis follows each
bound buffer from its UDONCL_PUBLIC variable into the run. The model
registry and the generated dispatchers (`udononnxruntime_internal.h`) are
installed next to the runtime sources and are not public API.

## Bounded dimensions

`udoncl_add_onnx_host_library` either fixes or bounds each symbolic
dimension of the model; a dimension that is neither is a compile error.

- `DIMENSIONS name=value` fixes the dimension: the model is compiled with
  static shapes.
- `DIMENSION_BOUNDS name=max` keeps the dimension dynamic, with any extent
  from 0 to `max`. Each axis that depends on it has the extent `name + c`
  (for example `past_sequence_length + 1` on a present), a tensor has at
  most one such axis, and every Host buffer of the tensor is planned at its
  largest extent.
- `DIMENSION_ALIASES name=other+N` names the dimension as the fixed or
  bounded dimension `other` plus N. A decoder exported with a separate
  `total_sequence_length` on its attention mask and presents (the
  GroupQueryAttention export of ONNX Runtime GenAI) takes
  `total_sequence_length=past_sequence_length+1`, which is what ORT's
  shared-buffer decoding binds; the presents then are in-place Concat
  extents of their pasts.

This follows ONNX Runtime's symbolic dimensions: the ONNX graph names a
dimension (`past_sequence_length`), and `onnxruntime/tools/symbolic_shape_infer.py`
evaluates shapes such as `past_sequence_length + 1` symbolically. UdonCL does
the same at compile time (`udoncl-infer-onnx-shapes` with the
`ONNXDimensionExprs` analysis). `udoncl-bound-onnx-shape-operands` then
rewrites shape operands into forms that hold at every extent and replaces
data computed from constants and shapes alone (the causal mask of a Hugging
Face decoder) by a bounded prefix of its value at the bound. An operator that
cannot run at a run-time extent is a compile error that names the operator,
the axis and the dimension.

No operator changes owner. Library kernels whose contract already takes a
count run with the run-time extent: MatMul runs the arena strided-batched
SGEMM with run-time m, n or k (the public `udonblasSgemmStridedBatched`
contract is unchanged), and Cast, Equal and Where run their
UdonONNXOperators kernels with the run-time element count. Per-element,
re-indexing and Softmax nodes with a dynamic axis run as synthesized kernels
([Synthesized Device kernels](#synthesized-device-kernels)) that take the
extents and the pitches of the bound buffers as scalars. Loads and arithmetic
scale with the extent; a draw still covers the tensor at its bound.

The session rules are the ones above: Bind takes a dynamic extent within the
bound and a pitch on the dynamic axis (`buffer_dims`), and Run derives each
dimension and returns `UDONONNX_STATUS_INVALID_VALUE` when two bindings
disagree. A Host restarts a sequence by binding a smaller extent again;
nothing is cleared.

## In-place Concat

A graph output that is `Concat(input, x, ...)` along the axis of a bounded
dimension, whose first operand is a graph input with the same element type
and the same extents on every other axis, forms an in-place Concat pair with
that input. Its rows (the words after the axis) must be a multiple of four
words, so a row is whole texels in every Device texel format. The ONNX
binding metadata and the manifest `onnx_binding` list the pairs as
`in_place_concats` (`{input, output, axis}`).

Ownership: Concat stays the ONNX operator (ATen `cat`) with its
UdonONNXOperators kernels. Writing only the remaining operands when the first
operand shares the output's buffer is an ONNX Host lowering decision under
ONNX Runtime `IOBinding` buffer sharing, so no public UdonATen,
UdonONNXOperators, UdonBLAS or UdonDNN API changes and no `Ext` entry point
is added.

- Sharing (`vrc-verify-onnx-session-bindings`, compile time): the two tensors
  of a pair may be bound to one buffer, which must be `CL_MEM_READ_WRITE`;
  constant `buffer_dims` of the two must be equal, so the input is the
  leading block of the output's layout. Any other sharing of a buffer is a
  compile error that names every tensor on it, except for tensors without
  elements, which share nothing (the TinyLlama prefill Host binds its 44
  empty pasts to one buffer).
- Run: when the session bound both to one buffer with the same pitch, the
  run dispatches a partial-output kernel that writes the remaining operands
  at the rows after the input's extent along the axis and discards every
  other texel, so the input's rows keep their contents
  ([udon-vrchat-shader-constraints.md](udon-vrchat-shader-constraints.md)).
  Otherwise it runs the whole Concat. One buffer bound with two different
  pitches is `UDONONNX_STATUS_INVALID_VALUE`: the input is then not the
  leading block of the output. Built for Udon, every buffer resolves to one
  allocation, so `vrc-resolve-static-kernel-bindings` folds the choice and
  only one of the two dispatches remains.
- Rows of the buffer outside the output's leading block are undefined after
  the run, as for any tensor. A Host restarts by binding a smaller past;
  multi-turn keeps growing it.

The ONNX Runtime counterpart is the past/present buffer sharing of its
decoder tooling (onnxruntime 1.23.2,
`onnxruntime/transformers/models/llama/llama_inputs.py`, lines 278-347):
`enable_past_present_share_buffer` allocates each past as
`[batch, heads, max_sequence_length, head]` with the real past rows in its
leading block, and `add_io_bindings_as_ortvalues` binds that one OrtValue as
both the `past_key_values.*` input and the `present.*` output. ORT does this
only for its attention contrib ops (GroupQueryAttention with
`past_present_share_buffer`), which receive the real length as a separate
input; UdonONNX does it for a plain ONNX Concat. UdonONNX `buffer_dims` is
the shape of ORT's shared max-length OrtValue, and `dims` is the logical
extent ORT passes separately.

# Synthesized Device kernels

A Device kernel that the compiler synthesizes, for example by fusing a chain
of pointwise operators into one gather kernel, is a private mechanism of the
UdonCL Device backend. It is not a public UdonBLAS, UdonDNN, UdonATen, or
UdonONNXOperators API, and it is not an `udondnnExt*` or `udonblasExt*`
extension: it has no C entry point, no header, and no stable name or kernel
id. The compiler assigns its id per build and dispatches it through the
generated kernel channel described in
`docs/architecture/refactor-baseline-and-mlir-pipeline.md`.

Every operator keeps the public owner listed above. A synthesized kernel is
only an execution detail of that owner's operators: it may replace a sequence
of their library dispatches only if its output words are bit-identical to the
unfused library kernels, including signed zeros and overflowed
intermediates. `synthesized-gather-execution` checks this for the hand-written
rotary kernel against the UdonDNN OpTensor dispatches it replaces. A fusion
that cannot meet that bar must stay unfused; changing an operator's numerical
contract remains a change to its owning library.

ONNX Host planning fuses trees of Add, Mul, Relu, Sigmoid, Tanh, Cos, Sin and
Neg nodes and of the re-indexing nodes Slice, Concat, Expand, Transpose and
the metadata aliases into such kernels. The owners do not change: Add, Mul and
the activations stay UdonATen operators executed by the UdonDNN OpTensor and
activation contracts, and the others stay UdonONNXOperators. The synthesized
kernel repeats their library formulas with alpha 1 and beta 0. The Native
`OnnxTest.FusionGatedProduct`, `FusionKeyExpandReshapeTransposeScale`,
`FusionRotarySliceConcatScale`, and `FusionTrigActivationMix` cases compare
the generated kernels against CPU ONNX Runtime, including special values.
The `finalize-onnx-host-device-fusion.mlir` pass test checks fusion and
padding in the finalized IR.

A Softmax may be the root of such a kernel and stays the UdonDNN
`udondnnSoftmaxForward` operator (cuDNN `CUDNN_SOFTMAX_ACCURATE`, channel
mode, alpha 1, beta 0): the kernel repeats the formula of its private
`udondnn_arena_softmax_forward` backend in the same order and evaluates the
fused pointwise operand where that backend loads its input. This is not a
masked-softmax API; an additive mask is an ordinary Add read only by the
Softmax. `OnnxTest.FusionMaskedSoftmaxSinglePass` checks the generated
kernel against CPU ONNX Runtime.

A long Softmax row runs in two passes instead (`deviceSoftmaxSchedule`,
chosen by the split-K cost model when it saves more than a tenth): a
statistics kernel writes the maximum and the sum of `exp(sample - maximum)`
of each chunk of each row to the operator scratch, and an elementwise kernel
takes the largest chunk maximum M, the ascending sum of
`chunk sum * exp(chunk maximum - M)`, and `exp(own sample - M) / sum`. The
maximum is the backend's; the sum is regrouped, so this path is not bit
identical to the backend. It is still the cuDNN accurate algorithm (the
maximum is subtracted before every exponential), and the cuDNN contract
fixes no summation order. A Softmax outside every group with such a
schedule runs the same two kernels with its input as the only leaf.
`OnnxTest.FusionMaskedSoftmaxTwoPasses` compares the 32 × 512 masked Softmax
with CPU ONNX Runtime and checks that the Native sync and async results are
bit-identical for the same inputs.
