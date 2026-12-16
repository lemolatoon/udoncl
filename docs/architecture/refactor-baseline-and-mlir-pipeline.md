# Refactor Baseline and MLIR Pipeline

Date: 2026-11-17

This document records the current codebase structure, the actual MLIR
transformation paths, the tests that protect them, and a staged boundary for a
large refactor. It describes the repository as it exists today. It is not a
replacement for the feature plans in the repository.

## Executive summary

The intended production architecture is:

```text
C host / OpenCL device / ONNX model
             |
             v
       MLIR-based compiler
             |
      +------+------+
      |             |
      v             v
 Udon Assembly   fragment shaders
      |             |
      +------+------+
             v
   versioned Unity artifact
             |
             v
 generated U# binding and prefab
```

The main technical pieces exist, but their ownership is not yet clean:

1. `tools/vrccl/vrccl.cpp` is both the CLI and the effective pipeline
   specification. Several important transformations are ordinary helper
   functions rather than registered MLIR passes.
2. The C++ ONNX-dialect path and the Python execution-plan path coexist. They
   overlap in host/session generation, static resources, artifact creation,
   and Unity integration.
3. Static device resource lowering is already well decomposed into small
   passes, but the order and cross-pass attributes are mostly stringly typed.
4. `FinalizeONNXHost.cpp`, `LowerScalar.cpp`, and
   `PropagateDeviceResourceProvenance.cpp` each contain multiple internal
   subsystems.
5. The CMake facade, artifact schema, generated binding ABI, and Unity importer
   each duplicate part of the compiler's domain model.
6. UdonDNN currently packages UdonATen device kernels even though UdonATen
   depends on UdonDNN at the public API level.

The safest first refactor is therefore not a rewrite. First freeze the stage
contracts with characterization tests, extract named pipeline builders from
`vrccl.cpp`, and split test orchestration. Then repair library ownership and
artifact authority one boundary at a time.

## Repository structure and current ownership

### Compiler dialects and transformations

```text
include/VRC/Dialect/                 TableGen dialect/op/type declarations
lib/Dialect/                         dialect implementations
include/VRC/Conversion/Passes.td     public pass names and options
lib/Conversion/LLVMToHighLevel/      LLVM recovery
lib/Conversion/BoundaryFrontend/     C/OpenCL boundary recovery and linking
lib/Conversion/ONNXToUdonHost/       ONNX dialect lowering and host generation
lib/Conversion/HighLevelToVRCGPU/    device lowering
lib/Conversion/HighLevelToUdonHL/    generic host lowering
lib/Conversion/VRCToUdonHL/          resource, async, and runtime lowering
lib/Conversion/HostStoragePipeline/  final storage pipeline
lib/Conversion/UdonHLToUdonAsm/      Udon Assembly IR lowering
lib/Analysis/                        liveness and host storage allocation
lib/Target/HLSL/                     HLSL/ShaderLab emission
lib/Target/UdonAssembly/             textual Udon Assembly emission
lib/ABI/Manifest/                    artifact ABI and generated U# binding
```

`tools/vrc-opt/vrc-opt.cpp` registers the standard and project dialects,
passes, and pipelines. `tools/vrccl/vrccl.cpp` (`udonclc`) additionally owns
input-mode selection, pass ordering, linking, semantic helper calls, artifact
planning, and file emission.

### Runtime and CUDA-shaped libraries

```text
UdonCL
├── compiler and artifact production
├── DeviceMemory/OpenCLAOT runtime
└── native fragment/OpenCL test runtimes

UdonBLAS ───────────────> UdonCL
UdonDNN  ───────────────> UdonCL
UdonATen ───────────────> UdonDNN ──> UdonCL
UdonONNXOperators ──────> UdonCL
UdonONNXRuntime ────────> UdonCL
UdonTokenizers ─────────> UdonCL
```

The intended public direction is clear, but two implementation details violate
it:

- `cmake/UdonDNNConfig.cmake` packages both `libraries/udondnn/device` and
  `libraries/udonaten/device`. UdonATen needs a real device target of its own.
- ONNXOperators and ONNXRuntime privately rebuild or embed parts of the
  OpenCLAOT/DeviceMemory runtime. Runtime composition should become explicit.

Public UdonBLAS/UdonDNN signatures remain outside this refactor boundary. Their
CUDA compatibility contract must be preserved while internal ownership is
repaired.

### Build and packaging

`cmake/UdonCLConfig.cmake` currently owns all of the following:

- public source-library APIs;
- target graph traversal through custom `UDONCL_*` properties;
- host/device compilation and linking;
- ONNX host generation;
- host storage capacity planning;
- Unity artifact generation and validation.

Runtime roles are partly recognized by source basenames such as `OpenCLAOT.c`
and `DeviceMemory.c`. Those filenames currently act as an undocumented ABI.
The replacement should use explicit module roles while keeping the public CMake
functions as compatibility wrappers during migration.

### Unity package

`unity/Packages/com.lemolatoon.udoncl/Editor/UdonclArtifactImporter.cs` owns
generic import infrastructure and application-specific construction in one
file:

- transaction and cleanup;
- manifest interpretation;
- Udon program assembly;
- shader, material, texture, and render-texture creation;
- generated U# source installation and compilation;
- generic runtime prefab binding;
- MNIST, TinyLlama, BLAS, DNN, and ATen demo construction;
- TinyLlama chat UI.

The target decomposition is:

```text
manifest parser/validator
  -> import plan
  -> transactional resource handlers
  -> binding installer
  -> generic prefab assembler
  -> sample-owned recipes and UI
```

### Two ONNX architectures currently coexist

The intended path is:

```text
ONNX protobuf
  -> ONNX dialect
  -> C++ MLIR passes
  -> generic provider calls and C/OpenCL-style host
  -> normal UdonCL pipeline
  -> compiler-generated artifact and U# binding
```

The legacy path is still installed and tested:

```text
ONNX protobuf
  -> runtime/onnx Python planner
  -> execution-plan JSON and provider-specific materialization
  -> UdonOnnxModelAsset/UdonOnnxRuntimeBehaviour
```

The legacy implementation is mainly in:

- `runtime/onnx/udon_onnx.py`
- `runtime/onnx/udon_pages.py`
- `runtime/onnx/udon_weights.py`
- `unity/Packages/com.lemolatoon.udoncl/Runtime/UdonOnnxModelAsset.cs`
- `unity/Packages/com.lemolatoon.udoncl/Runtime/UdonOnnxRuntimeBehaviour.cs`

It must not be removed until MNIST and real TinyLlama pass their U# numerical
tests through the C++ ONNX-dialect/generated-binding path.

## Actual MLIR transformation paths

### 1. C and OpenCL source to LLVM dialect

`cmake/UdonCLConfig.cmake` compiles host and device sources separately.

```text
Host C:
  clang -target spir-unknown-unknown -x c -std=c11 -O1 -fno-inline

Device OpenCL C:
  clang -target spir-unknown-unknown -x cl -cl-std=CL1.2 -O0
```

The modules are linked by role before `udonclc` imports LLVM IR into MLIR.

The registered C boundary recovery pipeline in
`lib/Conversion/BoundaryFrontend/BoundaryFrontend.cpp` is:

```text
mem2reg
-> vrc-raise-llvm-boundary-device
-> vrc-raise-llvm-memory (raw fallback allowed)
-> vrc-raise-llvm-raw-memory
-> vrc-raise-llvm-to-scalar
-> canonicalize
-> vrc-link-c-boundary
```

The separately registered high-level recovery pipeline also lifts CFG to SCF:

```text
mem2reg
-> RaiseLLVMMemory
-> RaiseLLVMRawMemory
-> RaiseLLVMToScalar
-> LiftControlFlowToSCF
```

The Unity host path in `vrccl.cpp` reconstructs a similar sequence manually
and adds SROA, export/calling-convention normalization, optional OpenCLAOT
intrinsic lowering, and export restoration. This duplication is the first
pipeline extraction target.

### 2. ONNX protobuf to provider calls

`scripts/compile_onnx_mlir.py` currently owns the complete pass order:

```text
repo-private udoncl-onnx-frontend
  ONNX protobuf -> ONNX dialect
  udoncl-type-onnx-contrib-results
  udoncl-specialize-onnx-inputs
  udoncl-upgrade-onnx-resize
  udoncl-check-onnx-reshape-shape-operands
  udoncl-infer-onnx-shapes
  udoncl-raise-arith-constants-to-onnx
  shape-inference
  udoncl-normalize-onnx-gather-indices
  simplify-shape-related-ops-onnx
  constprop-onnx
  udoncl-simplify-onnx-shapes-to-fixed-point
  standard-func-return
  canonicalize

  udoncl-canonicalize-onnx-library-patterns
  udoncl-infer-onnx-shapes
  udoncl-decompose-onnx-split
  udoncl-decompose-onnx-depthwise-conv
  udoncl-decompose-onnx-conv-bias
  udoncl-decompose-onnx-gemm
  udoncl-fold-onnx-reduce-mean-axes
  udoncl-decompose-onnx-rotary-embedding
  udoncl-decompose-onnx-group-query-attention
  udoncl-infer-onnx-shapes
  udoncl-split-onnx-oversized-batched-products
  udoncl-bound-onnx-shape-operands
  udoncl-simplify-onnx-empty-concat
  udoncl-simplify-onnx-views
  udoncl-fold-onnx-repeated-matmul-operand
  udoncl-materialize-onnx-constants
  udoncl-merge-onnx-sibling-matmulnbits
  udoncl-externalize-onnx-initializers
  udoncl-externalize-onnx-graph-constants
  udoncl-deduplicate-onnx-static-tensors
  udoncl-lower-onnx-to-host
  udoncl-validate-onnx-host-graph
  udoncl-plan-onnx-host-graph
  udoncl-materialize-onnx-host-globals
  udoncl-materialize-onnx-host-model-registry
  udoncl-attach-onnx-host-metadata
  udoncl-finalize-onnx-host
  udoncl-cleanup-onnx-host-source
  canonicalize
  udoncl-emit-onnx-host-metadata
  emit-bytecode
```

ONNX-MLIR is an external SDK dependency. Its installed headers and libraries
provide protobuf import, the ONNX dialect, and selected upstream passes to the
repository-built private frontend. The SDK installs no compiler tool and
contains no UdonCL-specific source. Dimension bindings and result-type repair
remain typed repo-owned passes before upstream shape inference, so ordinary
UdonCL pass changes do not rebuild the external SDK.

Python orchestrates tools; the semantic lowering is C++. However, keeping the
pass order only in Python makes it an implicit compiler contract. This order
should become a named C++ pipeline that both the script and tools call.

`ONNXToUdonHostCore.cpp` converts ONNX operations to private provider
declarations and ordinary `func.call` operations.

Before, from `tests/frontend/onnx_to_udon_host.mlir`:

```mlir
%sum = "onnx.Add"(%left, %right)
  : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
"onnx.Return"(%sum) : (tensor<1x4xf32>) -> ()
```

After, schematically:

```mlir
func.func private @__udon_onnx_add_0(...)
  attributes {
    udon.onnx.provider = "udonatenAdd",
    udon.onnx.operation = "Add"
  }

%sum = func.call @__udon_onnx_add_0(%left, %right) : (...) -> ...
func.return %sum : ...
```

Current ownership mapping includes:

| ONNX operation | Provider |
|---|---|
| Add/Mul/Sub/Relu/Sigmoid/Tanh | UdonATen |
| Conv/AveragePool/Softmax | UdonDNN |
| Gemm/MatMul | UdonBLAS |
| Microsoft MatMulNBits | UdonONNXOperators |
| custom RmsNorm | UdonATen |
| other supported ONNX operations | UdonONNXOperators |

`ExternalizeONNXInitializers.cpp` replaces dense constant payloads with private
static tensor symbols and `udoncl.static_tensors` metadata. The bytes are placed
in the artifact's static-tensor store.

A symbolic model dimension is fixed (`DIMENSIONS`) or bounded
(`DIMENSION_BOUNDS`). `udoncl-specialize-onnx-inputs` substitutes the fixed
ones, keeps a bounded one dynamic with its extent expression
(`udoncl.dim_exprs`, `{axis, symbol, offset}`) on each input axis, and lists
the bounds in `udoncl.dimension_bounds`. With bounds present,
`udoncl-infer-onnx-shapes` evaluates extents and shape values with the
`ONNXDimensionExprs` analysis (`symbol + offset` or a constant), and
`udoncl-bound-onnx-shape-operands` rewrites shape operands into extent-free
forms and turns data computed from constants and shapes alone (a causal
mask) into an `onnx.Custom "UdonclBoundedPrefix"` of its value at the bound.
The view simplifications and the repeated-operand fold only rewrite what
holds for every extent.

ONNX Runtime contrib operators (the LFM2 decoder) are rewritten before the
bounded analysis, once `udoncl-infer-onnx-shapes` has ranked them:
`udoncl-type-onnx-contrib-results` first gives GatherBlockQuantized results
their float type, `udoncl-canonicalize-onnx-library-patterns` turns
(Skip)SimplifiedLayerNormalization into RmsNorm, and the
`udoncl-decompose-onnx-*` passes turn Split, depthwise 1-D Conv,
RotaryEmbedding and one-position GroupQueryAttention into operators the
Host lowers (docs/architecture/operator-ownership.md, "ONNX Runtime contrib
operators"). `DIMENSION_ALIASES` (`dimension-aliases` of
`udoncl-specialize-onnx-inputs`) ties a decoder's total_sequence_length to
past_sequence_length + 1. `udoncl-lower-onnx-to-host` records the extent
expression of every result with a dynamic axis, and the Host graph plans
such a tensor at its largest extent.

### 3. Provider graph to executable host

`FinalizeONNXHost.cpp` currently performs all of these in one pass:

- graph reading and validation;
- static shape and ABI validation;
- tensor lifetime and layout planning;
- OpenCL context, queue, model, and session lifecycle generation;
- public input/output and static buffer generation;
- BLAS/DNN/ATen/ONNXOperators call generation;
- initialize/write/run/read/dispose exports;
- run-time extents of bounded dimensions and the in-place Concat dispatch;
- binding and device graph metadata.

Graph validation and graph-level planning are now explicit prerequisites.
`udoncl-validate-onnx-host-graph` validates the portable provider graph without
rewriting it. `udoncl-plan-onnx-host-graph` then records backend selection,
device-storage aliases, operator scratch capacity, and mutable-buffer capacity
in `udoncl.onnx_host_plan`. Finalization consumes that plan before performing
any destructive materialization. Global storage, the model registry, module
metadata (`udoncl-attach-onnx-host-metadata`), and source-graph cleanup are
separate passes with their own prerequisite markers. Session/binding export
and runtime-dispatch materialization remain to be split from finalization.

#### Device fusion groups

A Device dispatch is one full-surface Blit plus a few hundred Udon
instructions, so the number of dispatches, not the work inside one, bounds a
graph step. Planning therefore groups nodes that only combine or re-index
elements, and finalization emits one synthesized kernel per group through the
generated kernel channel (section 7) instead of one library dispatch per node.
The rule is generic: it names node kinds, never a model, a node or a shape.

- **Fusible kinds** (`deviceFusionKind`, `ONNXHostFusion.h`): the f32
  per-element nodes Add, Mul, Relu, Sigmoid, Tanh, Cos, Sin and Neg, the
  re-indexing nodes Slice, two-input Concat, Expand and Transpose, and the
  metadata aliases Reshape, Flatten, Identity, Squeeze and Unsqueeze, each
  within the static-shape limits of its library kernel.
- **Reduction roots.** A Softmax is fusible only as a root: its kernel
  evaluates the operand expression at every element of the normalized axis
  in each pass, where the library kernel loads its input buffer, so a
  pointwise tree that only the Softmax reads (an attention mask Add) is not
  materialized. One evaluation of that operand is capped at 2 Loads
  (`deviceFusionMaxReductionOperandLoads`); a Softmax is never interior.
- **Groups.** A group has one root, the only node whose result has a buffer,
  and interior nodes whose results exist only inside the root's kernel. A
  fusible producer joins the group of its readers when its result is not a
  graph input or output (a key/value cache included) and every reader is in
  that group. Everything else a group reads is a leaf buffer; a known f32
  scalar next to a non-constant Add or Mul operand is an immediate. Groups
  grow greedily from the last node to the first, breadth-first from the root.
- **Caps** (`deviceFusionMax*`): at most 8 leaf buffers, 16 Loads on the path
  of one fragment (a Concat executes one side) and 64 expression nodes,
  counted on the expression as a tree. A producer that would exceed a cap
  stays materialized. A node on its own keeps its library kernel, and a group
  that would only absorb aliases is not formed.
- **Beyond the library kernels** (`isSynthesizedDeviceNode`). A fusible node
  beyond the element limits of its library kernel (16384 words of
  `udononnx_concat2_f32` or `udononnx_slice_f32`, 131072 of the large
  pointwise, Transpose and Expand kernels, a Softmax beyond 16384 elements or
  rows of 512) is still a Device node when a synthesized kernel can evaluate
  it: its tensors fit the gather surface (`vrcgpu::gatherMaxWords`, a whole
  8192 x 8192-word buffer texture) and a reduced axis the 131072-iteration
  loop bound. It fuses like any other node; on its own it dispatches a
  synthesized kernel of just itself (a Softmax through its row-reduction
  schedule). The shape helpers take `DeviceKernelLimits` to check either
  set of limits.
- **Plan.** `udoncl.onnx_host_plan` carries `device_fusion_roots`, the node
  whose dispatch computes each node. Storage planning keeps every leaf live
  until the root's dispatch and gives interior results no buffer, so a fused
  kernel never reads the buffer it writes. Every later pass reads the groups
  from the plan. `--udoncl-plan-onnx-host-graph=fuse-device-nodes=false`
  plans the unfused graph.
- **Kernel.** `ONNXHostFusionKernel.cpp` emits the `gpu.func` into the carrier
  `gpu.module @udononnx_fused_kernels` and a dispatch declaration with
  `vrc.synthesized_dispatch`. Its arguments are the leaf buffers and the
  root's buffer; with static shapes it takes no scalars (see "Run-time
  extents" below for bounded dimensions). It launches
  over the 8192 wide rows that hold the root's elements and writes zero
  outside them. Views are index arithmetic in front of the Loads, a Concat is
  an `scf.if`, and the float operations repeat the library kernels' formulas
  in their order without fast-math flags. A Softmax root repeats
  `udondnn_arena_softmax_forward`: two counted `scf.while` loops over the
  axis (the maximum from -FLT_MAX of the samples that compare greater, then
  the ascending sum of `exp(sample - maximum)`) and
  `exp(own sample - maximum) / sum`. Groups with the same expression,
  shapes and immediates share one kernel.
- **Two-pass row reductions.** The one-pass Softmax kernel re-reduces the
  row in every output fragment, so its work grows with the square of the row
  length. `chooseDeviceRowReduction` (`ONNXHostPlan.cpp`) compares it, with
  the split-K latency/throughput model, against a statistics pass of
  2 x rows x chunks fragments (chunk maxima, then chunk sums of
  `exp(sample - chunk maximum)`) into the operator scratch followed by an
  elementwise pass that combines its row's chunks; two passes must save more
  than a tenth. The inputs are only the row count, the row length and the
  operand's Loads, so a row of 64 stays one pass and a row of 512 runs as
  27 chunks of 19. The elementwise kernel reads the scratch as the whole
  surface row the statistics kernel writes, matching the 8192-wide scratch
  texture.
- **Proof after canonicalization.** The frontend canonicalizes after
  finalization and `udonclc` proves the kernel later. Every index is
  therefore bounded by interval arithmetic over constants, `remui` and
  `minui`, never by a branch condition inside the expression, which
  canonicalization can separate from the value it guards.

#### Run-time extents

A node that reads or writes a tensor with a dynamic axis must support the
run-time extent (`udoncl-validate-onnx-host-graph` names the operator, the
axis and the dimension otherwise). The Host graph records how a buffer lays
that axis out (`dynamicLayout`): dense at the run-time extent for a buffer a
node writes, at the bound for a constant, and with the pitch of its binding
for a graph input or output. The run derives each bounded dimension from the
first binding that has it and returns `UDONONNX_STATUS_INVALID_VALUE` when
another binding disagrees.

- MatMul runs the arena strided-batched SGEMM with the extent loaded from
  the run (`__udon_onnx_dimension_<i>`) as m, n or k; Cast, Equal and Where
  run their UdonONNXOperators kernels with the run-time element count. Their
  dynamic operands must be dense.
- Per-element, re-indexing and Softmax nodes with a dynamic axis always run
  as synthesized kernels, alone or in their group. Such a kernel indexes at
  the largest extents and takes the value of every bounded dimension its
  tensors name, and the pitch of every bound graph input or output it reads
  or writes, as i32 scalars after its other arguments (`vrc.argument_bounds`
  gives their ranges). An element past the extent is written as zero without
  a Load, a Concat whose first operand has the dynamic axis splits at its
  run-time extent, and a Softmax loops to it. Fragments stay at the largest
  extent; Loads and ALU work scale with the extent.

#### In-place Concat

`inPlaceConcats` lists every graph output that is `Concat(input, x)` of a
graph input along the axis of a bounded dimension, with the same element
type and extents on every other axis and rows of a multiple of four words.
The binding metadata names them as `in_place_concats` (`{input, output,
axis}`). For each pair the run binds directly, finalization synthesizes a
second kernel of the Concat's group (`DeviceFusionKernels::dispatchInPlace`)
that neither takes nor reads the first operand: it evaluates the second
operand at the rows after the first operand's run-time extent and stores
only there, a partial-output kernel whose `vrc.output_granule` is one row
(see `udon-vrchat-shader-constraints.md`). The run compares the physical
tokens of the two bound buffers: when they are equal it dispatches the
partial kernel, otherwise the whole Concat, and one buffer bound with two
pitches is `UDONONNX_STATUS_INVALID_VALUE`. Building for Udon,
`vrc-resolve-static-kernel-bindings` folds the token comparison, so only one
of the two dispatches remains. `vrc-verify-onnx-session-bindings` lets only
such a pair (or tensors without elements) share a buffer. Rows outside a
tensor's leading block are undefined after a run that writes it; a Host
restarts a sequence by binding a smaller extent, and nothing is cleared.

Every Host binds its graph inputs and outputs through the UdonONNX session
API. Representative output:

```mlir
func.func @udononnxGeneratedCreate(...)
func.func @udononnxGeneratedBindMemory(...)
func.func @udononnxGeneratedRun(...)
func.func @udononnxGeneratedDispose(...)
```

The module carries contracts such as:

```text
udoncl.onnx_binding
udoncl.onnx_device_graph
udoncl.onnx_operator_counts
udoncl.mutable_handle_capacity
udoncl.mutable_buffer_bytes
udoncl.onnx_lowering = "library-calls-v2"
vrc.async_effect = "may_suspend"
udoncl.export
```

The pass should first be split internally into graph reader, validator, tensor
plan, provider lowering, session API builder, and
metadata builder. Creating several externally visible passes before those
interfaces are stable would make the pipeline harder to change.

### 4. Static device resource analysis

The current analysis sequence in `vrccl.cpp` is:

```text
attachDeviceResourceOperandContracts        (ordinary helper)
DiscoverStaticDeviceResources
PlanStaticDeviceResourceContextSpecialization
SpecializeStaticAllocationContexts
DiscoverStaticDeviceResources               (specialized graph)
PlanStaticDeviceResourceContextSpecialization
InferStaticDeviceResourceRequirements
PropagateDeviceResourceProvenance
ResolveStaticTransferBindings
ClassifyStaticPublicDeviceResources
AnalyzeStaticDeviceResourcePersistence
BuildStaticDeviceResourceInventory
AllocateUnityTextures
ResolveStaticPublicResourceAliases
```

Physicalization then runs:

```text
ResolveStaticKernelBindings
ReconcileStaticUnityBuffers
PlanStaticUnityBufferLayout
MaterializeStaticLogicalBuffers
MaterializeStaticDispatchResources
PlanStaticPhysicalAllocationSpecialization
SpecializeStaticPhysicalAllocationPaths
MaterializeStaticPhysicalAllocations
MaterializeStaticPhysicalResolves
LowerCheckedAssignedBufferResolves
MaterializeFixedPhysicalReleases
EliminateDeadPhysicalAllocationFallbacks
AssessStaticUnityResourceLowering
```

Most entries are already one pass per file. The refactor should preserve these
small pass boundaries and extract only their orchestration first.

#### Concrete resource identity example

Before, from `tests/frontend/static_device_resources.mlir`:

```mlir
%buffer = func.call @clCreateBuffer() : () -> i32
```

After discovery:

```mlir
%buffer = func.call @clCreateBuffer()
  {vrc.static_device_allocation_site = {
    function = @RunDirect,
    occurrence = 0,
    primitive = "clCreateBuffer",
    context_id = ...
  }}
```

Calls receive context-sensitive edge identity:

```mlir
func.call @allocate()
  {vrc.static_device_call_site = {
    root = @RunRepeat,
    caller = @RunRepeat,
    callee = @allocate,
    occurrence = 0,
    context_id = ...
  }}
```

Provenance is propagated through values, arguments, results, aggregates,
memrefs, pointer cells, and calls using attributes including:

```text
vrc.static_device_argument_provenance
vrc.static_device_function_result_provenance
vrc.static_device_operand_provenance
vrc.static_device_result_provenance
```

#### Concrete kernel binding example

Before, from `tests/frontend/static_kernel_bindings.mlir`:

```mlir
%event = func.call @enqueue(%input, %output, %scale) : (...) -> !vrc.event
```

After binding resolution:

```mlir
%event = func.call @enqueue(%input, %output, %scale)
  {vrc.static_kernel_binding_snapshot = {
    kernel_id = 7,
    resources = [
      {operand_index = 0, resource_id = 0, access = "read"},
      {operand_index = 1, resource_id = 1, access = "write"}
    ],
    scalars = [{operand_index = 2, type = i32}]
  }}
```

The module-level handoff is:

```text
vrc.static_device_resource_inventory
vrc.unity_texture_assignments
vrc.static_public_resource_aliases
vrc.static_unity_buffer_reconciliation
-> vrc.static_unity_buffer_layout_plan
```

The final plan records heap slot, Udon type, logical and physical capacity,
public access/index, and readiness.

### 5. Async conversion and state machine generation

The Unity host path first propagates `may_suspend`, optimizes, and clones the
module. The async candidate runs:

```text
LowerHostToAsync
MLIR AsyncFuncToAsyncRuntime
PrepareUdonAsyncRuntime
DiscoverHostRematerialization
AllocateHostStorage
AnalyzeHostStorage
LowerUdonAsyncRuntime
bindUnityBufferOperations                  (ordinary helper)
```

The synchronous candidate runs `LowerHostToUdonHL`, runtime intrinsic
substitution, and buffer binding. The async clone is selected only if upload,
readback, or await operations remain.

Before, from `tests/frontend/host_to_async.mlir`:

```mlir
func.func private @wait_child(%event: !vrc.event, %value: i32) -> i32
  attributes {vrc.async_effect = "may_suspend"} {
  %status = vrc.await %event : (!vrc.event) -> i32
  %result = arith.addi %value, %status : i32
  return %result : i32
}
```

After `LowerHostToAsync`, schematically:

```mlir
async.func private @wait_child(...) -> !async.value<i32> {
  %token = vrc.event_as_async %event
  ...
  async.await ...
}
```

After standard async-to-runtime and preparation, the IR contains coroutine
suspension plus compiler metadata:

```text
vrc.async_frame_id
vrc.async_resume_pc
vrc.async_live_object_ids
vrc.async_result_object_ids
vrc.async_resume_routes
vrc.async_object_state_encoding
vrc.async_frame_store / vrc.async_frame_load
vrc.async_object_payload_store / load
```

Before `LowerHostToAsync`, the Unity pipeline runs
`vrc-schedule-udon-device-work` once the async effects have fixed the export
ABI. On Udon a `vrc.dispatch`, `vrc.buffer_copy` or `vrc.buffer_fill` is a
Blit on the in-order graphics queue and is complete at issue, so an await of
its event is replaced
by a cooperative checkpoint that is taken only when a per-slice budget is
full. Remaining awaits reset the budgets. Device commands are therefore
enqueue-only and one Udon event issues a bounded slice of work instead of one
command per frame.

Every command is charged two static costs, kept in two saturating instance
globals:

- Device cost in texel-load units: `fragment-weight` (default 16) per
  launched fragment for raster, output write and Blit overhead, plus one per
  texel load. A kernel's Device kernel entry (derived from its library
  contract, see "Library kernel entries") may declare
  `fragment_cost` next to its `argument_bounds`: fixed `loads` per fragment,
  `per_argument` loads per unit of a scalar argument (a loop trip count such
  as the Q4 `block_count` or the SGEMM `k`), and `active` arguments whose
  product bounds the fragments doing that work (such as `m * n`). The values
  are the dispatch site's constant scalar arguments, or the declared maxima
  when an argument is not constant. Undeclared kernels read every read
  resource once per launched fragment. The default budget of 134,217,728
  units is about 2 ms of GPU work on a mid-range desktop GPU: on an RTX 4070
  Ti a trivial full-surface 8192 x 16 Blit (about 2.1 M units) measured about
  19 microseconds, and texel loads are cheaper than fragments.
- Host cost in estimated Udon instructions: 32 per bound kernel argument plus
  32 for the Blit, and 8 per Host operation the command's block runs since
  the previous command, fitted to the Udon VM emulator (about 430 Udon
  instructions per dispatch in the budget slices of the TinyLlama graph). The default budget of 16,384 is
  about 1.5 to 2 ms of Udon VM time.

A slice ends after the command that fills either budget. The budgets are pass
options (`device-cost-budget`, `host-cost-budget`, `fragment-weight`) and
per-library settings in the Unity library JSON:
`"device_work_budget": {"device_cost": N, "host_cost": N,
"fragment_weight": N}`.

Host writes of Device memory use the program's transfer material (the
generated `buffer-copy.shader`). Its default mode 0 copies a whole surface
for whole-buffer copies and binding uploads; mode 1 (range copy) and mode 2
(word fill) write only the destination words `[First, First + Count)` and
discard every other fragment, so the rest of the buffer keeps its contents
without a readback. `vrc.buffer_fill` (from `clEnqueueFillBuffer` through
`__vrc_opencl_buffer_fill`) is
one mode-2 Blit with a 1- to 32-word pattern read from the raw heap at issue.
A `vrc.buffer_upload` of a mutable buffer of 1 to 128 word-aligned bytes is
written the same way inside the issuing Udon event, with the upload as the
pattern and a complete event; larger uploads stay binding commands, and the
binding writes a partial one with a mode-1 Blit of its staging surface. The
Device stores 32-bit words, so the AOT `clEnqueueFillBuffer` rejects byte
ranges that are not word-aligned with `CL_INVALID_VALUE`.

A `vrc.buffer_copy` (from `clEnqueueCopyBuffer`) of two whole, equally shaped,
statically bound surfaces stays one mode-0 Blit. Every other copy is marked
`vrc.unity_copy_word_range` and is one mode-1 Blit with
`Delta = source_offset / 4 - destination_offset / 4`: the surfaces may differ
in shape and may be bound at run time, and the destination is not read back.
The AOT `clEnqueueCopyBuffer` therefore also requires word-aligned offsets
and size, and rejects a copy between disjoint ranges of one physical buffer
with `CL_INVALID_OPERATION`, because a Blit cannot sample its own target.

A Host read of Device memory stays a binding command (`vrc.buffer_readback`),
but only a blocking read suspends the Host until it completes. After
publishing a non-blocking `clEnqueueReadBuffer` the AOT runtime calls
`__vrc_opencl_flush`, which `vrc-lower-opencl-aot-intrinsics` lowers to a
cooperative checkpoint (a `vrc.await` of a complete event marked
`vrc.cooperative_checkpoint`). Every checkpoint bind also sets the public
`__udoncl_async_pending_yield` slot (`pending_yield_slot` in the manifest's
`async_commands`). When the Udon event returns, the generated binding
submits the published readback, so it observes the buffer at its position in
the in-order queue, and for a checkpoint it resumes the Host on the next
frame without waiting for `VRCAsyncGPUReadback`. Later checkpoints (budget
yields included) keep resuming the Host while the readback is in flight; a
suspension that is not a checkpoint, such as the await behind
`clWaitForEvents` or the drain before the next transfer, waits for the
callback and receives its status. A readback that fails while nothing waits
for it fails the next suspension that does. The single command slot is
unchanged: one transfer is outstanding at a time.

A slice bounds one Udon event. With the default local frame budget, the
generated U# binding resumes a ready continuation in the same Udon event
after a Device work slice (command kind 0) and after a command that completes
synchronously (an upload, or a rejected command). Its `DriveAsyncCommands`
loop is the only caller of `PumpAsyncCommand` and the only place that
schedules `_ContinueAsyncCommand` for the next frame:

- The first entry in a frame (`Time.frameCount`) opens a window of
  `frame_microseconds` of wall-clock time
  (`Time.realtimeSinceStartupAsDouble`) and `frame_continuations` Host
  slices. Every Host slice that runs in the frame is charged to the window,
  the first one included: the entry event of an export started in the frame
  (the export method opens the window before it sends the event) and every
  delivered continuation, including the one `_ContinueAsyncCommand` resumes
  at the start of a frame, which goes through the same loop.
- A ready continuation is delivered and pumped while both limits remain;
  otherwise it waits one frame. Only the first Host slice of a window skips
  the check, so every frame makes progress. The limits are checked before
  every later continuation, so a frame overruns the time budget by at most
  one slice, and the continuation limit bounds the Host slices of one frame
  to `max(frame_continuations, 1)` even when they are cheap on the Host.
- A command that really waits (`VRCAsyncGPUReadback`) returns from the loop.
  Its callback re-enters the loop, which charges the same window.
- An export started from a completion event only requests a pump from the
  running loop, so pumps and Host completion events never nest however many
  exports complete in one frame.

Both limits are `device_work_budget` settings of the Unity library JSON
(`"frame_microseconds": N, "frame_continuations": N`, each 0 to 1,000,000,
defaults 8,000 and 1,000,000: 8 ms leaves about 3 ms of a 90 Hz frame's
11.1 ms to the rest of the world, and the default count is the setting
maximum, so only the time budget ends a busy frame. The Udon event never
nests, so the count protects no stack or instruction limit; it is only a
proxy for time, and every fixed default went stale as Host slices got
cheaper. With a default of 8, a Unity trace of the TinyLlama conversation
and chat at 8 ms stopped most busy frames on the count (30 of 46 and 63 of
74 windows) at a mean continuation of about 0.8 ms, about 6.4 ms of the
8 ms budget. With 32, once a continuation took 0.12 to 0.15 ms, the 4096-token
chat and multi-turn chat stopped 19 of 33 and 45 of 64 windows on the count
after a mean of 3.7 to 4.2 ms of Udon events, and a decode step of 32 slices
took more than one frame. A library may still set a smaller count, for
example for deterministic pacing). They are recorded in the
manifest as
`program.async_commands.frame_budget_microseconds` and
`frame_continuation_limit` and emitted as the binding constants
`AsyncFrameBudgetMicroseconds` and `AsyncFrameContinuationLimit`. Setting
either to zero, or a manifest without them, resumes one Host slice per
frame.

The constants are only defaults. U# changes the budget at run time through
the generated binding:

- `int TrySetAsyncFrameBudget(int microseconds, int continuations)` sets
  both limits. Each takes 0 to `AsyncFrameSettingMaximum` (1,000,000, the
  manifest's range); anything else returns `StatusInvalidArgument` and keeps
  the previous values. The continuation limit applies at once, the time
  budget from the next frame's window. It may be called while an export is
  pending.
- `GetAsyncFrameBudgetMicroseconds()` and `GetAsyncFrameContinuationLimit()`
  return the values in effect.
- `SetAsyncFrameAdaptive(bool enabled)` and `IsAsyncFrameAdaptive()` select
  the adaptive mode (off by default). The loop then measures every Host
  slice with its command and keeps a running average (each new slice moves
  it a quarter of the way), and also stops before a continuation whose
  slice the average predicts would end past the budget. This trades a
  little throughput for fewer overruns; with uneven slices it still
  overruns when a slice is longer than the average. Enabling or disabling
  it resets the average.

The binding also carries an opt-in pump trace for measurement. It is inert
while its private arrays `asyncTraceContinuations` and `asyncTraceWindows`
are null (every record is behind a null check and the binding never
allocates them). A caller that assigns them through
`UdonBehaviour.SetProgramVariable`, as the focused TinyLlama fixtures do in
`fixed` frame-rate mode (`UdonclFixtureTiming.TraceBinding`), receives three
words per delivered continuation (`Time.frameCount`, 0 when it was the first
Host slice charged to its frame's window or 1 when it followed another one,
microseconds of the Udon event) and four words per exit of the driving loop
(`Time.frameCount`, Host slices charged to the window, microseconds since
the window opened, reason: 1 continuation limit, 2 time budget, 3 nothing
ready, 4 adaptive estimate of the next slice exceeds the budget). `asyncTraceContinuationWords` and `asyncTraceWindowWords`
count the words written; recording stops when an array is full.

While an async export is pending the binding rejects every synchronous
`Try*` export with `StatusBusy`. A Host can mark a synchronous export
`UDONCL_EXPORT_WHILE_BUSY` instead of `UDONCL_EXPORT` (recorded on the
manifest export as `allowed_while_busy`, outside the public ABI fingerprint)
when the export neither suspends nor changes state the suspended export
owns, for example a progress or streamed-text getter; udonclc rejects such an
export when it may suspend. The generated method then runs between continuations
and restores the pending export's busy state; it is still refused while a
public buffer readback is in flight.

Persistent discovery creates requests such as:

```mlir
module attributes {
  vrc.async_persistent_request_version = 1,
  vrc.async_persistent_requests = [{
    member_value_ids = [...],
    priority = ...,
    legal_alternatives = ["direct"],
    ...
  }]
}
```

Host storage analysis turns these into placements with classification,
interference, and storage key. `LowerUdonAsyncRuntime` finally produces
`udonhl.async_enter`, `udonhl.async_resume_point`, event binding, and the
completion entry. Standard async/coroutine operations must no longer remain.

### 6. Host storage and UdonAsm

The named finalization pipeline in
`lib/Conversion/HostStoragePipeline/HostStoragePipeline.cpp` is:

```text
MaterializeFixedPhysicalReleases
ExposeHostBackendLiteralUses
DiscoverAsyncPersistentStorage
MaterializeAsyncPersistentStorage
DiscoverHostRematerialization
FitHostStorageCapacity
VerifyHostStorageCapacity
LowerUdonHLToUdonAsm
```

Backend literals are exposed first because persistent discovery records
positional value identities that later insertions would invalidate.

`FitHostStorageCapacity` transactionally tries literal allocation and host
storage materialization. Exact capacity is measured by lowering a clone of the
module.

Before, represented by `tests/codegen/udon.py` fixtures:

```mlir
func.func @add(%a: i32, %b: i32) -> i32 {
  %sum = arith.addi %a, %b : i32
  return %sum : i32
}
```

After:

```mlir
module attributes {udonasm.stage = "scalar-v1", ...} {
  udonasm.push "__0_arg0__param"
  udonasm.push "__0_arg1__param"
  udonasm.extern
    "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
  ...
}
```

Memref loads/stores similarly become Udon extern calls such as
`SystemSingleArray.__Get__...` and `SystemSingleArray.__Set__...`.

`lib/Target/UdonAssembly/Emitter.cpp` requires the final data/export/stage
metadata and emits `.data_start`, `.export`, `PUSH`, `POP`, `JUMP`, `EXTERN`,
and `COPY`.

### 7. Device lowering and shader emission

Normal device code uses `LowerDeviceSingleInvocation`; gather-profile code uses
`LowerGatherDevice`. Both produce the VRCGPU dialect:

```mlir
vrcgpu.kernel ... {
  %resource = vrcgpu.resource ...
  vrcgpu.pass ...
  %x = vrcgpu.uniform_load ...
  %packed = vrcgpu.raw_pack ...
  vrcgpu.output ...
}
```

`lib/Target/HLSL/Emitter.cpp` emits fragment HLSL and ShaderLab for each
`vrcgpu.kernel`.

With `DEVICE_TEXEL_FORMAT rgba32_float` on `udoncl_add_unity_library`
(`udonclc --device-texel-format=rgba32_float`, `vrc.texel_format` on the
Device module) every buffer holds four words per
texel. The gather lowering then emits `vrcgpu.word_load @argN[%word]` (the
linear word index, its row pitch and capacity) and `vrcgpu.output_word`; the
pass still describes one word. `lib/Target/HLSL/WordTexelEmitter.cpp` emits
one fragment per output texel that computes its four words. The lowering
merges equal index expressions (CSE), and the emitter shares texels: an index
equal in all lanes is one Load for the four lanes, four consecutive lanes'
words are one texel (two and a funnel shift if the alignment is unknown), and
constant-offset Loads from one root read each texel of their run once. The manifest records the
format per buffer, kernel argument, target and immutable tensor (extents in
texels), and `program.texel_format` and `program.transfer_scratch` for the
importer, the finalizer and the generated binding (see
`udon-vrchat-shader-constraints.md`).

#### Library kernel entries

A Unity library compiles every Device kernel its Host dispatches from one
Device kernel entry each: kernel name and id, the `gather-f32` profile,
output `words`, `argument_kinds`, NDRange, and the access contract the gather
proof and the Device work schedule rely on (`input_words`,
`argument_bounds`, `fragment_cost`). `udonclc --emit-linked-artifact`
derives every entry from the Host dispatches.

- **When.** After the Host is recovered and its exports are final (ONNX Host
  MLIR, C Host LLVM and the linked OpenCL AOT runtime alike), so only the
  kernels a reachable `vrc.dispatch` launches are compiled. Device library
  import, the buffer texture shape and the row-pitch decisions follow.
- **Launch.** The dispatch sites of a kernel id, which
  `LowerOpenCLAOTIntrinsics` gives the fixed id, argument kinds and NDRange
  of their intrinsic, supply `argument_kinds`, `global_size`, `local_size`,
  `global_offset` and `words` (the product of the global size). Sites that
  disagree fail the build.
- **Contract.** `tools/vrccl/UnityDeviceKernels.cpp` maps each id of a UdonCL
  Device library kernel to its name and access contract: the element limits
  the ONNX Host planner (`ONNXHostPlan.h`) and the OpenCL AOT runtime check
  before they dispatch it, such as K <= 8192 for the arena SGEMM or
  N <= 32000 and K <= 5632 for the Q4 MatMulNBits. The axis-0 Gather table
  bounds grow to the largest constant table shape of its sites. A constant
  site argument outside the contract fails the build with the kernel,
  argument and bounds, as does a dispatched id with no contract or a missing
  Device library.
- **No hand-written entries.** A kernel outside the UdonCL libraries is a
  user OpenCL C kernel (below); a site beyond the library contract or a
  contract the sites cannot derive (a Gather table shape that is not
  constant) is a build error. The Unity library config file that could list
  entries by hand is removed. Entries follow in id order.

#### ONNX Host buffers

A Unity library whose Host is an ONNX Host (`udoncl_add_onnx_host_library`,
a Host module with `udoncl.onnx_binding`) does not list its Device buffers
either. `udonclc --emit-linked-artifact` derives every buffer from the
ONNX execution plan (`vrc-derive-onnx-unity-buffers`, which records them in
`vrc.onnx_unity_buffers` for the artifact).

- **When.** Right after the Device kernel entries and before the Device
  libraries are imported, so the texture shape and row-pitch decisions of
  the Device import see the buffers the artifact has.
- **Ids and capacities.** Buffer id N is mutable handle N of the Host, with
  the capacity `udoncl-plan-onnx-host-graph` planned for it
  (`udoncl.mutable_handle_capacity`, `udoncl.mutable_buffer_bytes`); the
  Host buffer plan of the user C Host (`--host-buffer-plan`) appends the
  buffers that C allocates itself (see Host handle plan).
- **Public buffers.** Every planned ONNX buffer is private and named
  `private_<id>`. A Host exposes a graph input or output by declaring a
  `UDONCL_PUBLIC(type) cl_mem` variable, creating it with `clCreateBuffer`
  and binding it by name with `udononnxBindInput`/`udononnxBindOutput`; the
  public buffer is named after the variable and its manifest `source`
  names the tensor. (The `ONNX_PUBLIC_TENSOR_BUFFERS` argument that made
  the planned I/O buffers public is removed and is a CMake error.)
  A Host that names its own public buffers declares them with
  `UDONCL_PUBLIC` instead, as the MNIST example does. When the static Unity
  lowering applies, the canonical layout it plans keeps these ids.
- **No hand-written buffers.** The Unity library config file that could
  list buffers is removed; nothing restates the derived ones.

#### Host handle plan

The OpenCL runtime keeps its buffer handles in fixed C arrays, so every Unity
library with a C Host plans their number before the runtime is compiled:

- **Plan.** `udonclc --plan-host-buffer-capacity host.bc` recovers the
  runtime-free C Host as the main compile does (user kernel launches bound
  with `--device-llvm`), configures its exports and runs
  `vrc-plan-host-device-handle-pipeline`: the static resource discovery
  prefix through InferStaticDeviceResourceRequirements, then
  `vrc-plan-host-device-handles`, which records one handle per allocation
  context with its capacity (`vrc.host_device_handle_plan`). Constant-trip
  allocation loops are unrolled first, so a helper called in a 22-trip loop
  gets 22 contexts. udonclc writes `host-buffer-plan.json` and the
  `-include`d capacity header after the base of an ONNX Host (0 without
  one).
- **Apply.** The main compile reads the plan into `vrc.host_buffer_plan`, and
  `vrc-apply-host-buffer-plan` merges it into `udoncl.mutable_*`.
- **Verify.** `vrc-verify-host-device-handle-capacity` fails the build when
  the compiled-in capacity is below the allocation contexts of the linked
  module, naming both numbers.

#### Canonical Unity buffers

When the static Unity resource lowering applies (every Device buffer is a
compiler-assigned Unity Texture), `vrc-describe-canonical-unity-buffers`
turns the canonical layout plan into the Unity buffers of the artifact
(`vrc.canonical_unity_buffers`): id, name and capacity, and for a public
buffer its element type, logical size, access and index. The access is
`input` (U# writes, `CL_MEM_READ_ONLY`), `output` (U# reads,
`CL_MEM_WRITE_ONLY`) or `inout` (both, `CL_MEM_READ_WRITE`); an `inout`
buffer gets both `TryWrite<Name>` and `StartRead<Name>`. A public buffer
also states its `source` when the module says it: `{kind: host_variable,
symbol}` for a `UDONCL_PUBLIC` variable, with `onnx_tensors` naming every
ONNX graph tensor a UdonONNX session binds it to (one, or the input and the
output of an in-place Concat). The manifest carries the source, and the
generated binding turns it into the XML doc comment of the buffer methods;
the public ABI fingerprint (udonclc and the Unity manifest validator alike)
leaves it out.

#### User OpenCL C kernels

A Host C may also launch OpenCL C kernels of its own Device libraries
through the linked OpenCL AOT runtime (`UdonCL::OpenCLRuntime`) with the
standard `clCreateKernel`, `clSetKernelArg` and `clEnqueueNDRangeKernel`:

- **Declarations.** `udoncl_add_unity_library` runs `udonclc
  --emit-opencl-user-kernels host.bc --device-llvm device.bc` before it
  compiles the runtime. Every kernel the Host creates by a constant name
  that the Device libraries define and no UdonCL library provides gets an
  id from 1024 in name order, a dispatch intrinsic
  `__vrc_opencl_dispatch_user_<id>_<buffers>_<name>` and an enqueue entry
  point `__vrc_enqueue_user_<id>_<buffers>_<name>` that checks its buffers
  like a library `__vrc_enqueue_*_device_args` function. OpenCLAOT.c is
  compiled with the generated header (`-include`), which is empty, and so
  changes nothing, for a Host that creates only library kernels; with user
  kernels it leaves out the dispatch paths of the UdonCL libraries the Device
  libraries define no kernel of. A kernel's arguments must be its `__global`
  buffers (inputs, then the output) followed by int, uint or float scalars.
- **Launch binding.** Right after the Host C is imported, and before it is
  raised, `vrc-bind-opencl-user-kernel-launches` turns every
  `clEnqueueNDRangeKernel` of a user kernel into a call of its entry
  point with the values the last dominating `clSetKernelArg` of each
  argument set, so the static Device resource analysis sees the buffers of
  the launch; a `cl_mem` passed by address must live in a Host global or a
  singleton local cell. A launch that may run more than one kernel, a global
  work offset, or an argument without a dominating four-byte
  `clSetKernelArg` fails the build with the kernel and function. A 0 the
  Host clears a kernel object with (after `clReleaseKernel`) is no kernel:
  the bound call of a launch whose kernel object may be 0 runs only for a
  kernel, and the launch returns `CL_INVALID_KERNEL` for 0, as
  `clEnqueueNDRangeKernel` does. Launches of one kernel may pass different
  static buffers: right before the kernel
  bindings are resolved, `vrc-specialize-static-dispatch-functions` clones
  the entry point for every further combination of buffers its callers
  pass, so each combination is its own dispatch site with its own material
  (section 7b). A launch inside a Host helper on a `cl_mem` the helper is
  passed names one buffer per call site of the helper: the pass first
  clones the helpers between such launches and the exports, callers first,
  for every further combination of buffers their call sites give the
  launches, and the resource provenance inside each copy keeps only the
  call paths through the call sites that call it.
- **Linking.** udonclc recovers the Host C and the linked runtime as
  separate modules and links them with `vrc-link-host-libraries`: it nests
  the recovered library in the Host, marked `udoncl.host_library`, and the
  pass merges it (the runtime-free Host C into an ONNX Host the same way).
  As in the LLVM linker, only symbols of external linkage resolve by name:
  a private or internal symbol of either module named like a symbol of the
  other is renamed, the library's first, so the string literals clang names
  `@.str`, `@.str.1`, ... in every module stay apart and the runtime's
  kernel name table compares with its own. A library function definition
  replaces the Host's declaration of it, with the same type, a symbol
  both modules define fails the build ("Host library redefines ..."), and
  a library declaration of a symbol the Host defines is dropped. Weak and
  linkonce symbols never reach the linking: the recovery rejects every
  linkage other than external, internal and private. This is the object
  form of the pass; its archive form (the `libraries` option, or
  `vrc::linkHostLibraries`, which udonclc calls) links the
  `--host-link-library` modules into the C Host before recovery
  ([host-libc.md](host-libc.md), "Linking at the MLIR level").
- **Entry.** The NDRange is the constant global work size every
  `clEnqueueNDRangeKernel` of the kernel passes, which the launch binding
  records (`udoncl.opencl_user_launch_sizes`); `vrc.device_dispatch` on
  the dispatch intrinsic hands it to `LowerOpenCLAOTIntrinsics`, and the
  derived Device kernel entry has the gather profile when the kernel
  reads a buffer (otherwise one invocation) and no further access contract.
  A run-time or disagreeing global work size fails the build ("cannot derive
  the NDRange of OpenCL kernel ...; launch it with a constant work dimension
  and global work size"). A launch whose kernel object holds only named
  library kernels, possibly also a 0 the library stores to clear it, is a
  library launch and does not count, in the launch binding and in the
  NDRange alike. The input words of a user kernel are bounded by the buffers
  its launches pass.

#### Named Device MLIR kernels

`udoncl_add_device_library` accepts `.mlir` Device sources when used by
`udoncl_add_unity_library`. Each source is a `builtin.module` containing one or
more `gpu.module` operations, each with one `gpu.func` gather kernel. The
kernel signature uses static rank-one buffer arguments, with one final output
buffer, followed by any `i32` or `f32` scalars. Specify `vrc.synthesized_kernel`,
`vrc.profile = "gather-f32"`, unit block size, known grid size and `vrc.words`.
The compiler proves the accesses and assigns the ID. Host C uses the kernel
function's literal name in `clCreateKernel` and passes the same static grid to
`clEnqueueNDRangeKernel`. The registry and enqueue entries are shared with
OpenCL C kernels, which may be built into the same Device library.

The corresponding compiler input is `--user-device-mlir`, which may be
repeated. Inputs and the output must refer to different physical textures.
Masked stores use `vrc.output_granule = 1` and require a compatible single-word
texel format.

`udonclc --emit-user-kernel-launcher launch.json --user-device-mlir kernel.mlir
-o launcher.mlir` writes a Host link library. Its `<kernel>_launch` symbol takes
`cl_program`, `cl_command_queue`, and the kernel arguments in signature order.
Pass it to `--host-link-library` and declare the symbol in Host C. The wrapper
owns its kernel handle for the duration of the call and returns the OpenCL
status. The JSON grid describes the Triton programs, and the Device MLIR
supplies the verified logical grid and the separate OpenCL NDRange used by the
wrapper.

#### Generated kernel channel

Library kernels are hand-written OpenCL C with a fixed id, dispatched through
intrinsics that `LowerOpenCLAOTIntrinsics` knows by name and described by
derived Device kernel entries. A kernel the compiler synthesizes
has none of these, so a Host MLIR module can carry it and dispatch it with
nothing keyed on its name:

```mlir
gpu.module @carrier {
  gpu.func @fused(%x: memref<256xf32>, %out: memref<131072xf32>, %n: i32)
      kernel attributes {vrc.synthesized_kernel, vrc.profile = "gather-f32",
                         known_grid_size = array<i32: 8192, 16, 1>,
                         known_block_size = array<i32: 1, 1, 1>,
                         vrc.words = 131072 : i32} { ... }
}
func.func private @__vrc_opencl_dispatch_fused(i32, i32, i32) -> i32
    attributes {vrc.synthesized_dispatch = @carrier::@fused}
```

- **Carrier.** A top-level `gpu.module` that holds only `gpu.func` kernels
  marked `vrc.synthesized_kernel` (the gather contract checked by
  `ProveSynthesizedGatherKernels`), without `vrc.kernel_id`. A dispatch is a
  call to an external declaration whose `vrc.synthesized_dispatch` names the
  kernel and whose signature is the kernel's argument list with an i32
  physical buffer token for every buffer, returning the i32 event token of
  the named dispatch intrinsics.
- **Id assignment.** `vrc-assign-synthesized-kernel-ids` gives every kernel
  with a called declaration the next free id in module order (`first-id`,
  skipping `reserved-ids` and ids already in the module), stamps
  `vrc.kernel_id`, isolates it as `gpu.module @device_gpu_<id>`, and erases
  uncalled declarations, undispatched kernels and the carriers.
- **Dispatch attribute.** The pass checks each declaration against its kernel
  and replaces the reference with
  `vrc.device_dispatch = {kernel_id, buffer_count, global_size}` plus the
  kernel's `vrc.fragment_cost` as `fragment_cost`. `LowerOpenCLAOTIntrinsics`
  lowers any declaration with that attribute to `vrc.dispatch_desc_create`
  and `vrc.dispatch` exactly as it lowers a named intrinsic: leading buffers
  read, the last buffer written, scalar kinds from the declared types, and
  `vrc.fragment_cost` on the dispatch for `ScheduleUdonDeviceWork`.
- **Proof.** `vrc-prove-synthesized-gather-kernels` must mark the kernel
  `vrc.gather_proven` before `LowerGatherDevice` accepts it; a failed proof
  fails the build.
- **Linked artifact.** `udonclc --emit-linked-artifact` runs id assignment
  and the proof right after it parses `--host-mlir`, with ids starting at
  4096 (derived library and user kernel ids are all below 4096). It moves each
  `@device_gpu_<id>` module out of the Host into the Device module next to
  the library kernels, so gather lowering, shader emission
  (`kernels/kernel_<id>.shader`), the manifest `device.kernels` entry, the
  per-site dispatch materials and the Unity finalizer treat it like any other
  kernel. Its grid width and word count take part in the
  texture row-pitch and shape decisions, and the build fails if the texture
  shape the final Unity buffers share cannot hold its output
  (`vrc-check-synthesized-kernel-texture-capacity` on the Device module, with
  the buffer shapes as options). A Host module that
  carries no synthesized kernel produces the same bundle as before.

### 7b. Per-site dispatch materials

A Unity dispatch binds its kernel arguments as properties of the Material it
Blits with, and a Material keeps its properties between Blits. Right before
scalar Udon lowering, `vrc-assign-unity-dispatch-materials` gives every
`vrc.dispatch` its own public slot `__udoncl_dispatch_material_<n>` and lists
the slots with their kernel ids in `vrc.unity_dispatch_materials`; the
manifest carries them as `dispatch_materials`, the importer creates
`Materials/Dispatch/dispatch_material_<n>.mat` from the kernel's shader, and
the finalizer binds each slot. The scalar lowering then plans every material
(`planDispatchMaterials`):

- an argument all dispatches through the material bind to the same fixed
  value (a constant, a static tensor, a fixed buffer pool entry) is bound by
  the first dispatch only, behind the material's bound flag;
- an i32 scalar, a token-selected buffer and a token-selected render target
  are remembered in per-material slots (`__udoncl_arg_<i>_<material>`,
  `__udoncl_target[_token]_<material>`): a later dispatch compares the value
  (one `Int32 !=`) and rebinds only on a change;
- a run-time f32 is set by every dispatch (an f32 comparison would equate
  -0.0 and 0.0).

The buffer pool and the static tensor table are immutable once the program is
bound, so a token determines its texture for the program's lifetime and no
bind-time invalidation is needed. Two instances of one program share their
Material and RenderTexture assets and therefore must not run concurrently
(already true for the shared Device buffers).

### 8. Artifact and generated binding

The final artifact combines:

- `host.uasm`;
- fragment shaders and kernel metadata;
- device buffer layout;
- raw heap initializer;
- static tensor payloads;
- `manifest.json`;
- compiler-generated `binding.cs`;
- optional intermediate MLIR and diagnostics.

Artifact concepts are independently represented in C++, JSON construction,
CMake, Python, and C#. The authoritative model should become a versioned typed
artifact schema with shared golden fixtures. Compiler-generated bindings should
be authoritative; Unity-side regeneration should be a temporary,
schema-versioned compatibility path only.

## Test topology and what it protects

### Native and Python tests

`tests/CMakeLists.txt` is the current inventory and registers more than one
hundred tests. The major groups are:

| Group | Main locations | Contract |
|---|---|---|
| analysis | `tests/analysis` | liveness, allocation, interference |
| frontend | `tests/frontend` | individual passes, attributes, diagnostics |
| codegen | `tests/codegen` | UdonAsm and textual Udon output |
| runtime | `tests/infrastructure/runtime` | OpenCL/ONNX/stream/tokenizer host behavior |
| boundary | `tests/boundary` | compiler bundles and native GPU execution |
| build/package | `tests/build` | CMake consumers, ONNX tools, artifact schema |

Static resource lowering has positive and negative fixtures for almost every
pass. This is the strongest existing base for refactoring pass orchestration.

Several large tests mix orchestration and assertions:

- `tests/infrastructure/cmake_package.py`
- `tests/codegen/udon.py`
- `tests/boundary/onnx_runtime.py`
- `tests/build/onnx_cpp_lowering.py`

They should be split by stage contract, not merely by line count.

### Unity EditMode/U# tests

The package tests cover:

- manifest validation and transactional import;
- generated assets and bindings;
- SDK UdonVM execution;
- fragment dispatch and numerical comparison;
- upload/readback and async pumping;
- public U# controller APIs;
- MNIST/TinyLlama and BLAS/DNN/operator lifecycles;
- cleanup.

Repeated helpers should move to a test-support assembly:

```text
artifact locator
Udon VM harness
texture and assigned-buffer fixture
async command pump
readback/oracle comparison
generated asset cleanup tracker
```

### Commit validation service

`scripts/precheck_service.py` owns the SQLite-backed queue, exact commit/tree
identity, leases, worker heartbeats, isolated worktrees, logs, and result
fingerprints. `scripts/precommit.py` owns the build, CTest, fixture packaging,
isolated Unity MCP lifecycle, Unity tests, console validation, and cleanup.

Each job uses:

```text
w/<slot>/r   exact commit worktree
w/<slot>/b   build tree
w/<slot>/o   compiler/test output
w/<slot>/u   isolated Unity project
```

This external contract should remain stable while the service is internally
split into database, coordinator, lease, workspace, native gate, Unity gate,
and result persistence modules.

## Main refactor risks and seams

### P0: Pipeline order is hidden in `vrccl.cpp`

Extract named builders before changing pass behavior:

```text
buildUnityHostRecoveryPipeline
buildStaticDeviceResourceAnalysisPipeline
buildStaticUnityResourceMaterializationPipeline
buildUnityHostOptimizationPipeline
buildUnityAsyncPipeline
buildNativeDeviceRecoveryPipeline
```

`vrc-opt` and `udonclc` should call the same builders.

### P0: ONNX production ownership is ambiguous

Declare the C++ ONNX-dialect path authoritative. Restrict Python to model
download/cache, protobuf and weight inspection, fixture generation, and
packaging. Keep the legacy execution-plan implementation quarantined until
generic MNIST and real TinyLlama U# numerical coverage replaces it.

### P0: Library dependency direction is inverted

Create a real UdonATen device target and remove ATen kernels from UdonDNN's
device bundle. Centralize DeviceMemory/OpenCLAOT runtime ownership and make
ONNX provider dependencies explicit.

### P1: Important semantics live outside passes

The following helpers should become passes or explicit compiler services with
typed inputs/outputs:

- `attachDeviceResourceOperandContracts`;
- `propagateUnityHostAsyncEffects`;
- `bindUnityBufferOperations`;
- Unity OpenCL call normalization.

### P1: Cross-pass attributes are string protocols

Introduce shared typed parsers/verifiers, then dialect attributes or op
interfaces, for:

```text
resource/allocation context identity
resource provenance and inventory
kernel binding snapshot
Unity buffer layout
async frame/object/resume route
persistent storage request
host storage placement
```

### P1: Static tensors use a compiler side channel

Large payload attributes are removed before async cloning and retained in C++
state for artifact packing. Replace this with lightweight IR symbols/references
whose bytes live in an artifact store. A pipeline should be reproducible from
the MLIR module plus referenced artifact store.

### P1: Large implementation units

Approximate current sizes and internal seams:

| File | Size | Internal split |
|---|---:|---|
| `LowerScalar.cpp` | 6.1k lines | data layout, slots, scalar/cf/memref, externs, metadata |
| `FinalizeONNXHost.cpp` | 5.0k | graph, tensor plan, providers, session, run-time extents, metadata |
| `PropagateDeviceResourceProvenance.cpp` | 4.1k | lattice, memory models, summaries, solver, receipt |
| `tools/vrccl/vrccl.cpp` | 4.1k | CLI, pipelines, semantics, artifact writing |
| `UdonclArtifactImporter.cs` | 3.7k | parser, transaction, resources, bindings, examples/UI |
| `runtime/onnx/udon_onnx.py` | 3.4k | legacy planning and model-specific generation |
| `OpenCLAOT.c` | 2.7k | runtime and operation-specific dispatch |

Split these internally first. Only create additional externally visible passes
after each new boundary has an invariant and a focused test.

## Staged refactor plan

### Gate 0: Freeze contracts

- Document and version the artifact schema.
- Add shared golden artifacts/bindings for Hello, one BLAS operation, one DNN
  operation, generic MNIST, and one TinyLlama component.
- Add pipeline-level characterization tests around the concrete stage
  boundaries described above.
- Record the authoritative ONNX path.
- Keep the exact-commit background validation gate unchanged.

Exit criterion: current output is reproducible and stage failures are local.

### Gate 1: Refactor tests without behavior changes

- Split `tests/CMakeLists.txt` into group files.
- Split mega Python tests by stage contract.
- Create Python tool/consumer/artifact assertion helpers.
- Create the Unity test-support assembly.

Exit criterion: same test inventory and semantics, with independently runnable
stage tests.

### Gate 2: Extract compiler pipeline libraries

- Move pipeline order from `vrccl.cpp` to named builders.
- Share builders between `vrc-opt`, `udoncl-opt`, and `udonclc` where valid.
- Separate CLI parsing, compiler request, host frontend, device frontend,
  static-resource pipeline, async pipeline, storage pipeline, and artifact
  writer.
- Move the ONNX pass order from Python into a named C++ pipeline.

Exit criterion: tools produce schema-equivalent artifacts through shared
pipeline builders.

### Gate 3: Repair build and library ownership

- Introduce explicit host/device/runtime/static-tensor/generated-MLIR module
  roles in CMake.
- Move ONNX import/lowering from configure-time side effects to explicit build
  outputs.
- Give UdonATen its own device target.
- Centralize OpenCLAOT/DeviceMemory composition.
- Preserve existing public CMake functions and BLAS/DNN C APIs as wrappers.

Exit criterion: dependency direction is explicit and all existing consumers
produce equivalent artifacts.

### Gate 4: Establish artifact and binding authority

- Introduce a versioned in-memory artifact model and serialization layer.
- Extract artifact construction/serialization from `vrccl.cpp`.
- Add C++ emitter/C# validator golden parity tests.
- Make compiler-generated U# bindings authoritative.

Exit criterion: Unity installs artifacts and bindings without reinterpreting
compiler ABI semantics.

### Gate 5: Decompose Unity import

- Split parse/validate, plan, transaction, program, shader/material,
  texture/static tensor, binding, and generic prefab services.
- Move MNIST/TinyLlama and operation demo construction into sample recipes.

Exit criterion: adding a generic artifact resource does not require editing a
central importer or model-specific UI code.

### Gate 6: Remove the legacy ONNX path

- Keep generic MNIST lifecycle, real TinyLlama components, conversation
  exports, and packaged examples on the C++ ONNX-dialect path.
- Delete execution-plan generation/materialization, model-specific Python
  providers, legacy Unity runtime/model assets, and MNIST-specific OpenCLAOT
  paths. The legacy path is no longer a supported compatibility surface.

Exit criterion: MNIST and real TinyLlama pass U# numerical tests without an
`execution-plan.json` runtime.

Status: done. The Python planner (`udon_onnx.py`, `udon_pages.py`,
`udon_weights.py`), its examples and tests, `UdonOnnxRuntimeBehaviour`,
`UdonOnnxModelAsset`, the execution-plan import, the MNIST and Tiny Llama
Device prototypes and the MNIST-specific OpenCLAOT dispatch were removed. The
dependency-free protobuf builders the model generators need live in
`runtime/onnx/onnx_builder.py`. File references earlier in this document
describe the baseline before the removal.

## Refactor safety rules

- Do not change MLIR pipeline behavior and artifact serialization in one step.
- Do not change compiler ABI and Unity binding interpretation in one step.
- Do not change allocator/storage lowering and Udon Assembly emission in one
  step.
- Do not add new behavior to the legacy ONNX path while it is being removed.
- Preserve CUDA-compatible UdonBLAS/UdonDNN public contracts.
- Preserve current public CMake functions during migration.
- Preserve Unity import transactions, domain-reload timing, and cleanup.
- Each gate and each intermediate commit must pass exact-commit background
  validation before the next behavior change.
- Keep one MLIR pass implementation per source file and give every pass focused
  lit/FileCheck coverage for its input, output, and diagnostics.
- Use `RewritePattern`/`OpRewritePattern` for local rewrites and dialect
  conversion infrastructure for legality-driven lowering. Reserve direct IR
  walking for analysis; do not mutate several unrelated operation kinds from a
  broad `walk()` callback.

## Recommended first implementation slice

The first implementation slice should be deliberately structural:

1. Add LLVM lit/FileCheck coverage for every MLIR pass boundary.
2. Split `FinalizeONNXHost` into graph validation, planning, global
   materialization, export materialization, runtime dispatch, metadata, and
   source-graph cleanup passes. Keep one pass implementation per file.
3. Move the resulting pass order into a named C++ pipeline.
4. Delete the legacy execution-plan pipeline and its tests.
5. Extract static-resource analysis/materialization and Unity host recovery
   into named pipeline builders without changing order.
6. Make `vrccl.cpp` call those builders.

This reduces hidden coupling and makes later ONNX, artifact, and Unity importer
work observable without immediately changing runtime behavior.
