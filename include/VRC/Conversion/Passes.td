#ifndef VRC_BOUNDARY_PASSES
#define VRC_BOUNDARY_PASSES
include "mlir/Pass/PassBase.td"
def LowerHostToUdonHLPass : Pass<"vrc-lower-host-to-udonhl", "mlir::ModuleOp"> {
  let summary = "Lower recovered structured Host control flow and direct C calls to UdonHL";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::cf::ControlFlowDialect", "mlir::arith::ArithDialect"];
}
def LowerHostObjectIntrinsicsPass : Pass<"vrc-lower-host-object-intrinsics", "mlir::ModuleOp"> {
  let summary = "Lower the Udon string, array and Debug.Log intrinsics to UdonHL";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def LowerONNXToUdonHostPass : Pass<"udoncl-lower-onnx-to-host", "mlir::ModuleOp"> {
  let summary = "Lower typed ONNX dialect operations directly to Udon library calls";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def TypeONNXContribResultsPass : Pass<"udoncl-type-onnx-contrib-results", "mlir::ModuleOp"> {
  let summary = "Give ONNX Runtime contrib-op results the element type of their contract";
  let description = [{
    Runs first, on the module the ONNX-MLIR importer produced. The importer
    gives every result of a custom-domain node the element type of the
    node's first input, and every node after it the element type it derives
    from its operands, so an operator whose ONNX Runtime contract types its
    result otherwise starts a chain of wrongly typed results that the
    verifier rejects (for example a float activation typed ui8).

    com.microsoft::GatherBlockQuantized returns the element type of its
    scales (input 2), not of its packed data. The pass sets that type and
    then re-derives, in program order, the results of every custom node and
    of every listed standard operator whose result has the element type the
    importer copied from its first operand: such a result takes the new
    element type of that operand. Results typed by an attribute or by
    another operand (Cast, Shape, ...) are left alone.
  }];
}
def SpecializeONNXInputsPass : Pass<"udoncl-specialize-onnx-inputs", "mlir::ModuleOp"> {
  let summary = "Specialize public ONNX tensor inputs from explicit dimension bindings";
  let description = [{
    A dimension named in `dimensions` is fixed to its value. A dimension
    named in `dimension-bounds` stays dynamic with that inclusive upper
    bound: the input axis keeps `?` and gets the argument attribute
    `udoncl.dim_exprs` (axis -> symbol + offset), and the module records
    every bound in `udoncl.dimension_bounds`. A dynamic input axis that is
    neither fixed nor bounded, a name that is both, an expression other than
    `name` or `name + N`, and more than one bounded axis on one input are
    errors.

    A dimension named in `dimension-aliases` (`name=other` or
    `name=other+N`) is the fixed or bounded dimension `other` plus N: every
    `name + M` in the `onnx.dim_params` of a graph input or output becomes
    `other + (N + M)` first (a decoder's total_sequence_length is
    past_sequence_length + 1). An alias that is itself fixed or bounded,
    names neither a fixed nor a bounded dimension, or is unused is an error.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options = [
    Option<"dimensionBindings", "dimensions", "std::string", /*default=*/"",
           "Semicolon-separated symbolic dimension bindings name=value">,
    Option<"dimensionBoundBindings", "dimension-bounds", "std::string",
           /*default=*/"",
           "Semicolon-separated bounded dynamic dimensions name=max">,
    Option<"dimensionAliasBindings", "dimension-aliases", "std::string",
           /*default=*/"",
           "Semicolon-separated dimension aliases name=other or name=other+N">,
    Option<"inputShapeBindings", "input-shapes", "std::string", /*default=*/"",
           "Semicolon-separated public input shapes name=d0,d1,...">
  ];
}
def ExternalizeONNXGraphConstantsPass : Pass<"udoncl-externalize-onnx-graph-constants", "mlir::ModuleOp"> {
  let summary = "Replace graph-local dense ONNX constants with immutable static tensor symbols";
  let description = [{
    Runs after udoncl-externalize-onnx-initializers and the last constant
    folding pass. Every remaining ranked, static-shape, non-empty dense
    tensor constant (onnx.Constant without an initializer origin and folded
    arith.constant tensors) becomes an immutable static tensor appended to
    udoncl.static_tensors, so a Device operand never relies on an
    uninitialized mutable buffer. The dense value stays inline in the record
    so Host finalization can still fold scalar and shape operands.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options = [
    Option<"staticDataDirectory", "static-data-directory", "std::string",
           /*default=*/"", "Directory receiving external static tensor payloads">
  ];
}
def DeduplicateONNXStaticTensorsPass : Pass<"udoncl-deduplicate-onnx-static-tensors", "mlir::ModuleOp"> {
  let summary = "Share one immutable static tensor resource between byte-identical payloads";
  let description = [{
    Runs after udoncl-externalize-onnx-graph-constants, once every
    initializer and graph constant is a record of udoncl.static_tensors.
    Records with the same layout, byte length and SHA-256 are candidates; a
    candidate joins an earlier record only when their payloads (inline data,
    or `tensor_<id>.bytes` in the static data directory) compare equal byte
    for byte.

    A static tensor resource is its row-major payload read as little-endian
    words, and its Device texture depends on the byte length alone, so the
    bytes decide what a resource holds, not the element type or shape. Each
    declaration therefore keeps its own type (and inline value); only its
    resource id moves to the shared record. The duplicate records and their
    payload files are removed, and the remaining resources are renumbered
    contiguously from zero in their original order, because the Unity static
    tensor table is indexed by id. A module without duplicates is unchanged.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
  let options = [
    Option<"staticDataDirectory", "static-data-directory", "std::string",
           /*default=*/"", "Directory holding external static tensor payloads">
  ];
}
def BoundONNXShapeOperandsPass : Pass<"udoncl-bound-onnx-shape-operands", "mlir::ModuleOp"> {
  let summary = "Rewrite shape operands that depend on bounded ONNX dimensions into extent-free forms";
  let description = [{
    Runs after udoncl-infer-onnx-shapes on graphs with bounded dimensions
    (`udoncl.dimension_bounds`) and does nothing otherwise. A shape operand
    of a run-time operator that depends on a bounded dimension becomes a
    constant without it: a Reshape takes 0 (copy the input extent) or -1 on
    the dynamic axis, an Expand takes 1 where its input already has the
    extent, and a Slice end that reaches the whole extent becomes INT64_MAX.

    Data computed from constants and tensor shapes alone (Range,
    ConstantOfShape, Trilu, comparisons, ...) that reaches run-time data and
    depends on a bounded dimension is evaluated on the Host at every extent
    of the dimension. When every value is the leading block of the value at
    the bound along its one dynamic axis, it becomes
    `onnx.Custom {function_name = "UdonclBoundedPrefix"}` of the value at the
    bound, with the axis and its extent `symbol + offset`; anything else is
    an error naming the operator and the dimension. A ScatterND whose
    data-independent indices name every element of its data in order for
    every extent is replaced by its updates.

    Postcondition: no value that is still used depends on a bounded
    dimension through a shape computation (Shape, Dim, Range,
    ConstantOfShape, ...).
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def DecomposeONNXSplitPass : Pass<"udoncl-decompose-onnx-split", "mlir::ModuleOp"> {
  let summary = "Rewrite ONNX Split into one Slice per result";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. A Split
    along an axis with a static extent, with constant sizes or equal parts,
    becomes one unit-step Slice per result over the consecutive ranges of
    the axis. Each result is exactly that Slice of the input, and the Device
    fuses each Slice into its readers. Other axes may be dynamic.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def DecomposeONNXDepthwiseConvPass : Pass<"udoncl-decompose-onnx-depthwise-conv", "mlir::ModuleOp"> {
  let summary = "Rewrite a depthwise 1-D ONNX Conv into Slices, products and sums";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. A Conv of
    X[N, C, L] with a constant weight W[C, 1, K], group C, no pads and unit
    strides and dilations computes Y[n, c, t] = sum_k X[n, c, t + k] *
    W[c, 0, k] (+ B[c]). It becomes K Slices of X along the length axis,
    each multiplied by the weight column W[:, 0, k] as a [C, 1] constant,
    added in ascending k, plus the bias as a [C, 1] constant. The Device
    fuses them into one pointwise kernel.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def DecomposeONNXRotaryEmbeddingPass : Pass<"udoncl-decompose-onnx-rotary-embedding", "mlir::ModuleOp"> {
  let summary = "Rewrite com.microsoft::RotaryEmbedding into its rotate-half form";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. A
    non-interleaved, full-dimension RotaryEmbedding of X[B, S, N * H] with
    position ids [B, S] and caches [P, H / 2] becomes, on the [B, S, N, H]
    view of X, X * concat(cos, cos) + concat(-X[..., H/2:], X[..., :H/2]) *
    concat(sin, sin), with cos and sin the Gather of the cache rows of the
    position ids (ONNX Runtime RunRotaryEmbedding element for element). The
    cache rows are gathered once per cache and position ids and shared by
    all rotations; the rest fuses like the rotary of a Llama export.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def DecomposeONNXGroupQueryAttentionPass : Pass<"udoncl-decompose-onnx-group-query-attention", "mlir::ModuleOp"> {
  let summary = "Rewrite one-position GroupQueryAttention under the all-ones mask contract";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. A
    com.microsoft::GroupQueryAttention without rotary, local window,
    softcap or attention bias, of one new position (S = 1), whose seqlens_k
    is Cast(ReduceSum(mask, 1) - 1) and total_sequence_length
    Cast(mask.shape[1]) of one graph-input mask whose extent is the past
    extent + 1, attends to every position of Concat(past, new) when the mask
    is all ones, which is the contract of a Host that binds it (the
    TinyLlama Hosts do). It then becomes presents Concat(past, new) along
    the sequence axis, query heads first, key and value heads repeated for
    their query groups (Unsqueeze, Expand, Reshape), MatMul(Q, K^T * scale),
    Softmax and MatMul with V, as a Llama export spells attention out. The
    mask values are not read.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def UpgradeONNXResizePass : Pass<"udoncl-upgrade-onnx-resize", "mlir::ModuleOp"> {
  let summary = "Rewrite the Resize of opsets 13 and 18 as the opset 19 Resize";
  let description = [{
    ONNX-MLIR infers the shape of the opset 19 Resize (onnx.Resize) only;
    the Resize of an opset 13 to 18 model imports as onnx.ResizeV13 or
    onnx.ResizeV18 and keeps an unranked result. Each becomes onnx.Resize
    with the same operands (X, roi, scales, sizes) and attributes. Resize 13
    lacks antialias, axes and keep_aspect_ratio_policy; it gets antialias 0,
    no axes and keep_aspect_ratio_policy "stretch", which is what it
    computes. This is ONNX-MLIR's ResizeV13Pattern and ResizeV18Pattern
    (Decompose.td), without the rest of its decomposition pass.

    The Resize of opsets 10 and 11 stays: opset 11 has a coordinate
    transformation mode opset 19 removed (tf_half_pixel_for_nn) and opset
    10 has another signature. Runs before shape inference.
  }];
}
def NormalizeONNXGatherIndicesPass : Pass<"udoncl-normalize-onnx-gather-indices", "mlir::ModuleOp"> {
  let summary = "Make the negative constant indices of ONNX Gather non-negative";
  let description = [{
    A negative Gather index counts back from the end of the gathered axis:
    it is index + extent. When the indices are a constant and the extent of
    the axis is static, a Gather with a negative index in
    [-extent, extent) gets a new constant of the non-negative indices.
    Indices outside that range, indices computed at run time and axes of
    unknown extent are left as they are.

    ONNX-MLIR's shape simplification (simplify-shape-related-ops-onnx)
    passes Gather(Shape(x), indices) through to the dims of x, but
    normalizes a negative index with the rank of the 1-D shape tensor
    (always one) instead of its length (fixed upstream after the pinned
    release, onnx/onnx-mlir#3627). Running this pass after shape inference
    and before that simplification gives it non-negative indices only.
  }];
}
def CheckONNXReshapeShapeOperandsPass : Pass<"udoncl-check-onnx-reshape-shape-operands", "mlir::ModuleOp"> {
  let summary = "Reject an ONNX Reshape whose shape operand never has a known length";
  let description = [{
    The output rank of Reshape is the length of its 1-D shape operand.
    ONNX-MLIR's Reshape shape inference reads that length without checking
    that it is known when the data is ranked, and crashes when it is not.
    Before shape inference this pass rejects, with a diagnostic, a Reshape
    whose shape operand is a graph input without a static length, or the
    Shape of a graph input of unknown rank: no inference gives those a
    length (specializing the input's shape does). A shape operand computed
    by other operations is left to shape inference.
  }];
}
def RaiseArithConstantsToONNXPass : Pass<"udoncl-raise-arith-constants-to-onnx", "mlir::ModuleOp"> {
  let summary = "Turn tensor arith.constant operations into onnx.Constant";
  let description = [{
    udoncl-infer-onnx-shapes folds statically known values into
    arith.constant. ONNX-MLIR's constant propagation and shape inference
    read only onnx.Constant as a constant, so a Sqrt or Div of such a value
    stayed in the graph and an Expand by such a shape kept a dynamic result.
    Every arith.constant of a ranked tensor with dense elements becomes an
    onnx.Constant of the same value and type; scalar constants stay. Runs
    before ONNX-MLIR's shape inference and constant propagation.
  }];
}
def SimplifyONNXShapesToFixedPointPass : Pass<"udoncl-simplify-onnx-shapes-to-fixed-point", "mlir::ModuleOp"> {
  let summary = "Repeat ONNX shape inference and shape simplification until nothing changes";
  let description = [{
    ONNX-MLIR's simplify-shape-related-ops-onnx alternates its shape
    simplification, constant propagation and shape inference three times,
    which types a value whose shape comes from a Shape of a value typed in
    the same round only three links deep: a chain of group normalizations
    (Reshape(x, Shape(y)) after Reshape) keeps unknown extents behind it.

    A round runs ONNX-MLIR shape inference, udoncl-normalize-onnx-gather-
    indices, simplify-shape-related-ops-onnx and constprop-onnx. Rounds
    repeat until the module prints the same before and after a round (large
    constants elided). A module that still changes after max-rounds rounds
    is reported as an error.
  }];
  let options = [
    Option<"maxRounds", "max-rounds", "unsigned", "64",
           "Rounds after which a module that still changes is an error">,
  ];
}
def DecomposeONNXConvBiasPass : Pass<"udoncl-decompose-onnx-conv-bias", "mlir::ModuleOp"> {
  let summary = "Split the bias of an ONNX Conv into an Add after it";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. ONNX
    Conv(X, W, B) adds B[m] to every element of output channel m. The UdonDNN
    convolution contract (cudnnConvolutionForward) has no bias; PyTorch adds
    it after the convolution with ATen add of the bias reshaped to
    [M, 1, ..., 1]. The Conv loses its bias input, and an ONNX Add of the
    bias as an [M, 1, ..., 1] tensor (a constant, or a Reshape of a run-time
    bias) follows it, so the bias is an UdonATen Add.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def FoldONNXReduceMeanAxesPass : Pass<"udoncl-fold-onnx-reduce-mean-axes", "mlir::ModuleOp"> {
  let summary = "Write an opset 18 ReduceMean with constant axes as ReduceMeanV13";
  let description = [{
    Opset 18 ReduceMean takes its axes as an input. With constant or absent
    axes it is the identity (empty axes with noop_with_empty_axes = 1) or
    the opset 13 ReduceMean with the axes as its attribute (absent or empty
    axes: every axis), which the Host graph lowers. Axes computed at run
    time stay an input, and graph validation rejects them.
  }];
}
def SplitONNXOversizedBatchedProductsPass : Pass<"udoncl-split-onnx-oversized-batched-products", "mlir::ModuleOp"> {
  let summary = "Compute a batched product beyond one Device buffer in batch chunks";
  let description = [{
    Runs on statically shaped ONNX graphs. A batched MatMul whose result is
    larger than one Device buffer (8192 x 8192 words), read by a chain of
    operations that treat its leading (batch) axes independently (per
    element operations whose other operand varies along all of them or
    broadcasts along all of them, and a Softmax over a trailing axis) and
    ending in a MatMul whose result fits, is computed in chunks of its
    flattened leading axes: as many (batch, head) pairs of attention scores
    as one buffer holds. Each operand that varies along the leading axes is
    reshaped to [batches, ...] and sliced per chunk, the chain is repeated
    per chunk, and the chunk results are concatenated in order, two at a
    time, and reshaped back. Each chunk computes exactly what the whole chain computes for its
    batches.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [
    Option<"deviceCostBudget", "device-cost-budget", "int64_t", "0",
           "Estimate compact query-row blocks for an explicit Unity target budget">,
    Option<"emitLoopPlans", "emit-loop-plans", "bool", "false",
           "Preserve eligible query tiles as compact Host loop plans">,
    Option<"fragmentWeight", "fragment-weight", "int64_t", "16",
           "Device work units charged per fragment">,
    Option<"deviceTexelFormat", "device-texel-format", "std::string", "\"rgba8_unorm\"",
           "Physical Device texel format for the target">,
  ];
}
def DecomposeONNXGemmPass : Pass<"udoncl-decompose-onnx-gemm", "mlir::ModuleOp"> {
  let summary = "Write an ONNX Gemm as MatMul, Mul and Add";
  let description = [{
    Runs on ranked ONNX graphs after udoncl-infer-onnx-shapes. ONNX
    Gemm(A, B, C) of f32 matrices is alpha * op(A) op(B) + beta * C with C
    broadcast unidirectionally to [M, N]; PyTorch exports a Linear layer as
    Gemm with transB = 1 and a 1-D bias. It becomes an ONNX MatMul of op(A)
    and op(B) (the transpose of a constant is folded; a run-time one is an
    ONNX Transpose), an ONNX Mul by alpha when alpha is not 1, and an ONNX
    Add of C (of beta * C, folded for a constant C, when beta is not 1).
    The product then has every MatMul path, library or synthesized, and the
    bias is an UdonATen Add that fuses with its readers.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def SimplifyONNXEmptyConcatPass : Pass<"udoncl-simplify-onnx-empty-concat", "mlir::ModuleOp"> {
  let summary = "Remove statically empty operands from ONNX Concat operations";
}
def SimplifyONNXViewsPass : Pass<"udoncl-simplify-onnx-views", "mlir::ModuleOp"> {
  let summary = "Remove ONNX view operations that keep the row-major element order";
  let description = [{
    Runs on statically shaped ONNX graphs. A Transpose that only moves unit
    dimensions becomes a Reshape, and a unit-step Slice or an Expand whose
    result shape equals its input shape is replaced by its input. The Host
    planner aliases a Reshape to its operand, so none of these views costs a
    Device dispatch or a buffer.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def FoldONNXRepeatedMatMulOperandPass : Pass<"udoncl-fold-onnx-repeated-matmul-operand", "mlir::ModuleOp"> {
  let summary = "Fold a MatMul right operand repeated by Expand into the left operand rows";
  let description = [{
    Runs on statically shaped ONNX graphs. When the right operand of a MatMul
    is Reshape(Expand(X)) with X[P..., G, 1, K, N] expanded to
    [P..., G, R, K, N] and reshaped to [P..., G*R, K, N], the R left matrices
    of each group multiply the same matrix. The MatMul becomes one over X
    whose left matrices are those R matrices stacked as rows,
    MatMul(A[P..., G, R*M, K], X[P..., G, K, N]), reshaped back to the
    original result. Every element is the same dot product, and the repeated
    operand is never materialized.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}
def MergeONNXSiblingMatMulNBitsPass : Pass<"udoncl-merge-onnx-sibling-matmulnbits", "mlir::ModuleOp"> {
  let summary = "Merge MatMulNBits nodes that read the same activation into one node";
  let description = [{
    Runs on statically shaped ONNX graphs whose weights are constants. Every
    output column n of com.microsoft::MatMulNBits is computed from row n of
    its packed weights and scales alone, so readers of one activation with
    equal K, bits, block size and other attributes, constant weights and no
    zero points, group index or bias become one node over the concatenated
    rows, followed by one Slice of its last axis per original result. Each
    column is computed from the same operands in the same order as before.
    Groups form in program order and stay within `max-result-words` result
    elements, the largest tensor a Device Slice reads.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [
    Option<"maxResultWords", "max-result-words", "int64_t",
           /*default=*/"16384",
           "Largest number of result elements of a merged node">
  ];
}
def ValidateONNXHostGraphPass : Pass<"udoncl-validate-onnx-host-graph", "mlir::ModuleOp"> {
  let summary = "Validate the portable ONNX Host graph before materialization";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def PlanONNXHostGraphPass : Pass<"udoncl-plan-onnx-host-graph", "mlir::ModuleOp"> {
  let summary = "Plan ONNX Host storage and backend selection before materialization";
  let description = [{
    Records `udoncl.onnx_host_plan` on the module: whether the Device runs the
    whole graph, the fusion group of every node (`device_fusion_roots`, the
    node whose dispatch computes it) and the buffer of every tensor. Every
    later pass reads these decisions from the plan, so they agree on which
    nodes have a dispatch and which results have a buffer.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
  let options = [
    Option<"fuseDeviceNodes", "fuse-device-nodes", "bool", /*default=*/"true",
           "Fuse trees of per-element and re-indexing Device nodes into one "
           "synthesized kernel each">
  ];
}
def MaterializeONNXHostGlobalsPass : Pass<"udoncl-materialize-onnx-host-globals", "mlir::ModuleOp"> {
  let summary = "Materialize planned ONNX Host global storage without consuming the source graph";
  let description = [{
    Creates the Host globals of the planned graph, its model registry
    storage among them. `model-name` is the name udononnxCreateSession
    names the model by: the registry's model name, recorded in
    `udoncl.onnx_model_name`. It is not empty and has no NUL.
  }];
  let options = [
    Option<"modelName", "model-name", "std::string", /*default=*/"\"model\"",
           "The name udononnxCreateSession names the model by">
  ];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::LLVM::LLVMDialect"];
}
def MaterializeONNXHostModelRegistryPass : Pass<"udoncl-materialize-onnx-host-model-registry", "mlir::ModuleOp"> {
  let summary = "Materialize the planned ONNX Host model registry and descriptor accessors";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def AttachONNXHostMetadataPass : Pass<"udoncl-attach-onnx-host-metadata", "mlir::ModuleOp"> {
  let summary = "Attach planned ONNX Host binding, Device graph, and capacity metadata";
}
def FinalizeONNXHostPass : Pass<"udoncl-finalize-onnx-host", "mlir::ModuleOp"> {
  let summary = "Lower portable ONNX library calls to the Udon Host ABI and session exports";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect", "mlir::gpu::GPUDialect", "mlir::LLVM::LLVMDialect", "mlir::math::MathDialect", "mlir::memref::MemRefDialect", "mlir::scf::SCFDialect"];
}
def CleanupONNXHostSourcePass : Pass<"udoncl-cleanup-onnx-host-source", "mlir::ModuleOp"> {
  let summary = "Erase finalized ONNX Host source symbols while preserving unrelated symbols";
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def EmitONNXHostMetadataPass : Pass<"udoncl-emit-onnx-host-metadata", "mlir::ModuleOp"> {
  let summary = "Write compact compiler-owned ONNX Host artifact metadata";
  let options = [
    Option<"outputPath", "output", "std::string", /*default=*/"",
           "Metadata JSON output path">
  ];
}
def SubstituteRuntimeIntrinsicsPass : Pass<"vrc-substitute-runtime-intrinsics", "mlir::ModuleOp"> {
  let summary = "Replace typed __vrc_* calls after UdonHL construction; preserve C runtime ownership";
  let dependentDialects = ["::vrc::vrc::VRCDialect"];
}
def LowerOpenCLAOTIntrinsicsPass : Pass<"vrc-lower-opencl-aot-intrinsics", "mlir::ModuleOp"> {
  let summary = "Recover the linked OpenCL AOT runtime backend ABI as typed VRC operations";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect", "mlir::arith::ArithDialect"];
}
def AttachHostAnnotationsPass : Pass<"vrc-attach-host-annotations", "mlir::ModuleOp"> {
  let summary = "Attach the UdonCL source annotations of a recovered Host to its symbols";
  let description = [{
    Consumes the `udoncl.host_annotations` module attribute, which udonclc
    builds from the annotations of the linked Host LLVM module before it is
    imported (<udoncl/export.h>), and marks the recovered symbols:
    `exports` -> `udoncl.export`, `while_busy` -> `udoncl.export_while_busy`,
    `constructors` -> `udoncl.static_constructor`, `destructors` ->
    `udoncl.static_destructor`, and `parameter_names` ->
    `udoncl.parameter_names` on a function whose argument count still
    matches, and `public` (UDONCL_PUBLIC variables) -> `udoncl.public` with
    the element type ("float32", "int32" or "int64") on the `udonhl.global`.
    The UDONCL_PROGRAM name (`program`) becomes the `udoncl.program` module
    attribute. A named function or variable that recovery lost is an error.
  }];
  let dependentDialects = ["mlir::func::FuncDialect", "::vrc::udonhl::UdonHLDialect"];
}
def AttachDeviceResourceOperandContractsPass : Pass<"vrc-attach-device-resource-operand-contracts", "mlir::ModuleOp"> {
  let summary = "Declare the Device buffer operands of the runtime entry points";
  let description = [{
    Marks each external UdonBLAS/UdonDNN/UdonATen/UdonONNX
    `__vrc_enqueue_*_device_args` entry point, and each user OpenCL C kernel
    entry point `__vrc_enqueue_user_<id>_<buffers>_<kernel>`, with
    `vrc.device_resource_operands`: its leading buffer arguments, the last
    one written, so the static resource analysis follows them.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def UnrollStaticResourceLoopsPass : Pass<"vrc-unroll-static-resource-loops", "mlir::ModuleOp"> {
  let summary = "Fully unroll constant-trip CFG loops that create or bind Device resources";
  let description = [{
    A loop that creates a Device resource on every iteration
    (clCreateBuffer, udonclCreateBufferForQueue, udonclDeviceBufferCreate,
    or a call to a function that may) has one allocation context per
    iteration; a loop that binds Device buffers to ONNX graph inputs or
    outputs (udononnxBindInput, udononnxBindOutput, or a call to a function
    that may) names one tensor per iteration; a loop that releases Device
    buffers (clReleaseMemObject, or a call to a function that may) releases
    one known buffer per iteration. When it is a natural single-latch CFG loop entered from one
    preheader whose exit is decided by an integer induction variable with a
    constant start, a constant step and a comparison against constants, and
    no value of it is used outside it except through its exit edges, this
    pass replaces it by one copy of its blocks per iteration with the
    induction variable a constant, innermost loops first, and canonicalizes
    the function. A loop of more than `maximum-trip-count` iterations, or
    any other loop, is left for static Device resource discovery to reject.
  }];
  let options = [
    Option<"maximumTripCount", "maximum-trip-count", "int64_t", /*default=*/"64",
           "Largest iteration count a loop is unrolled for">
  ];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def FoldConstantHostTablesPass : Pass<"vrc-fold-constant-host-tables", "mlir::ModuleOp"> {
  let summary = "Fold pointer loads from constant Host tables";
  let description = [{
    A `constant` udonhl.global is never written. A load of a pointer word
    from it at a constant byte offset (its address, moved by constant
    `udonhl.ptr_add` offsets) is replaced by the initializer of that word:
    the `udonhl.address_of` of the global its relocation names (plus the
    addend), or the integer its bytes hold. A word whose relocation names a
    Unity buffer token is left alone. Run after constant-trip loops are
    unrolled, a loop over a constant table of strings or of global addresses
    thereby names one object per iteration.
  }];
  let statistics = [
    Statistic<"foldedLoads", "folded-loads", "Pointer loads replaced by their initializer">
  ];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect"];
}
def LinkONNXHostsPass : Pass<"vrc-link-onnx-hosts", "mlir::ModuleOp"> {
  let summary = "Link the ONNX Hosts of several models into one Host";
  let description = [{
    Links the finalized ONNX Hosts nested in the module, one
    `builtin.module` with `udoncl.onnx_binding` per model, into the module
    itself. One Host moves in unchanged. Of several, model k (in order)
    gets graph_id k:

    - its function definitions, internal globals, kernel `gpu.module`s and
      the declarations of their synthesized dispatches
      (`vrc.synthesized_dispatch`) take the suffix `__<model name>`; the
      external declarations the Hosts share are kept once and must agree;
    - its registry entry (`__udon_onnx_model_storage`) records graph_id k;
    - its static tensors follow those of the models before it, and each
      record of `udoncl.static_tensors` keeps the model and the id its bytes
      come from (`source_model`, `source_id`);
    - udononnxGeneratedGetModelCount returns the number of models, and
      udononnxGeneratedGetModel, Create, BindMemory, Run and Dispose
      dispatch graph_id (the index for GetModel) with direct calls of that
      model's function with graph_id 0; another graph_id is
      UDONONNX_STATUS_INVALID_VALUE.

    The module attributes combine: `udoncl.onnx_bindings` lists the bindings
    with their `model_index`, mutable handle capacities add up and their
    buffer sizes follow one another, operator counts add up, the device
    graph flag holds when it holds for every model, and the unsupported
    operators are united. `udoncl.onnx_model_name` and the frontend's
    `udoncl.dimension_bounds` are per model and dropped. Any other module
    attribute is an error.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def ResolveONNXModelNamesPass : Pass<"vrc-resolve-onnx-model-names", "mlir::ModuleOp"> {
  let summary = "Fold the constant model names of UdonONNX sessions into model indices";
  let description = [{
    In a module with ONNX binding metadata (`udoncl.onnx_binding`, whose
    `model_name` and `model_index` name the model the Host compiles), every
    `udononnxCreateSession(context, queue, model, session)` call whose model
    is the address of a constant NUL-terminated byte global (moved by
    constant byte offsets) becomes
    `udononnxCreateSessionAt(context, queue, index, session)` with the index
    of the model of that name, so no model is looked up at run time. A Host
    of several models (`udoncl.onnx_bindings`, vrc-link-onnx-hosts) names
    every model there.

    A model name that is not known at compile time and a name no model has
    are errors at the call that list the models' names. A module without
    ONNX binding metadata is unchanged.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def SpecializeONNXSessionConstructorsPass
    : Pass<"vrc-specialize-onnx-session-constructors", "mlir::ModuleOp"> {
  let summary = "Specialize linked ONNX constructors for statically named sessions";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def ResolveONNXTensorNamesPass : Pass<"vrc-resolve-onnx-tensor-names", "mlir::ModuleOp"> {
  let summary = "Fold the constant tensor names of UdonONNX binds into graph indices";
  let description = [{
    In a module with ONNX binding metadata (`udoncl.onnx_binding`), every
    `udononnxBindInput(session, name, memory, rank, dims, buffer_dims)` and
    `udononnxBindOutput(...)` call whose name is the address of a constant
    NUL-terminated byte global (moved by constant byte offsets) becomes
    `udononnxBindInputAt(session, model, index, memory, rank, dims,
    buffer_dims)` or `udononnxBindOutputAt(...)` with the index of that
    graph input or output instead of the name, so the static Device resource
    analysis sees which session slot each bind writes. Every
    `udononnxRun(session)` and `udononnxReleaseSession(session)` becomes
    `udononnxRunAt(session, model)` and
    `udononnxReleaseSessionAt(session, model)`. `model` is the constant
    `model_index` of the binding, the graph id of the session's model, so
    every generated dispatcher a session reaches is known at compile time.

    In a Host of several models (`udoncl.onnx_bindings`) the model of a
    session is found by the Host points-to analysis: the session is loaded
    from a variable that only the `udononnxCreateSessionAt` of one model
    creates sessions into, and binds that model's tensors. A session of no
    such variable, and sessions of two models created into one variable,
    are errors.

    A name that is not known at compile time, a name the graph has no input
    (output) of, the name of an output given to udononnxBindInput (or the
    reverse) and a run or release of other than one session are errors at
    the call; a binding without a model index is an error. A module without
    ONNX binding metadata is unchanged.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def DiscoverStaticDeviceResourcesPass : Pass<"vrc-discover-static-device-resources", "mlir::ModuleOp"> {
  let summary = "Discover deterministic OpenCL allocation contexts without lowering them";
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::cf::ControlFlowDialect", "mlir::scf::SCFDialect"];
}
def PlanStaticDeviceResourceContextSpecializationPass : Pass<"vrc-plan-static-device-resource-context-specialization", "mlir::ModuleOp"> {
  let summary = "Plan context specialization for shared static allocation sites";
}
def SpecializeStaticAllocationContextsPass : Pass<"vrc-specialize-static-allocation-contexts", "mlir::ModuleOp"> {
  let summary = "Clone root-distinct internal allocation paths into singleton contexts";
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def InferStaticDeviceResourceRequirementsPass : Pass<"vrc-infer-static-device-resource-requirements", "mlir::ModuleOp"> {
  let summary = "Infer keyed capacity and memory requirements for static allocation contexts";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def PlanHostDeviceHandlesPass : Pass<"vrc-plan-host-device-handles", "mlir::ModuleOp"> {
  let summary = "Plan one OpenCL buffer handle per static allocation context";
  let description = [{
    Static Device resource discovery gives every allocation the Host may make
    its own allocation context, one per unrolled loop iteration and per call
    path, and each context is live at most once. The OpenCL runtime of a
    Unity library therefore needs exactly one buffer handle per context.

    The pass records that plan as `vrc.host_device_handle_plan`: `handles`
    is the number of contexts of `vrc.static_device_resource_discovery`, and
    `buffer_bytes` has the capacity
    vrc-infer-static-device-resource-requirements inferred for each of them,
    in context order:

    ```mlir
    vrc.host_device_handle_plan = {buffer_bytes = array<i64: 128, 128>,
                                   handles = 2 : i64}
    ```

    It runs after vrc-infer-static-device-resource-requirements
    (`vrc-plan-host-device-handle-pipeline`); udonclc writes the plan of a C
    Host as the extra buffers of its Host buffer plan.
  }];
}
def PropagateDeviceResourceProvenancePass : Pass<"vrc-propagate-device-resource-provenance", "mlir::ModuleOp"> {
  let summary = "Propagate context-sensitive static device resource identities through Host SSA";
  let description = [{
    Also records, as `vrc.static_device_global_cell_provenance`, the
    allocation identities every tracked Host global cell may hold: the union
    over all writes and call contexts, whether it may be null and whether it
    may hold an unknown handle.

    A tracked cell is an internal, zero-initialized `cl_mem` global, or one
    element of an internal, zero-initialized array of `cl_mem` whose every
    use is a whole element at a constant byte offset (once the loops over it
    are unrolled); an element's entry has its byte `offset`. A resource
    stored in a `cl_mem` array that is also indexed at a run-time index or
    accessed partially is an error naming the array.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect", "mlir::cf::ControlFlowDialect", "mlir::arith::ArithDialect", "mlir::memref::MemRefDialect", "mlir::scf::SCFDialect"];
}
def PlanAssignedUnityBufferLayoutPass : Pass<"vrc-plan-assigned-unity-buffer-layout", "mlir::ModuleOp"> {
  let summary = "Plan the Unity buffers of a Host whose Device buffers are already assigned";
  let description = [{
    For a module whose static Device resource lowering is not applied (it
    has no allocation to assess), that allocates no Device buffer and that
    names its buffers with `vrc.assigned_buffer` (for
    example hand-written Host MLIR), records the textures those operations
    name as an applied static lowering (a lowering that applied with no
    buffer to lay out counts as not applied): `vrc.static_unity_buffer_layout_plan`
    lists one private persistent buffer per texture, and the readiness is
    applied. The textures must be numbered densely from 1 and rgba8_unorm,
    and each must have one resource, capacity and format.
  }];
}
def ApplyHostBufferPlanPass : Pass<"vrc-apply-host-buffer-plan", "mlir::ModuleOp"> {
  let summary = "Add the Device buffers of the Host buffer plan to the ONNX mutable handle capacity";
  let description = [{
    The Host buffer plan (`udonclc --plan-host-buffer-capacity`) sizes the
    OpenCL runtime's handle pool of a Unity library: the
    `base_capacity` handles of its ONNX Host, then one Device buffer of
    `extra_buffer_bytes` per allocation of its C Host. udonclc reads the plan
    file into `vrc.host_buffer_plan`:

    ```mlir
    vrc.host_buffer_plan = {base_capacity = 3 : i64,
                            extra_buffer_bytes = [3136 : i64, 40 : i64],
                            path = "host-buffer-plan.json",
                            schema_version = 1 : i64, total_capacity = 5 : i64}
    ```

    The pass checks that the plan is consistent with the ONNX capacity of the
    module (`udoncl.mutable_handle_capacity` equals `base_capacity` and has
    one entry of `udoncl.mutable_buffer_bytes` per handle, and
    `total_capacity` is the base plus the extra buffers) and appends the
    extra buffers: `udoncl.mutable_handle_capacity` becomes
    `total_capacity` and `udoncl.mutable_buffer_bytes` gets the extra byte
    sizes. Every extra byte size is positive. A module without ONNX capacity
    attributes (a Unity library without an ONNX Host) has a base of 0 and
    gets both attributes.

    A module without `vrc.host_buffer_plan` is unchanged. The plan stays on
    the module.
  }];
}
def VerifyHostDeviceHandleCapacityPass : Pass<"vrc-verify-host-device-handle-capacity", "mlir::ModuleOp"> {
  let summary = "Verify that the OpenCL runtime has a buffer handle per allocation context";
  let description = [{
    Every static allocation context of a Unity Host is live at most once,
    so the OpenCL runtime the library compiles needs one buffer handle per
    context of `vrc.static_device_resource_discovery`. The pass reports an
    error, naming both numbers and the Host buffer plan
    (`vrc.host_buffer_plan`), when `udoncl.mutable_handle_capacity` is
    smaller: a plan that ever undercounts is a compile error, not a
    CL_OUT_OF_RESOURCES at run time.

    It runs in the main compile after vrc-apply-host-buffer-plan. A module
    without a handle capacity or without discovered contexts is not checked.
  }];
}
def DeriveONNXUnityBuffersPass : Pass<"vrc-derive-onnx-unity-buffers", "mlir::ModuleOp"> {
  let summary = "Derive the Unity buffers of an ONNX Host from its execution plan";
  let description = [{
    The ONNX execution plan of an ONNX Host (a module with
    `udoncl.onnx_binding`, or `udoncl.onnx_bindings` of several models)
    fixes every Device buffer of the Host: buffer ids
    1 to `udoncl.mutable_handle_capacity` with the capacities of
    `udoncl.mutable_buffer_bytes` (the planned ONNX buffers, then the ones
    the Host buffer plan adds for the user C Host). The pass records them in
    `vrc.onnx_unity_buffers`, in id order: one dictionary per buffer with its
    `id`, `name` and `byte_size`.

    Every buffer is private and named `private_<id>`: a Host exposes a
    graph tensor by binding a UDONCL_PUBLIC buffer of its own to it.

    A module without ONNX binding metadata gets no description. A
    description from an earlier run is replaced.
  }];
}
def ClassifyAnnotatedPublicDeviceResourcesPass : Pass<"vrc-classify-annotated-public-device-resources", "mlir::ModuleOp"> {
  let summary = "Classify the Device buffers of UDONCL_PUBLIC Host variables";
  let description = [{
    Resolves every `udonhl.global` marked `udoncl.public` (a UDONCL_PUBLIC
    variable) at compile time to the one allocation context it holds,
    from `vrc.static_device_global_cell_provenance`; the variable may also be
    null. Its clCreateBuffer flags give its direction: CL_MEM_READ_ONLY is an
    input U# writes, CL_MEM_WRITE_ONLY an output U# reads, CL_MEM_READ_WRITE
    an inout U# both writes and reads, and the public index is the ordinal
    of the variable among those of its direction in declaration order. A
    variable that holds no tracked buffer, one of unknown origin, the
    buffers of several allocation contexts or the buffer of another public
    variable, and a buffer both CL_MEM_READ_ONLY and CL_MEM_WRITE_ONLY, are
    errors. The bindings are appended to
    `vrc.static_device_resource_public_bindings`, and their resources listed
    in `vrc.static_declared_public_resources`: they need no configured Unity
    buffer.
  }];
}
def VerifyONNXSessionBindingsPass : Pass<"vrc-verify-onnx-session-bindings", "mlir::ModuleOp"> {
  let summary = "Verify the Device buffers a UdonONNX session binds";
  let description = [{
    In a module with ONNX binding metadata (`udoncl.onnx_binding`) that uses
    the UdonONNX session API (calls udononnxRunAt, udononnxBindInputAt or
    udononnxBindOutputAt), reads what the generated memory cell of each
    graph input and output (`__udon_onnx_bound_{input,output}_<index>`, with
    the suffix `__<model name>` of its model in a Host of several models,
    each checked with the calls naming it) may hold from `vrc.static_device_global_cell_provenance` and requires, for
    each tensor:

    - a bind, when the Host runs the graph (udononnxRun);
    - exactly one Device buffer, of one known allocation context;
    - a static capacity (`vrc.static_device_resource_requirements`) of at
      least the tensor's logical bytes;
    - the tensor's element type, when a UDONCL_PUBLIC variable holds the
      buffer.

    A bind call with a constant rank or constant dimensions must also bind
    the model's. Each violation is an error naming the tensor. On success the
    pass records `vrc.onnx_session_bindings`: per bound tensor its `access`,
    `index`, `tensor` name, `resource_id` and, when a UDONCL_PUBLIC variable
    holds the buffer, `host_variable`; in a Host of several models also its
    `model`. Run after vrc-propagate-device-resource-provenance.
  }];
}
def ClassifyStaticPublicDeviceResourcesPass : Pass<"vrc-classify-static-public-device-resources", "mlir::ModuleOp"> {
  let summary = "Classify frontend-declared public resources from generic allocation provenance";
}
def AnalyzeStaticDeviceResourcePersistencePass : Pass<"vrc-analyze-static-device-resource-persistence", "mlir::ModuleOp"> {
  let summary = "Classify static allocation identities that must survive an exported Host call";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def BuildStaticDeviceResourceInventoryPass : Pass<"vrc-build-static-device-resource-inventory", "mlir::ModuleOp"> {
  let summary = "Merge keyed allocation requirements, persistence and optional public bindings";
}
def SpecializeStaticDispatchFunctionsPass : Pass<"vrc-specialize-static-dispatch-functions", "mlir::ModuleOp"> {
  let summary = "Clone a dispatching function per static buffers of its callers";
  let description = [{
    A Device dispatch whose buffers are arguments of its function (the
    enqueue entry point of an OpenCL user kernel) binds the buffers its
    callers pass. When its direct callers pass different static buffers
    (one kernel launched on two buffers), the function is cloned for every
    further combination of buffers, and the callers of that combination call
    the clone, so every dispatch site has one static binding and its own
    dispatch material. The resource provenance of every caller must name one
    allocation for each dispatched argument; otherwise the function is left
    alone and vrc-resolve-static-kernel-bindings reports it.

    A launch inside a Host helper on a buffer the helper is passed
    (`void f(cl_mem m) { ... launch on m ... }`) names a different buffer on
    every call path through the helper. Before the dispatching functions,
    the private functions between such launches and the roots are visited
    callers first: a function is cloned for every further combination of
    allocations its call sites give those launches, and the resource
    provenance inside each copy keeps only the cases of the call paths
    through the call sites that call it.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def ResolveStaticKernelBindingsPass : Pass<"vrc-resolve-static-kernel-bindings", "mlir::ModuleOp"> {
  let summary = "Capture immutable call-by-value Device dispatch bindings";
  let description = [{
    Records the static resource of every Device dispatch operand. First it
    folds each equality comparison of two physical buffer tokens that
    dispatches use and that resolve to allocations (equal exactly when they
    are the same allocation) and erases the blocks only a folded branch
    reached, so a dispatch guarded by two bindings naming different buffers
    (the whole Concat of an in-place Concat pair) is gone where they name
    one buffer.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def ResolveStaticTransferBindingsPass : Pass<"vrc-resolve-static-transfer-bindings", "mlir::ModuleOp"> {
  let summary = "Capture context-sensitive static resources at OpenCL transfer call sites";
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def ResolveStaticPublicResourceAliasesPass : Pass<"vrc-resolve-static-public-resource-aliases", "mlir::ModuleOp"> {
  let summary = "Resolve public Device endpoints to compiler-assigned Unity Textures";
}
def ReconcileStaticUnityBuffersPass : Pass<"vrc-reconcile-static-unity-buffers", "mlir::ModuleOp"> {
  let summary = "Reconcile configured Unity buffers with resolved static public resources";
}
def PlanStaticUnityBufferLayoutPass : Pass<"vrc-plan-static-unity-buffer-layout", "mlir::ModuleOp"> {
  let summary = "Plan a canonical Unity buffer layout from keyed Texture assignments";
}
def AllocateUnityTexturesPass : Pass<"vrc-allocate-unity-textures", "mlir::ModuleOp"> {
  let summary = "Assign one deterministic Unity Texture to each keyed allocation resource";
}
def MaterializeStaticDispatchResourcesPass : Pass<"vrc-materialize-static-dispatch-resources", "mlir::ModuleOp"> {
  let summary = "Replace proven dispatch allocation operands with assigned mutable Texture resources";
  let dependentDialects = ["::vrc::vrc::VRCDialect"];
}
def MaterializeStaticTransferResourcesPass : Pass<"vrc-materialize-static-transfer-resources", "mlir::ModuleOp"> {
  let summary = "Specialize proven OpenCL buffer transfers to their assigned mutable Texture resources";
  let description = [{
    An OpenCL transfer call (clEnqueueWriteBuffer, clEnqueueReadBuffer,
    clEnqueueCopyBuffer or clEnqueueFillBuffer) whose transfer binding
    snapshot names one allocation per buffer operand in every call context
    calls a private specialization of the linked runtime transfer instead.
    In it, every typed transfer reads or writes the assigned Texture of the
    allocation its buffer argument holds rather than the run-time physical
    token. A runtime transfer no call reaches any more is erased.
  }];
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::func::FuncDialect"];
}
def MaterializeStaticLogicalBuffersPass : Pass<"vrc-materialize-static-logical-buffers", "mlir::ModuleOp"> {
  let summary = "Replace constant logical buffers with their reconciled mutable Texture resources";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect"];
}
def PlanStaticPhysicalAllocationSpecializationPass : Pass<"vrc-plan-static-physical-allocation-specialization", "mlir::ModuleOp"> {
  let summary = "Plan private call-path specialization to compiler-assigned physical buffers";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::func::FuncDialect"];
}
def SpecializeStaticPhysicalAllocationPathsPass : Pass<"vrc-specialize-static-physical-allocation-paths", "mlir::ModuleOp"> {
  let summary = "Clone planned physical allocation paths into resource-owned private functions";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::func::FuncDialect"];
}
def MaterializeStaticPhysicalAllocationsPass : Pass<"vrc-materialize-static-physical-allocations", "mlir::ModuleOp"> {
  let summary = "Replace proven resource-owned physical allocations with assigned Unity buffers";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect"];
}
def MaterializeStaticPhysicalResolvesPass : Pass<"vrc-materialize-static-physical-resolves", "mlir::ModuleOp"> {
  let summary = "Replace proven physical-buffer resolves with assigned Unity buffer tokens";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def LowerCheckedAssignedBufferResolvesPass : Pass<"vrc-lower-checked-assigned-buffer-resolves", "mlir::ModuleOp"> {
  let summary = "Lower checked assigned-buffer resolves to explicit mutable cl_mem state checks";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect"];
}
def MaterializeFixedPhysicalReleasesPass : Pass<"vrc-materialize-fixed-physical-releases", "mlir::ModuleOp"> {
  let summary = "Materialize fixed Unity pool physical releases as successful no-ops";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect"];
}
def EliminateDeadPhysicalAllocationFallbacksPass : Pass<"vrc-eliminate-dead-physical-allocation-fallbacks", "mlir::ModuleOp"> {
  let summary = "Erase unreachable private physical-allocation fallback call chains";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::func::FuncDialect"];
}
def AssessStaticUnityResourceLoweringPass : Pass<"vrc-assess-static-unity-resource-lowering", "mlir::ModuleOp"> {
  let summary = "Assess static resource operands separately from canonical Unity pool replacement";
}
def ReportStaticUnityResourceLoweringPass : Pass<"vrc-report-static-unity-resource-lowering", "mlir::ModuleOp"> {
  let summary = "Report why static Unity resource lowering is or is not applied";
  let description = [{
    Emits a remark with the state of the static Unity resource lowering
    (`vrc.static_unity_resource_lowering_readiness`) and one remark per
    blocker: a public allocation without a public alias, a configured public
    buffer no static public resource resolves, a static public resource no
    configured buffer uses, and every remaining dynamic allocation, release,
    resolve, transfer or unresolved Device operand. The module is unchanged.
  }];
}
def DescribeCanonicalUnityBuffersPass : Pass<"vrc-describe-canonical-unity-buffers", "mlir::ModuleOp"> {
  let summary = "Describe the Unity buffers of an applied static Unity resource lowering";
  let description = [{
    When `vrc.static_unity_resource_lowering_readiness` says the static Unity
    resource lowering is applied, checks the canonical layout plan
    (`vrc.static_unity_buffer_layout_plan`) and records the Unity buffers of
    the library in `vrc.canonical_unity_buffers`, in layout order: one
    dictionary per assigned Unity Texture with its `id` (the texture id),
    `name` and `byte_size` (the capacity). A public buffer also carries
    `logical_byte_size`, `element_type`, `public_access` (`input`, `output`
    or `inout`) and `public_index`, and is named after its public name, made
    a C# identifier (characters outside `[A-Za-z0-9_]` become `_`, a leading
    non-letter gets the prefix `tensor_`, and a taken name the suffix
    `_<access>_<index>`); a private buffer is `private_<id>`. Texture ids
    must be dense from one, and names and public endpoints unique.

    A public buffer whose origin the module states also carries `source`:
    `{kind = "host_variable", symbol}` for the resource of a UDONCL_PUBLIC
    Host variable (`vrc.static_declared_public_resources`), with
    `onnx_tensors` naming every graph tensor a UdonONNX session binds it to
    (`vrc.onnx_session_bindings`): one, or the input and the result of an
    in-place Concat.

    A module whose lowering is not applied gets no description. A
    description from an earlier run is replaced.
  }];
}
def DescribeUnityDeviceKernelsPass : Pass<"vrc-describe-unity-device-kernels", "mlir::ModuleOp"> {
  let summary = "Describe the library Device kernels a Unity Host dispatches";
  let description = [{
    Records in `vrc.unity_device_kernels` the `device_kernels` entries of the
    Unity library config, ordered by kernel id: one dictionary per kernel id
    that a `vrc.dispatch` of the module names, except the synthesized kernels
    (`synthesized-kernel-ids`). An entry takes the launch (`argument_kinds`,
    `global_size`, `local_size`, `global_offset` and, for a gather, `profile`
    and `words`) from the dispatch sites and the access contract
    (`input_words`, `argument_bounds`, `fragment_cost`) from the contract of
    the UdonCL Device library kernel, which holds the element limits the ONNX
    Host planner and the OpenCL AOT runtime check before they dispatch it.
    The table an axis-0 Gather reads is the one contract that grows with the
    constant scalars of its dispatch sites.

    A user OpenCL C kernel (`user-kernel-ids` with the matching
    `user-kernel-names`) has only its launch; one that reads fewer than two
    buffers is one invocation and no gather. Its `input_words` are the
    capacities of the buffers its launches (`__vrc_enqueue_user_<id>_*`
    calls) pass, by their static Device resource provenance and
    requirements, so it may read every word of them; without that
    provenance its inputs are bounded by its output words.

    Fails when a dispatched kernel id has neither a library contract nor a
    user kernel, when the dispatch sites of one kernel disagree on its
    launch, when a constant scalar of a site lies outside an argument bound
    of the contract, or when a site-derived contract meets a scalar that is
    not a compile-time constant. A description of an earlier run is
    replaced.
  }];
  let options = [
    ListOption<"synthesizedKernelIds", "synthesized-kernel-ids", "int64_t",
               "Kernel ids of the synthesized Device kernels, which have no "
               "library contract">,
    ListOption<"userKernelIds", "user-kernel-ids", "int64_t",
               "Kernel ids of the user OpenCL C kernels">,
    ListOption<"userKernelNames", "user-kernel-names", "std::string",
               "Names of the user OpenCL C kernels, in user-kernel-ids order">
  ];
}
def DescribeONNXBindingManifestPass : Pass<"vrc-describe-onnx-binding-manifest", "mlir::ModuleOp"> {
  let summary = "Describe the ONNX binding entry of a Unity library manifest";
  let description = [{
    Checks the ONNX Host metadata `udoncl.onnx_binding` and records the
    `onnx_binding` entry of the Unity library manifest in
    `vrc.onnx_binding_manifest`: the `abi`, `model_index` and `model_name`,
    the graph `inputs` and `outputs` (each with its `index`, `name`,
    `data_type`, `rank`, `dimensions`, `logical_bytes` and
    `capacity_bytes`). A Host of several models (`udoncl.onnx_bindings`)
    records an array of the entry of every model, the manifest's
    `onnx_bindings`.

    A module without ONNX binding metadata gets no description; metadata
    without one of these fields is an error. A description from an earlier
    run is replaced.
  }];
}
def RequireStaticUnityResourceLoweringPass : Pass<"vrc-require-static-unity-resource-lowering", "mlir::ModuleOp"> {
  let summary = "Require every Unity Device buffer to resolve to one assigned buffer";
  let description = [{
    Fails a module whose static Unity resource lowering
    (`vrc.static_unity_resource_lowering_readiness`) is not applied, or that
    still allocates a Device buffer without having been assessed, with an
    error that lists the blockers vrc-report-static-unity-resource-lowering
    would report. A module without Device buffers (no allocation in the IR and
    none in `vrc.static_device_resource_inventory`) passes. The error names
    the program (`udoncl.program`) when the module has one.
  }];
}
def LowerAwaitToContinuationsPass : Pass<"vrc-lower-await-to-continuations", "mlir::ModuleOp"> {
  let summary = "Split a single typed await into explicit UdonHL frame, suspend and resume blocks";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect"];
}
def LowerHostToAsyncPass : Pass<"vrc-lower-host-to-async", "mlir::ModuleOp"> {
  let summary = "Convert the may-suspend Host call graph to MLIR Async without forced inlining";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::async::AsyncDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def InsertUdonCooperativeCheckpointsPass : Pass<"vrc-insert-udon-cooperative-checkpoints", "mlir::ModuleOp"> {
  let summary = "Split long Udon-only synchronous Host regions with static cooperative checkpoints";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def ConfigureUnityExportsPass : Pass<"vrc-configure-unity-exports", "mlir::ModuleOp"> {
  let summary = "Select and name the U# exports of a Unity library Host";
  let description = [{
    The program is named by the `udoncl.program` module attribute
    (UDONCL_PROGRAM) and recorded as `vrc.program`. Every function marked
    `udoncl.export` is a U# export named after the PascalCase of its symbol,
    with parameters named after `udoncl.parameter_names` (arg<i> without
    one). A function also marked `udoncl.internal_export` (the generated ONNX
    binding) is a root of the Host but never a U# export.

    The C `__attribute__((constructor))` function (`udoncl.static_constructor`,
    at most one) becomes the static constructor; one that is not also an
    export is configured as one marked `vrc.internal_static_constructor`, so
    the analyses see it as a root. An export that is a C
    `__attribute__((destructor))` function (`udoncl.static_destructor`) is
    omitted.

    Each U# export receives `vrc.export_id`, `vrc.public_name`,
    `vrc.parameter_names` and, when marked `udoncl.export_while_busy`,
    `vrc.allowed_while_busy`; the module receives `vrc.binding_namespace`
    and `vrc.binding_class` (the `binding` names of the
    `udoncl.unity_library_config` settings udonclc attaches from
    --binding-namespace and --binding-class, by default
    `Lemolatoon.Udoncl.Generated` and `Udoncl<PascalCase program>Binding`)
    and `vrc.static_initialization`. With
    `finalize-reachability`, functions no export reaches are erased, reached
    helpers become private and the module is marked `vrc.target = "vrc-pc"`.
  }];
  let options = [
    Option<"finalizeReachability", "finalize-reachability", "bool", "true",
           "Erase unreachable functions and privatize reached helpers">
  ];
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def EvaluateHostConstructorsPass : Pass<"vrc-evaluate-host-constructors", "mlir::ModuleOp"> {
  let summary = "Evaluate static Host constructors at build time and commit their memory as initializers";
  let description = [{
    A function marked `vrc.static_constructor` has run exactly once before any
    other export of a closed-world artifact, so the Host memory it leaves is a
    function of the build. The pass interprets it over the Host IR (the MLIR
    counterpart of GlobalOpt's `llvm.global_ctors` evaluation), rewrites the
    initializer of every global it wrote, with relocations for words that
    hold an address or a Unity buffer token, and reduces its body to its
    result.

    A constructor that cannot be evaluated, or that does not return success,
    is an error at the blocking operation; nothing is committed.

    A constructor marked `vrc.internal_static_constructor` (one that is not
    also an export) leaves the exports once it has run and becomes private;
    a Device command it would leave behind for U# to run is an error.
  }];
  let options = [
    Option<"stepBudget", "step-budget", "uint64_t", "268435456",
           "Operations the evaluation of one constructor may execute">
  ];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect", "mlir::LLVM::LLVMDialect"];
}
def FoldImmutableHostMemoryPass : Pass<"vrc-fold-immutable-host-memory", "mlir::ModuleOp"> {
  let summary = "Fold loads from raw Host memory that no reachable operation can store to";
  let description = [{
    A raw global of a linked Host program is closed-world state: every store
    that can reach it is an operation of the module, or the completion of a
    readback the module issues. A load from a byte range no store can touch
    reads the initializer under every interleaving of export events and
    continuations, so it is replaced by a constant, by the address a
    relocated word names, or by the Unity buffer a token word names. A global
    nothing stores to becomes `constant`.

    The analysis is flow-insensitive and field-sensitive, in the style of
    LLVM GlobalOpt: addresses are (object, offset) sets with strided offsets,
    memory keeps what stored values may point to, and a store through an
    address the analysis lost clobbers exactly the objects whose address
    escaped it. Run it before async conversion, alternating with scalar
    simplification: a folded load can make the code holding a store
    unreachable. `vrc.immutable_host_memory` on the module reports what one
    run folded.
  }];
  let options = [
    Option<"explain", "explain", "bool", "false",
           "Print how many loads were not folded, and why, to stderr">
  ];
  let statistics = [
    Statistic<"foldedLoads", "folded-loads", "Loads replaced by their initializer">,
    Statistic<"constantGlobals", "constant-globals", "Globals proven never stored to">
  ];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect"];
}
def TestHostPointsToPass : Pass<"vrc-test-host-points-to", "mlir::ModuleOp"> {
  let summary = "Print the Host points-to analysis (test only)";
  let description = [{
    Runs the points-to analysis of Host memory (VRC/Analysis/HostPointsTo.h)
    on a UdonHL module and prints it to stdout without changing the module:
    for every function, in module order, the `(object, base + stride*i)`
    targets of the pointer of every `udonhl.load`, `udonhl.store`,
    `udonhl.memset`, `udonhl.memcpy` and `udonhl.memmove`, or `unknown`;
    then every object with its byte size, flags, store records
    `(offset, width)`, accesses `(kind, offset, width)` (`?` for a size that
    is not a constant) and the reasons of the other uses of its addresses;
    then whether some store goes through an unknown address, and the
    exposed and clobbered objects. A global is named by its
    symbol, an alloca as `@function.alloca#n`.
  }];
}
def TestSimultaneousLivenessPass : Pass<"vrc-test-simultaneous-liveness", "mlir::ModuleOp"> {
  let summary = "Print the values live at once (test only)";
  let description = [{
    Runs forEachSimultaneouslyLive (VRC/Analysis/HostStorageLiveness.h) on
    every function with a body, in module order, tracking the integer values
    in one partition and the float values in another, and prints to stdout
    without changing the module: `simultaneous-liveness @function`, then
    `pair x y` for every reported pair, sorted, and `matches
    currentlyLiveValues` when the pairs and the live values reported at each
    operation are the ones LivenessBlockInfo::currentlyLiveValues gives at
    every operation, else `differs from currentlyLiveValues`. A result is
    named by its location, a block argument as `bbN.argM`.
  }];
}
def PromoteHostGlobalsToUdonVariablesPass : Pass<"vrc-promote-host-globals-to-udon-variables", "mlir::ModuleOp"> {
  let summary = "Hold scalar Host globals whose address is unobservable in named Udon variables";
  let description = [{
    A `udonhl.global` of one i32 or pointer whose address is used only as the
    pointer of whole-object loads and stores of its own type is marked
    `vrc.udon_variable`. Its accesses become `udonhl.variable_load` and
    `udonhl.variable_store`, which name the symbol instead of an address, and
    the `udonhl.address_of` operations are erased. Scalar Udon lowering gives
    such a global a named heap slot initialized with the global's initializer
    instead of a raw heap cell.

    A global holding a managed Udon object reference (a file-scope
    `udon_string_t` or `udon_int32_array_t`, pointers of address spaces 200
    and 201) is promoted the same way and becomes a null-initialized variable
    of its Udon type (`SystemString`, `SystemInt32Array`); the byte memory of
    the raw heap cannot hold it, so one that cannot be promoted is an error
    naming the variable.

    Globals with any other address use (pointer arithmetic with a run-time
    offset, bulk memory operations, calls, comparisons, a stored address),
    with a partial or retyped access, or with an initializer the Udon
    assembler cannot spell are left in the raw heap. With
    `vrc.debug_compiler_phases` on the module the decision for every global is
    printed to stderr.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect"];
  let statistics = [
    Statistic<"numPromoted", "num-promoted", "Globals held in Udon variables">,
    Statistic<"numKeptInRawHeap", "num-kept-in-raw-heap", "Globals left in the raw heap">,
    Statistic<"numAccessesRewritten", "num-accesses-rewritten", "Loads and stores rewritten to variable accesses">
  ];
}
def ReplaceOnceHostAllocationsPass
    : Pass<"vrc-replace-once-host-allocations", "mlir::ModuleOp"> {
  let summary = "Replace once-allocations of a constant size with static objects";
  let description = [{
    Runs on a linked UdonHL Host before its static constructor is evaluated
    and before the whole-program inliner (docs/architecture/host-typed-heaps.md,
    stage 6). A `func.call` of `malloc` or `calloc` outside the allocator
    functions becomes the address of a new internal global of its size, zero
    as nano-malloc's arena (and calloc) leaves it, aligned to 8 and marked
    `vrc.host_allocation`, only when all hold:

    1. the size is a positive compile-time constant;
    2. the call runs at most once in the whole program: it is in a block
       that no cycle contains of the static constructor that is not an
       export (`vrc.internal_static_constructor`, run once at build time),
       or of a private function whose one reference is a call in such a
       block of a function that runs at most once; or it is guarded by a
       null test of an internal pointer global that starts null and that
       only the guarded store of the call's result writes, with nothing
       that may have an effect between the test and the store
       (`if (!p) p = malloc(n);`). The guard global then holds a flag
       instead of the address: the guarded store writes 1, a comparison of
       a loaded value with null stays, and every other use of a loaded
       value must dereference it (an access, an offset or a free), which is
       undefined for null and becomes the static address;
    3. the static object meets the eligibility rule of the typed heaps
       (every use of an address traced and typed), no `realloc` may receive
       it, and every `free` that may receive it can receive nothing else
       but null; such a `free` is erased, as a static object is never
       freed.

    Every other call stays a call of nano-malloc. The module attribute
    `vrc.host_allocations` lists every call with its `site`
    (`<function>:<kind><n>`), `function`, `kind`, constant `bytes`, and
    either the `object` and how it runs `once` (`static_constructor` or
    `null_guard`) or the `reason` it stays: `malloc_dynamic_size`,
    `malloc_size_out_of_range`, `malloc_not_once`, `malloc_guard_pointer_use`,
    `malloc_realloc_use`, `malloc_freed_with_other_memory`, or the reason the
    typed-heap placement would keep the object raw.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::LLVM::LLVMDialect"];
}
def SpecializeHostObjectArgumentsPass : Pass<"vrc-specialize-host-object-arguments", "mlir::ModuleOp"> {
  let summary = "Clone Host functions per combination of the objects their pointer arguments reach";
  let description = [{
    The points-to analysis of Host memory (VRC/Analysis/HostPointsTo.h) is
    context-insensitive: a function that stays out of line (a
    `UDONCL_NOINLINE` function, the printf sinks of UdonLibC) and is called
    on several objects reaches all of them through one parameter, so they
    relate (`shared_with_raw_memory`, `shared_with_other_layout`, or a
    `pointer_compare` of two objects) and stay in the raw heap. This pass
    runs right before vrc-place-host-objects and clones such a function per
    combination of its call sites: the objects each pointer argument may
    reach, or `raw` for memory the placement can never move. Each clone sees
    only one combination, and the calls inside a clone are specialized in
    turn, up to a fixed point (docs/architecture/host-typed-heaps.md, stage
    7).

    A clone is `<callee>__<tag>`, the tag naming the objects of each pointer
    argument; call sites with equal combinations share one clone. Clones are
    made only where they place an object: the clones are made on a copy of
    the module, the placement decisions of vrc-place-host-objects are
    computed on it, and a function keeps its clones only when an object of
    the combination of one of them is placed there (or when a kept clone is
    called from one of them). The kept clones are made again on a second
    copy, which replaces the module only when no object placed without
    clones stays raw with them. Clones whose call sites can share one body
    are then dropped again: all clones of a function when the original,
    called from all their call sites, places as much with fewer operations,
    and one clone when the original it rejoins keeps call sites of its own
    (at most 16 tries). A function called through a function
    pointer (`vrc.function_id`, a dispatcher), a recursive one, one that may
    suspend, an export and one whose body holds Device, async or other
    compiler-annotated operations is not cloned: its objects keep today's
    placement. At most `max-clones-per-function` clones are made of one
    function, and the clones may add at most `max-growth-percent` percent
    of the operations of the function bodies (or `growth-floor` operations,
    whichever is larger); call sites beyond either keep the original.

    The module attribute `vrc.host_function_clones` records the clones (the
    `function`, the `clone`, its `combination` of `argument` indices with
    their `objects` and `raw`, its `call_sites` as `<caller>:call<n>`, and
    its `operations`), the call sites that kept the original with a
    `reason`, the limits, and the operations of the function bodies before
    and after; vrc-lower-udonhl-to-udonasm copies it to
    `storage-report.json`. A module with no function called on several
    combinations gets no attribute.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect"];
  let options = [
    Option<"maxClonesPerFunction", "max-clones-per-function", "int64_t",
           /*default=*/"8", "Largest number of clones of one function">,
    Option<"maxGrowthPercent", "max-growth-percent", "int64_t",
           /*default=*/"25",
           "Largest growth of the operations of the function bodies, in percent">,
    Option<"growthFloor", "growth-floor", "int64_t", /*default=*/"256",
           "Operations the clones may add whatever the percentage">
  ];
  let statistics = [
    Statistic<"numClones", "num-clones", "Functions cloned for a combination of objects">,
    Statistic<"numFallbacks", "num-fallbacks", "Call sites that kept the original function">
  ];
}
def PlaceHostObjectsPass : Pass<"vrc-place-host-objects", "mlir::ModuleOp"> {
  let summary = "Move Host objects whose every access is typed out of the raw heap";
  let description = [{
    Places the Host objects (`udonhl.global` and `udonhl.alloca`) of a
    linked UdonHL program in typed heaps, from the points-to analysis of
    Host memory (VRC/Analysis/HostPointsTo.h;
    docs/architecture/host-typed-heaps.md). An object moves out of the raw
    heap only when every use of every address of it is traced and is a
    typed access, and every access that may reach it goes through an
    address that may only reach placed objects. Anything else (an escape to
    an extern or to Udon, a raw-heap contract, a va stack word, a pointer
    comparison or difference that may relate two objects or raw memory,
    any other use of `ptrtoint`, `inttoptr`, masking, an exposed or clobbered
    object, accesses of different types over the same bytes, an address
    shared with raw memory, a memory operation whose end may be a placed or
    a raw object) keeps it in the raw heap, and the reason is recorded as
    `vrc.raw_heap_reason` on the object.

    The layout is derived from the access types. An object whose every
    access is an i8 or i1 load or store (an i1 is the byte 0 or 1, as in
    the raw heap), or an end of a `udonhl.memcpy`,
    `udonhl.memmove` or `udonhl.memset` of any size, moves to the Byte heap:
    a placed object has no raw-heap address, and an address of it is its
    Byte heap address, the object's base plus the byte offset. Element 0 is
    reserved, so no object is at the null address, and a comparison of two
    addresses inside one placed object, or with null, and their difference
    keep their C result with Byte heap addresses. Accesses
    become `udonhl.byte_heap_load`, `udonhl.byte_heap_store`,
    `udonhl.byte_heap_fill` and `udonhl.byte_heap_copy` (with `raw_source`
    or `raw_destination` for an end that reaches only raw memory),
    addresses `udonhl.inttoptr` of the base, relocations naming it plain
    bytes.

    Any other object is split into partial structs: its record stride is
    the smallest period of its loads and stores at which every offset class
    is one field of one type and width, and the fields of each primitive
    type are one part, an array of structures in the Int32 heap (i32 and
    pointers), the Single heap (f32), the Byte heap (i8 and i1) or the
    UInt16 heap (i16). A field of another type (i64, f64, a handle), an
    offset class with two types
    (`inexact_element_index`), an address shared by objects of different
    layouts or fields, a memory operation that is not of whole records or
    is a nonzero memset, and a copy whose other end is raw memory or of
    another layout keep the object raw. Objects of one layout have their
    parts next to each other in each heap. An address of a split object is
    a logical byte address in a range after the Byte heap's, and every load
    or store becomes `udonhl.typed_heap_load` or `udonhl.typed_heap_store`
    (or a Byte heap access) of the element it reaches, computed from the
    multipliers of the address or, for an address the IR only gives as a
    pointer, from its quotient by the stride. A memory operation becomes one
    `udonhl.typed_heap_copy`, `udonhl.typed_heap_clear` or Byte heap copy or
    fill per part.

    The module attribute `vrc.byte_heap` describes the Byte heap: `bytes`
    its length, `initial_value` the image of its first bytes (the reserved
    zero byte, then the initialized globals and the Byte parts of
    initialized split objects, laid out first; empty without initialized
    globals) and `objects` every object placed as a whole with its `name`,
    `kind`, `base` and `bytes`. `vrc.typed_heaps` describes the Int32,
    Single and UInt16 heaps (`int32`, `single` and `uint16`, each with its
    `length` and the `initial_value` words, or for the UInt16 heap the
    16-bit elements, of its first elements) and the split objects
    (`objects`, each with its `name`, `kind`, `bytes`, `logical_base`,
    `stride` and `parts`: the `heap`, `base`, `length` and `fields`, the
    field offsets, of each). Every alloca is named `vrc.object_name =
    "<function>:alloca<n>"` by its position in its function before
    placement.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect"];
  let statistics = [
    Statistic<"numPlaced", "num-placed", "Objects moved to the Byte heap">,
    Statistic<"numSplit", "num-split", "Objects split into partial structs">,
    Statistic<"numDividedAccesses", "num-divided-accesses", "Accesses whose element divides the address by the record stride">,
    Statistic<"numKeptInRawHeap", "num-kept-in-raw-heap", "Objects left in the raw heap">
  ];
}
def AssignUnityDispatchMaterialsPass : Pass<"vrc-assign-unity-dispatch-materials", "mlir::ModuleOp"> {
  let summary = "Give every Unity dispatch site its own kernel material";
  let description = [{
    A Unity dispatch binds its kernel arguments as properties of the material
    it Blits with, and a material keeps its properties between Blits. With
    one material per kernel, every dispatch rebinds whatever differs from the
    previous dispatch of that kernel elsewhere in the program. This pass gives
    every `vrc.dispatch` carrying `vrc.unity_dispatch_material_slot` its own
    public material slot `__udoncl_dispatch_material_<n>`, numbered in module
    order, so the scalar Udon lowering can bind fixed arguments once per site
    and remember the values that change.

    The module attribute `vrc.unity_dispatch_materials` lists every material
    slot the dispatches use with the kernel id whose shader it renders:
    `[{slot = "...", kernel_id = k : i32}, ...]`. The Unity importer creates
    one material per entry. With `max-materials` set, dispatches beyond that
    count keep their kernel's shared slot, which is listed once.
  }];
  let options = [
    Option<"maxMaterials", "max-materials", "int64_t", /*default=*/"0",
           "Upper bound of per-site materials (0: one material per site)">,
    ListOption<"captureSites", "capture-sites", "int64_t",
               "Per-site material indices with optional output capture">
  ];
  let statistics = [
    Statistic<"numSiteMaterials", "num-site-materials", "Dispatch sites given their own material">,
    Statistic<"numSharedMaterials", "num-shared-materials", "Kernel materials still shared by several sites">
  ];
}
def ThreadConstantBranchesPass : Pass<"vrc-thread-constant-branches", "mlir::ModuleOp"> {
  let summary = "Retarget edges whose constant block arguments decide the conditional branch of their successor";
  let description = [{
    A block that only compares its own arguments with constants and branches
    on the result is the recovered shape of a C short-circuit or conditional
    expression. An edge that passes constants for the compared arguments
    already knows the taken successor: it is retargeted to that successor,
    with the block's forwarded arguments replaced by the values the edge
    passes. Edges with a run-time argument keep the block.

    The block must contain nothing but the comparison and the branch, and
    none of its values may be used outside it, so a threaded edge skips no
    effect and breaks no dominance.
  }];
  let dependentDialects = ["mlir::cf::ControlFlowDialect"];
}
def ScheduleUdonDeviceWorkPass : Pass<"vrc-schedule-udon-device-work", "mlir::ModuleOp"> {
  let summary = "Make Udon Device commands enqueue-only and yield by a per-slice work budget";
  let description = [{
    On the Udon target vrc.dispatch, vrc.buffer_copy and vrc.buffer_fill are
    Blits recorded on Unity's in-order graphics queue and complete at issue. A vrc.await of such
    an event is folded to CL_SUCCESS. After every Device command in a
    may-suspend function its static cost is charged to two slice budgets held
    in instance globals; at the former await the Host yields through a
    cooperative checkpoint when either budget is full, which starts a new
    slice. Transfers, readbacks and other events keep their awaits. A command
    whose former await directly follows it is charged at that yield point:
    the check compares the sums it just stored, which need not saturate
    because a full slice yields at once and the yield resets both budgets.

    With pre-launch-device-budget, Device cost is checked before each
    command using the running counter along the actual Host control-flow path.
    Exact fits proceed, and commands larger than the budget run in a separate
    slice. Only may-suspend code gains these checkpoints. The Host cost
    remains checked at the original complete-at-issue awaits.

    The Device cost is counted in texel-load units: `fragment-weight` units
    per launched fragment plus one unit per texel load, with loads per
    fragment taken from an optional `vrc.fragment_cost` dispatch attribute
    (evaluated with the site's constant scalar arguments or the declared
    maxima) and otherwise one load per read resource. The Host cost estimates
    the Udon instructions spent binding the command's arguments and running
    the Host operations its block issues since the previous command.
  }];
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
  let options = [
    Option<"deviceCostBudget", "device-cost-budget", "int64_t",
           /*default=*/"134217728",
           "Device cost units (texel loads) one Udon event may issue before "
           "yielding">,
    Option<"hostCostBudget", "host-cost-budget", "int64_t",
           /*default=*/"16384",
           "Estimated Udon instructions one Udon event may spend issuing "
           "Device commands before yielding">,
    Option<"fragmentWeight", "fragment-weight", "int64_t", /*default=*/"16",
           "Device cost units charged per launched fragment">,
    Option<"preLaunchDeviceBudget", "pre-launch-device-budget", "bool", "false",
           "Enforce the Device budget before issuing work in may-suspend Host code">,
    Option<"trackIssuedDeviceWork", "track-issued-device-work", "bool", "false",
           "Expose issued Device work to the external async binding">
  ];
}
def LowerHostAsyncToNativePass : Pass<"vrc-lower-host-async-to-native", "mlir::ModuleOp"> {
  let summary = "Map VRC completion events in the common Host Async contract to Native async values";
  let dependentDialects = ["mlir::async::AsyncDialect", "mlir::func::FuncDialect"];
}
def PrepareUdonAsyncRuntimePass : Pass<"vrc-prepare-udon-async-runtime", "mlir::ModuleOp"> {
  let summary = "Verify the structured Async Runtime subset and assign static Udon frame/resume ids";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::async::AsyncDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def DiscoverAsyncPersistentStoragePass : Pass<"vrc-discover-async-persistent-storage", "mlir::ModuleOp"> {
  let summary = "Describe live-across-suspend SSA equivalence classes without choosing storage";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def MaterializeAsyncPersistentStoragePass : Pass<"vrc-materialize-async-persistent-storage", "mlir::ModuleOp"> {
  let summary = "Normalize validated async frame aliases to one SSA storage identity before allocation";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def ExposeHostBackendLiteralUsesPass : Pass<"vrc-expose-host-backend-literal-uses", "mlir::ModuleOp"> {
  let summary = "Expose verified backend-only Host literals as typed SSA operands";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect"];
}
def AnalyzeHostStoragePass : Pass<"vrc-analyze-host-storage", "mlir::ModuleOp"> {
  let summary = "Record deterministic logical Host storage placements before physical allocation";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def DiscoverHostRematerializationPass : Pass<"vrc-discover-host-rematerialization", "mlir::ModuleOp"> {
  let summary = "Inventory typed Host literal uses and legal rematerialization recipes";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def AllocateHostStoragePass : Pass<"vrc-allocate-host-storage", "mlir::ModuleOp"> {
  let summary = "Assign deterministic physical storage to planned Host live ranges";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def AllocateHostLiteralStoragePass : Pass<"vrc-allocate-host-literal-storage", "mlir::ModuleOp"> {
  let summary = "Assign literal storage without changing async spill indices";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def MaterializeHostStoragePass : Pass<"vrc-materialize-host-storage", "mlir::ModuleOp"> {
  let summary = "Materialize allocator-selected Host storage placements";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def MeasureHostStorageCapacityPass : Pass<"vrc-measure-host-storage-capacity", "mlir::ModuleOp"> {
  let summary = "Measure exact final Udon address pressure without lowering the input module";
}
def FitHostStorageCapacityPass : Pass<"vrc-fit-host-storage-capacity", "mlir::ModuleOp"> {
  let summary = "Transactionally select and materialize Host literals until exact Udon address pressure fits";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::arith::ArithDialect", "mlir::func::FuncDialect"];
}
def VerifyHostStorageCapacityPass : Pass<"vrc-verify-host-storage-capacity", "mlir::ModuleOp"> {
  let summary = "Verify fitted Host storage against the exact final Udon address plan";
}
def LowerUdonAsyncRuntimePass : Pass<"vrc-lower-udon-async-runtime", "mlir::ModuleOp"> {
  let summary = "Remove upstream Async/Coro scaffolding after static Udon routing is materialized";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "::vrc::vrc::VRCDialect", "mlir::cf::ControlFlowDialect", "mlir::func::FuncDialect"];
}
def LowerDeviceSingleInvocationPass : Pass<"vrc-lower-device-single-invocation", "mlir::ModuleOp"> {
  let summary = "Lower a proven 1-invocation scalar-output GPU kernel to fragment-safe vrcgpu";
  let dependentDialects = ["::vrc::vrcgpu::VRCGPUDialect", "mlir::arith::ArithDialect"];
}
def VerifyHostDeviceBoundaryPass : Pass<"vrc-verify-host-device", "mlir::ModuleOp"> {
  let summary = "Verify kernel ids, descriptors, resource order and launch ABI across host/device";
}
def RaiseLLVMBoundaryDevicePass : Pass<"vrc-raise-llvm-boundary-device", "mlir::ModuleOp"> {
  let summary = "Recover the selected single-invocation OpenCL output pointer as a bounded memref";
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::arith::ArithDialect", "mlir::memref::MemRefDialect"];
}
def LinkCBoundaryPass : Pass<"vrc-link-c-boundary", "mlir::ModuleOp"> {
  let summary = "Recover explicit uint32 Host handle roles and link recovered C/OpenCL modules";
  let dependentDialects = ["::vrc::vrc::VRCDialect", "mlir::gpu::GPUDialect"];
}
def LowerHostToNativeTestPass : Pass<"vrc-lower-host-to-native-test", "mlir::ModuleOp"> {
  let summary = "Lower the verified UdonHL Host boundary to native func calls for testing only";
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::arith::ArithDialect"];
}
def LowerUdonHLToUdonAsmPass : Pass<"vrc-lower-udonhl-to-udonasm", "mlir::ModuleOp"> {
  let summary = "Allocate typed Udon heap slots and lower scalar Host SSA to the nine real VM opcodes";
  let dependentDialects = ["::vrc::udonasm::UdonAsmDialect", "mlir::memref::MemRefDialect"];
}
def RaiseNativeHostCallsPass : Pass<"vrc-raise-native-host-calls", "mlir::ModuleOp"> {
  let summary = "Expose native C calls as UdonHL while retaining native LLVM memory and ABI semantics";
  let dependentDialects = ["::vrc::udonhl::UdonHLDialect", "mlir::func::FuncDialect"];
}
def LowerNativeHostCallsPass : Pass<"vrc-lower-native-host-calls", "mlir::ModuleOp"> {
  let summary = "Restore native LLVM function/call ABI from the native-only UdonHL adapter";
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}
def PrepareNativeDevicePass : Pass<"vrc-prepare-native-device", "mlir::ModuleOp"> {
  let summary = "Wrap the single recovered Device kernel for a native-only shader bundle";
  let dependentDialects = ["mlir::gpu::GPUDialect"];
}
def RaiseGatherDevicePass : Pass<"vrc-raise-gather-device", "mlir::ModuleOp"> {
  let summary = "Prove fixed global-buffer gather bounds, loop bounds and exclusive scalar output ownership";
  let dependentDialects = ["mlir::func::FuncDialect", "mlir::memref::MemRefDialect", "mlir::arith::ArithDialect", "mlir::math::MathDialect", "mlir::gpu::GPUDialect"];
}
def PlanDevicePartitionsPass : Pass<"vrc-plan-device-partitions", "mlir::ModuleOp"> {
  let summary = "Plan bounded draws for proven independent Device output regions";
  let description = [{
    Considers the `vrc.dispatch` commands of a nested Host module and the
    matching structured GPU kernels of a nested Device module. Estimates
    every compact tile and the assembly draw before recording a plan.
  }];
  let options = [
    Option<"deviceCost", "device-cost", "int64_t", "0",
           "Maximum modeled work per draw, or zero to disable partitioning">,
    Option<"fragmentWeight", "fragment-weight", "int64_t", "16",
           "Modeled work per launched logical word">
  ];
}

def MaterializeDevicePartitionsPass : Pass<"vrc-materialize-device-partitions", "mlir::ModuleOp"> {
  let summary = "Create compact Device kernels, buffers, and Host dispatches from partition plans";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::gpu::GPUDialect",
                           "mlir::memref::MemRefDialect", "mlir::scf::SCFDialect"];
}

def ProveSynthesizedGatherKernelsPass : Pass<"vrc-prove-synthesized-gather-kernels", "mlir::ModuleOp"> {
  let summary = "Prove the buffer bounds and output ownership of compiler-synthesized gather kernels";
  let description = [{
    A `gpu.func` kernel marked `vrc.synthesized_kernel` was built directly as
    MLIR, so no LLVM-level gather proof covers it. This pass checks its
    argument, attribute and operation contract, proves by 32-bit integer range
    analysis that every `memref.load` stays inside its input buffer, checks
    that the single top-level `memref.store` writes the output word of the
    current fragment and that every `scf.while` is a bounded counted loop, and
    then marks the kernel `vrc.gather_proven`. Kernels without the marker are
    left untouched.
  }];
}
def AssignSynthesizedKernelIdsPass : Pass<"vrc-assign-synthesized-kernel-ids", "mlir::ModuleOp"> {
  let summary = "Assign kernel ids to the synthesized kernels a Host module carries and make their dispatch declarations self-describing";
  let description = [{
    A Host module may carry `gpu.module`s that hold only `gpu.func` kernels
    marked `vrc.synthesized_kernel`, and dispatch one through an external
    declaration with `vrc.synthesized_dispatch = @gpu_module::@kernel`, whose
    signature is the kernel's argument list with every buffer replaced by an
    i32 token, returning i32.

    Every kernel with a called declaration gets the next free id, starting at
    `first-id` and skipping `reserved-ids` and the ids already present in the
    module, in module order. It is stamped `vrc.kernel_id` and moved into its
    own `gpu.module @device_gpu_<id>`. Each declaration is checked against its
    kernel and its reference is replaced by
    `vrc.device_dispatch = {kernel_id, buffer_count, global_size}` (plus
    `fragment_cost` when the kernel declares `vrc.fragment_cost`), the form
    `vrc-lower-opencl-aot-intrinsics` lowers without a name table. Uncalled
    declarations, kernels nothing dispatches and the emptied carriers are
    erased; a reference that names no synthesized kernel is an error.
  }];
  let dependentDialects = ["mlir::gpu::GPUDialect"];
  let options = [
    Option<"firstId", "first-id", "int64_t", /*default=*/"1",
           "Smallest kernel id to assign">,
    ListOption<"reservedIds", "reserved-ids", "int64_t",
               "Kernel ids that belong to other kernels and are skipped">
  ];
}
def CheckSynthesizedKernelTextureCapacityPass : Pass<"vrc-check-synthesized-kernel-texture-capacity", "mlir::ModuleOp"> {
  let summary = "Check that the texture shape the Unity buffers share holds the output of every synthesized kernel";
  let description = [{
    The Device buffers of a Unity library are textures; buffer `i` is
    `buffer-widths[i]` x `buffer-heights[i]` words. When every buffer has the
    same shape, a `gpu.func` marked `vrc.synthesized_kernel` must write at
    most that many words (`vrc.words`), or the module is rejected with an
    error on the kernel. Buffers of different shapes, no buffers, library
    kernels and kernels without `vrc.words` are not checked. The module is
    not changed.
  }];
  let dependentDialects = ["mlir::gpu::GPUDialect"];
  let options = [
    ListOption<"bufferWidths", "buffer-widths", "int64_t",
               "Texture width of each Unity buffer, in words">,
    ListOption<"bufferHeights", "buffer-heights", "int64_t",
               "Texture height of each Unity buffer, in words">
  ];
}
def LowerGatherDevicePass : Pass<"vrc-lower-gather-device", "mlir::ModuleOp"> {
  let summary = "Lower proven gather kernels with scalar loops to fragment-safe resources and passes";
  let dependentDialects = ["::vrc::vrcgpu::VRCGPUDialect", "mlir::arith::ArithDialect"];
}
#endif
