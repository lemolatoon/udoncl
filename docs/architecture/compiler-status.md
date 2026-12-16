# Compiler status and internal tools

This page records which compiler components exist today, what remains
pending, and how to drive the internal `udoncl-translate`, `udoncl-opt`, and
`udonclc` tools directly. It is aimed at compiler developers; users who only
compile their own sources into Unity artifacts should start from the
[README](../../README.md). Run the commands below from the repository root after
building the compiler as described in [development.md](../development.md).
Gates and evidence are recorded in [validation.md](../validation.md).

## Current components

- Four separate TableGen dialect libraries; 27 of the closed catalog of 57 operations are defined.
- A C OpenCL 1.2 AOT API subset and native Host Runtime linked to the fragment renderer.
- Explicit Device buffer allocation with bounded Write/Read/Copy commands;
  host-backed buffers, SubBuffer, Map/Unmap, and rectangular copies fail
  explicitly instead of selecting an unimplemented fallback.
- The Udon backend can bind typed `vrc.buffer_alloc` operations to the ordered
  fixed buffer pool and lower an initial full-buffer `vrc.buffer_copy` to
  `VRCGraphics.Blit`. This first Unity subset requires constant exact sizes,
  zero offsets, equal texture shapes, and distinct source/destination buffers;
  partial, dynamic, or self copies are compile errors rather than approximated.
  `udonclc --host-mlir` remains available for typed compiler validation.
- Host C calls the OpenCL 1.2 API through the linked OpenCL AOT runtime
  (`UdonCL::OpenCLRuntime`): buffers, writes, reads, copies, and the launches
  of library kernels and of the OpenCL C kernels of its own Device libraries,
  with ordinary status checks. udonclc derives each user kernel launch from the
  Host C; buffer arguments precede `int`/`uint`/`float` scalars, and the
  global work size must be one constant (a run-time NDRange is a build
  error).
  The standalone `tests/infrastructure/fixtures/saxpy` consumer launches a three-buffer kernel with
  mixed i32/f32 scalars, and `tests/infrastructure/fixtures/tinyllama-chat` launches its own ArgMax
  kernel next to an ONNX Host and the UdonONNXOperators Host. A kernel object
  may live in a Host global from `initialize` to `dispose`, as long as no code
  stores 0 into it; a launch whose kernel object holds only named library
  kernels is not a user launch. A Host without the runtime may not call the
  OpenCL API: the build names the calls and asks for `UdonCL::OpenCLRuntime`.
  Generated U# bindings separately expose byte-exact whole-buffer upload and
  asynchronous readback.
- The OpenCL runtime of every Unity library with a C Host has exactly one
  buffer handle per static allocation context. udonclc plans them before the
  runtime is compiled: `--plan-host-buffer-capacity` recovers the C Host as
  the main compile does and runs `vrc-plan-host-device-handle-pipeline` (the
  static resource discovery, then `vrc-plan-host-device-handles`), after the
  handles of an ONNX Host. The main compile checks the compiled-in capacity
  against the allocation contexts (`vrc-verify-host-device-handle-capacity`).
- Natural Host C over `cl_mem` arrays: `static cl_mem keys[22]` is tracked
  element by element once the loops that index it are unrolled. Constant-trip
  loops that create, bind or release Device resources are unrolled, also when
  an iteration returns early (`if (status) return status;`); a dynamic index
  into such an array is a compile error. A file-scope `udon_string_t` (or
  `udon_int32_array_t`) keeps a U# reference from one export to the next.
- `udoncl_add_unity_library` accepts ordinary `DEVICE_LIBRARIES` targets and
  packages the ShaderLab/HLSL of every kernel the Host launches, with its
  manifest metadata, in the Unity artifact. Nothing declares those kernels:
  udonclc derives each Device kernel entry from the Host's dispatch sites,
  from the library kernel contract for UdonBLAS, UdonDNN, UdonATen and
  UdonONNXOperators kernels, and from the `clEnqueueNDRangeKernel` launches
  for the user OpenCL C kernels the linked runtime numbers from 1024. The
  `tests/infrastructure/fixtures/saxpy` Host C launches its OpenCL C kernel this way. There is no
  Unity library config file: the Host source names the program
  (`UDONCL_PROGRAM`), the exports (`UDONCL_EXPORT`,
  `UDONCL_EXPORT_WHILE_BUSY`) and the public buffers (`UDONCL_PUBLIC(type)`),
  and `udoncl_add_unity_library` arguments set the binding names, texel
  format and Device work budget. Every Device buffer resolves at compile time
  to one compiler-assigned Unity Texture; for an ONNX Host udonclc derives the
  buffers from the ONNX execution plan and binding, with no exception.
  udonclc inlines every synchronous Host call except a call of a
  `UDONCL_NOINLINE` function (also one of a Host link library), which stays
  one Udon body that its callers jump to and return from. Clang's own
  `noinline` cannot ask for this: the Host flags (`-fno-inline`) give it to
  every function. Host C takes function addresses, stores them in tables
  and structures and calls through them: a function pointer is an id of
  the whole program, and an indirect call is a switch over the ids of the
  functions that can reach it, which a constant folds into a direct call
  and which a `UDONCL_NOINLINE` callee avoids by being cloned for each
  constant function argument
  ([host-libc.md](host-libc.md#function-pointers-stage-3)). Recursion
  through a function pointer is rejected, as is any recursion.
- ONNX models compile through the C++ ONNX-dialect path.
  `udoncl_add_onnx_host_library` runs `scripts/compile_onnx_mlir.py` with the
  repository ONNX frontend on the pinned ONNX-MLIR SDK, specializes the model
  to its `DIMENSIONS` and `INPUT_SHAPES`, keeps each `DIMENSION_BOUNDS`
  dimension dynamic up to its bound, and lowers it to Host MLIR that
  calls UdonBLAS, UdonDNN, UdonATen and UdonONNXOperators. A user C Host
  drives that model through the `UdonONNXRuntime` session API of
  `<udononnxruntime.h>` and is linked into an ordinary Unity library with a
  generated U# binding. A bounded dimension takes its extent from the bound
  tensors of each run; library kernels run with the run-time counts and
  synthesized kernels take the extents and pitches as scalars, while draws
  cover the bound. A graph output `Concat(input, x)` along the bounded axis
  may share one `CL_MEM_READ_WRITE` buffer with that input, and the run then
  writes only the rows of `x` (in-place Concat); any other buffer sharing is
  a compile error. The TinyLlama Conversation and Chat Hosts run one position
  per run this way, with 44 shared key/value buffers
  ([operator-ownership.md](operator-ownership.md#bounded-dimensions)).
  `examples/onnx-mnist`, `tests/infrastructure/fixtures/tinyllama-chat` (2048 tokens) and
  `tests/infrastructure/fixtures/onnx-transformer-tiny`, up to the real TinyLlama-1.1B with 512-
  and 4096-token contexts, use this path. The Python
  execution-plan planner and its Unity runtime were removed (43eabad6,
  450e4305); no execution-plan JSON is generated or interpreted.
- The typed Unity backend lowers each fixed AOT `vrc.dispatch` with ordered
  input/output buffers and copied f32/i32 arguments to typed material property
  updates and one `VRCGraphics.Blit`; the Importer binds the generated kernel
  material through its manifest dispatch site. Hosts that launch many kernels
  and exports whose Device work spans frames use the same lowering, and
  generated bindings provide explicit whole-buffer transfers. Dynamic buffer
  layouts and NDRange sizes remain pending.
- `udoncl-opt`: MLIR parser/printer with operation verification, rejects unknown ops by default.
- `VRCLLVMToHighLevelMLIR`: independent import/metadata, local-memory and scalar/CFG recovery library for host/device development.
- `udoncl-translate --import-llvm input.ll`: LLVM dialect import with preserved frontend metadata and optional JSON sidecar.
- `vrc-lower-udonhl-to-udonasm` and `udoncl-translate --emit-udon-assembly`:
  an incremental scalar/CFG backend for real Udon opcodes and textual `.uasm`.
- `udoncl-translate --emit-fragment-hlsl`: the fragment HLSL of every
  lowered `vrcgpu.kernel`, for FileCheck tests of the HLSL emitters.
- `vrc-raise-llvm-memory` / `vrc-raise-llvm-to-scalar` MLIR Passes and the `vrc-recover-high-level` pipeline: proven fixed local arrays, scalar/CFG conversion and upstream SCF structuring.
- Host storage other than promoted variables lives in the Int32 raw heap or, for statically typed objects, in the typed heaps of [host-typed-heaps.md](host-typed-heaps.md), each initialized from an image of its own.

Known limits of the Host C the static lowering accepts (each is a compile
error, not a silent fallback):

- A Device buffer created and released within one export (a per-run scratch
  buffer); create it in `initialize`.
- One graph tensor bound from two exports: bind each tensor from one export,
  as the TinyLlama Hosts bind the token, position and logits in `initialize`
  and the mask and the key/value cache in `generate`.
- A user kernel object that some code clears with `kernel = 0`.
- An array index whose bound is not proven: a loop over a global count needs
  a dominating `count > N` check (or an unsigned minimum) and a plain
  `index < bound` loop condition.
- The address of an allocation loop's index (`&layer`), a loop that only
  checks array elements (it is not unrolled, so its index stays dynamic), a
  `size_t` constant table indexed by the loop variable, and a helper's return
  value as a `clCreateBuffer` size (use a macro or a select).

The general Concat kernels of an ONNX Host remain in the artifact after the
in-place Concat folds their dispatch away; they cost size, not behaviour.

The other 32 operations, complete verifiers/lowerings, the full executable Udon
host ABI, complete OpenCL runtime coverage and production Unity integration
remain pending. The scalar backend's integer, float and CFG golden programs have
passed the installed SDK assembler and actual `IUdonVM`; memory, calls,
continuations and GPU dispatch are still incremental work. A small paired
Host/Device lowering prototype emits ShaderLab/HLSL and a shared manifest.
See [validation.md](../validation.md) for gates and evidence.

## Import and high-level recovery

Import an LLVM IR loop and recover high-level MLIR (add `.exe` to tool names
on Windows):

```text
build/udoncl/tools/vrc-translate/udoncl-translate --import-llvm tests/lit/LLVMToHighLevel/Inputs/loop.ll --metadata-output build/loop.frontend.json -o build/loop.llvm.mlir
build/udoncl/tools/vrc-opt/udoncl-opt --pass-pipeline="builtin.module(vrc-recover-high-level)" --verify-each build/loop.llvm.mlir -o build/loop.high.mlir
```

The raising Pass is defined in TableGen and uses MLIR dialect conversion;
`--vrc-raise-llvm-to-scalar` runs just scalar/CFG conversion. The composed pipeline
first runs upstream mem2reg, then proven local-memory recovery, scalar raising,
then upstream CFG-to-SCF.
Unsupported memory, pointers, calling conventions, instructions and semantic
flags fail explicitly. General memory/alias, affine, OpenCL builtin, GPU local
memory and barrier/dependence recovery remain pending.
See [recovery.md](../recovery.md) for scope, sidecar schema and P0 findings.

Try fixed-array recovery (initialization, update and sum):

```text
build/udoncl/tools/vrc-translate/udoncl-translate --import-llvm tests/lit/LLVMToHighLevel/Inputs/array-loop.ll -o build/array.llvm.mlir
build/udoncl/tools/vrc-opt/udoncl-opt --pass-pipeline="builtin.module(vrc-recover-high-level)" --verify-each build/array.llvm.mlir -o build/array.high.mlir
```

`build/array.high.mlir` contains `memref.alloca`, `memref.load/store` and
`scf.while`. For just the memory conversion, use `--vrc-raise-llvm-memory`
instead of the pipeline. That Pass leaves scalar LLVM operations for the next
stage. Memory recovery currently requires fixed-size, homogeneous, nonescaping
entry-block allocations with proven bounds, alignment and initialization.
Unsupported pointer/alias, volatile/atomic and byte reinterpretation cases fail.
The IR and reports retained by the corresponding CTests are listed under
[Test artifacts](../development.md#test-artifacts).

## Host/Device boundary bundle

Host/Device boundary example (C and OpenCL C input; compile `host.ll` and
`device.ll` as in the [C/OpenCL C fixture](../../tests/infrastructure/fixtures/c-boundary/README.md)):

```text
build/udoncl/tools/vrccl/udonclc --emit-llvm-boundary-bundle tests/infrastructure/fixtures/c-boundary/boundary.json --host-llvm build/c-boundary/host.ll --device-llvm build/c-boundary/device.ll -o build/boundary-example
build/udoncl/tools/vrccl/udonclc --check-boundary-request build/boundary-example/manifest.json --request tests/infrastructure/fixtures/c-boundary/request.json
```

The Host path lowers `func.call` through `udonhl.call`, then substitutes the
internal typed dispatch intrinsic with `vrc.dispatch`. The Device path lowers a
single-invocation f32 store through `vrcgpu` to a fragment shader. Both sides must
agree on kernel ID, argument/resource order and NDRange before assets are emitted.
The bundle includes `host-device.mlir`, `manifest.json` and `kernels/*.shader` /
`*.hlsl`. Reusing identical output is allowed; differing existing output is refused.
This boundary example does not yet execute its GPU request from Udon.
Scalar/CFG `.uasm` emission is tested separately. See
[boundary.md](../boundary.md) for the supported pattern and next steps.
