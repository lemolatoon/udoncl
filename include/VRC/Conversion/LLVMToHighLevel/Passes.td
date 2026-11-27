#ifndef VRC_LLVM_TO_HIGH_LEVEL_PASSES
#define VRC_LLVM_TO_HIGH_LEVEL_PASSES
include "mlir/Pass/PassBase.td"

def BindOpenCLUserKernelLaunchesPass : Pass<"vrc-bind-opencl-user-kernel-launches", "mlir::ModuleOp"> {
  let summary = "Bind the clEnqueueNDRangeKernel calls of OpenCL user kernels to their runtime entry points";
  let description = [{
    Runs on an imported Host C before recovery. Consumes the
    `udoncl.opencl_user_kernels` module attribute udonclc builds from the
    kernels the Host creates by a constant name and its UDONCL_PUBLIC
    variables: a dictionary of `kernels`, each with its `name`, `id`,
    `buffer_count`, `scalar_kinds` and `buffer_element_types`, and of
    `public_globals`, each with its `symbol` and `element_type`.

    Every clEnqueueNDRangeKernel whose kernel object holds one user kernel
    becomes a call of `__vrc_enqueue_user_<id>_<buffers>_<name>` with the
    values the last dominating clSetKernelArg of each argument set, loaded
    right after that call, so the static Device resource analysis sees every
    buffer the launch reads and writes. A 0 the Host clears a kernel object
    with is no kernel; when the kernel object of a launch may be 0, the
    bound call runs only for a kernel and the launch returns
    CL_INVALID_KERNEL for 0, as clEnqueueNDRangeKernel does. A launch that
    may run more than one
    kernel, has a global work offset, or has an argument without a
    dominating four-byte clSetKernelArg in its function fails, naming the
    kernel and the function, and so does a UDONCL_PUBLIC variable passed to
    a buffer argument of another element type.

    Before binding, it records the constant global work size the launches of
    every user kernel pass in the module attribute
    `udoncl.opencl_user_launch_sizes`: `global_sizes` maps a kernel to its
    three extents, `unresolved` maps a kernel to the reason its size is not
    one constant, and `unresolved_function` names a function launching a
    kernel that is not a known clCreateKernel result.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}
def LinkHostLibrariesPass : Pass<"vrc-link-host-libraries", "mlir::ModuleOp"> {
  let summary = "Link the recovered Host libraries nested in a recovered Host";
  let description = [{
    Merges every `builtin.module` marked `udoncl.host_library` that is
    nested in the module, in order, into it and erases it: udonclc nests the
    recovered runtime-free Host C into an ONNX Host and the recovered OpenCL
    AOT runtime into the Host. Module attributes the Host does not have are
    copied. As in the LLVM linker, only symbols of external linkage resolve
    by name: a private or internal symbol of either module (a private
    function definition, an internal `udonhl.global`, a `memref.global`)
    named like a symbol of the other is renamed to a name neither module
    has, the library's first, and the references of its own module follow.
    A library function replaces a Host function declaration of the same
    type (a different type fails, naming both), an external definition in
    both modules fails, and any other library symbol of external linkage is
    dropped for the Host's. Every other library operation is appended.
  }];
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def RaiseLLVMToScalarPass : Pass<"vrc-raise-llvm-to-scalar", "mlir::ModuleOp"> {
  let summary = "Raise proven scalar LLVM functions and CFG to func/arith/cf";
  let description = [{
    Fully converts the supported scalar subset of LLVM dialect. Preserves SSA
    block arguments, branch operands, source locations, and nsw/nuw flags.
    Unsupported memory, pointer, poison, ABI or instruction semantics fail with
    a diagnostic rather than being left in a supposedly recovered module.
    This is the first stage of comprehensive high-level recovery; it does not
    claim memref, affine, GPU or barrier/dependence recovery.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect",
                           "mlir::func::FuncDialect"];
}
def RaiseLLVMMemoryPass : Pass<"vrc-raise-llvm-memory", "mlir::ModuleOp"> {
  let summary = "Recover proven nonescaping fixed-size local memory as memref";
  let description = [{
    Recover entry-block AS0 allocas of scalar/array types as flattened static
    memrefs. Trace GEP provenance, validate layout, offsets, access types,
    alignment and definite initialization before rewriting. Recognize constant,
    masked and guarded counted-loop indices. Reject unsupported escape, alias,
    volatile, atomic and unproven memory semantics. Other LLVM operations remain
    for the scalar conversion stage; no pointer casts are used as a fallback.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::memref::MemRefDialect"];
  let options = [
    Option<"allowRawFallback", "allow-raw-fallback", "bool", "false",
           "Leave allocation units that need raw byte semantics for the following raw-memory pass">
  ];
}
def RaiseLLVMRawMemoryPass : Pass<"vrc-raise-llvm-raw-memory", "mlir::ModuleOp"> {
  let summary = "Recover C pointers and byte-addressed memory as UdonHL";
  let description = [{
    Convert remaining LLVM pointer types, raw allocas, GEPs, loads, stores,
    pointer-valued direct calls and simple globals to the UdonHL logical byte
    memory model. This runs after typed memref recovery so proven homogeneous
    arrays retain their higher-level representation.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect",
                           "vrc::udonhl::UdonHLDialect"];
}
#endif
