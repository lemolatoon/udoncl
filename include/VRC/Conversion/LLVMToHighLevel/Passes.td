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
  let summary = "Link Host library modules into a Host: nested objects whole, library files as archives";
  let description = [{
    Dialect-agnostic linking of Host library modules into a program, in two
    steps that follow the LLVM linker's treatment of object files and
    archives.

    Objects. Every `builtin.module` marked `udoncl.host_library` that is
    nested in the module is merged, in order, into it and erased: udonclc
    nests the recovered runtime-free Host C into an ONNX Host and the
    recovered OpenCL AOT runtime into the Host. Module attributes the Host
    does not have are copied. Only symbols of external linkage resolve by
    name: a private or internal symbol of either module (a private function
    definition, an internal `udonhl.global`, a `memref.global`) named like a
    symbol of the other is renamed to a name neither module has, the
    library's first, and the references of its own module follow. A library
    function replaces a Host function declaration of the same type (a
    different type fails, naming both), an external definition in both
    modules fails, and any other library symbol of external linkage is
    dropped for the Host's. Every other library operation is appended.

    Archives. The modules of the `libraries` option (.mlir or .mlirbc) are
    then searched with archive semantics. Every program symbol is kept.
    Symbols the program references but only declares (or does not have) are
    resolved from the public definitions of the libraries, transitively: the
    references of a pulled definition are resolved from the program first,
    then from the libraries. A program definition wins over a library
    definition, which is then never pulled; two libraries that define a
    needed symbol are an error. Library statics pulled along are renamed
    when their name is taken, so they never bind to program symbols. Every
    pulled symbol becomes internal (LLVM linkage) or private (visibility).
    Unresolved references stay as declarations, and unused library
    definitions and library module attributes are never copied.
  }];
  let options = [
    ListOption<"libraries", "libraries", "std::string",
               "Host library modules (.mlir or .mlirbc) to resolve undefined symbols from">
  ];
  let dependentDialects = ["mlir::func::FuncDialect"];
}
def ExpandConstantFormatPrintfPass
    : Pass<"vrc-expand-constant-format-printf", "mlir::ModuleOp"> {
  let summary = "Expand constant-format printf calls into UdonLibC output primitives";
  let description = [{
    A call of `printf`, `fprintf` on stdout or stderr, `snprintf` or
    `sprintf` (or their `__i_` names of the integer variant,
    UdonLibC::printf_int) whose callee is an external variadic declaration
    of the C signature and whose format is a constant string (the address
    of a constant global, or a constant offset into one) is replaced by
    calls of the UdonLibC output primitives
    (libraries/udonlibc/src/stdio/print.h), one per literal text run or
    conversion, so it needs neither the vfprintf engine nor the va stack.
    The primitives thread the count of bytes produced so far from 0 to the
    result of the call: the stream forms `__udonlibc_print_*` take the
    FILE (`__udonlibc_stream(1)` for printf, the `__udonlibc_stream(1)` or
    `(2)` of fprintf), and the string forms `__udonlibc_string_print_*`
    take the buffer and its size (SIZE_MAX for sprintf), followed by
    `__udonlibc_string_print_end`, which stores the terminator. A literal
    run of two or more bytes is a private constant shared by every call, a
    single byte is a constant %c.

    The format is read as Picolibc's vfprintf reads it. The pass covers
    `%d %i %u %x %X %o %c %s %p %%` with the flags `-+ #0` (and the
    ignored `'`), a literal or `*` width and precision, and the length
    modifiers `hh h l ll j z t` of the integer conversions: a 64-bit
    argument (long, long long, intmax_t on the SPIR Host) is the int64
    primitive, every other the int32 one, with hh and h narrowing the int
    argument first. Each variadic argument must have the type of its
    promoted C argument. Any other call keeps the generic path: float
    conversions, positional arguments, `%n`, length modifiers of `%c %s
    %p`, `L`, `%%` with flags, unknown or cut-off conversions, widths or
    precisions that mix digits and `*`, missing or mistyped arguments, a
    format that is not a constant string, stdin or another stream, a
    callee the module defines, and a primitive name taken by a symbol of
    another type.

    The pass runs before the Host link libraries are linked, so the
    primitives an expansion introduces are resolved from UdonLibC with
    archive semantics and the engine is linked only for the calls that
    keep it. The format strings and the family declarations left without
    uses are erased.
  }];
}
def LowerHostVariadicsPass
    : Pass<"vrc-lower-host-variadics", "mlir::ModuleOp"> {
  let summary = "Lower Host C varargs to a dedicated Udon va stack";
  let description = [{
    Clang -target spir keeps the va_arg instruction, and no backend fixes a
    variadic calling convention for SPIR, so UdonCL defines one on the LLVM
    dialect of the whole linked Host program (after LinkHostLibraries,
    before the cleanup and raise passes).

    The variadic arguments live in the va stack, one Udon `SystemInt32Array`
    of the program separate from the raw heap (`udonhl.va_stack_get` and
    `udonhl.va_stack_set`), and a C `va_list` (`void *`, 4 bytes) holds a
    word index into it. The Host has no recursion and the whole program is
    visible, so every function that makes variadic calls owns a static
    region of the va stack, as large as its largest variadic call; the
    regions are disjoint and the module attribute `vrc.va_stack_words` is
    their total length.

    Every variadic function, defined or declared, takes a trailing `i32`,
    the word index of its first variadic argument, in place of `...`. A
    variadic call stores its variadic arguments into its caller's region at
    consecutive words, at constant indices, passes the region's index (0
    when it has no variadic arguments) instead, and is no longer a tail
    call. An integer of at most 32 bits (zero- or sign-extended to i32 as
    its argument attributes say), a float (as its bits) or a pointer (as its
    byte address) takes one word, an i64 or a double (as its i64 bits) two
    words, low word first as in the raw heap. A byval structure is copied
    into an entry-block alloca of the caller in the raw heap and its word
    holds the copy's byte address.

    `va_start` stores the trailing index into the va_list, `va_copy` copies
    the index, `va_end` is erased, and `va_arg` reads the words at the index
    the va_list holds and stores the index advanced by the slot words back.
    A va_list is a plain i32, so it may be stored in memory or passed as a
    value.

    The Host has no double values, so a double slot never needs one: a
    float promoted to double for a slot is one `udonhl.float_to_double_bits`,
    a double constant is its bits, and a va_arg double passed on to another
    variadic call is the bits it was read as. A va_arg double truncated to
    float is one `udonhl.double_bits_to_float` of its bits, and its bitcast
    to i64 is the bits. Any other double variadic argument or use of a
    va_arg double is an error, as are other variadic argument types
    (structures by value, vectors, wider integers, Udon object pointers),
    `va_start` outside a variadic function and a module without 32-bit
    pointers.
  }];
  let dependentDialects = ["vrc::udonhl::UdonHLDialect"];
}
def SpecializeHostFunctionPointerArgumentsPass
    : Pass<"vrc-specialize-host-function-pointer-arguments", "mlir::ModuleOp"> {
  let summary = "Clone UDONCL_NOINLINE functions for their constant function pointer arguments";
  let description = [{
    The whole-program inliner keeps a UDONCL_NOINLINE function (marked
    `vrc.no_inline`) out of line, so a function pointer it takes stays a
    dispatched id inside its one body. A call of such a function whose
    argument is the address of a function (`llvm.mlir.addressof` of an
    `llvm.func`) instead calls a clone for that address: an internal
    `vrc.no_inline` copy named `<callee>__<function>` (one suffix per
    address, uniqued when the name is taken) that takes the other arguments
    and uses the address in place of the parameter, so
    vrc-lower-host-function-pointers turns its indirect calls into direct
    calls. Calls with the same addresses share a clone, and the calls of a
    clone are specialized in turn. Other callees and arguments are left
    alone; the inliner and SCCP devirtualize the calls of every other
    function at its inlined call sites.
  }];
}
def LowerHostFunctionPointersPass
    : Pass<"vrc-lower-host-function-pointers", "mlir::ModuleOp"> {
  let summary = "Lower Host C function pointers to function ids and dispatchers";
  let description = [{
    A Host C function pointer is a dense integer id: 0 is NULL, and every
    function whose address the whole linked program takes (an
    `llvm.mlir.addressof` of an `llvm.func` used other than as the callee
    of a call) gets a unique id from 1, in module order, recorded as its
    `vrc.function_id`. The pass runs on the LLVM dialect of the whole
    linked Host program (after LinkHostLibraries, before the va stack
    lowering and the raise passes): every remaining function address
    becomes `llvm.inttoptr` of its constant id, also in global
    initializers, which then hold the id as plain data.

    An indirect call becomes a direct call of a dispatcher of its signature
    and candidates (`vrc.indirect_call_dispatch`), whose first argument is
    the id (`llvm.ptrtoint` of the callee): a switch with a direct call of
    each candidate. Calling an id that is not a candidate, including 0, is
    undefined behavior, so the default of the switch is `llvm.unreachable`
    (vrc-fold-unreachable-branches folds it into the last case).

    The candidates are the address-taken functions of exactly the call's
    signature that can reach its callee, by a flow-insensitive,
    interprocedural analysis of the whole program: through selects, block
    arguments, the arguments and results of direct calls and of the
    candidates of indirect calls, pointer loads and stores, memcpy and
    memmove, and global initializers. Two different objects (globals or
    allocas) never alias, a dynamic index makes any offset of its object,
    and accesses through pointers of unknown origin are told apart by
    their struct-path TBAA fields (the base structure of the access and
    the structures nested at its offset; an entry of a global initializer
    has the fields of the TBAA type descriptor `<tag>` of its identified
    `struct.<tag>` with that layout, or else of every type descriptor with
    the layout of its structure, whose padding Clang spells out in a
    literal structure), as Clang's strict aliasing states; by the same rule
    a pointer loaded or stored with the TBAA type of a data pointer
    (`p1 <pointee>`, below the `any pointer` of a function pointer) holds no
    function, so the free list of a heap does not mix the fields of the
    structures it hands out. An alloca whose address does not escape (only
    loads, stores to it, GEPs and memory intrinsics such as va_start use
    it) aliases no access through a pointer of unknown origin, so the
    va_list of vfprintf carries no function. A callee with an
    origin the analysis does not follow (an integer cast to a pointer, the
    result of a declared function, an aggregate, a va_arg) may be every
    address-taken function of the signature. Function pointers copied by
    non-pointer accesses (bytes or integers) are not followed. A call with
    one candidate, or whose callee is the address of a function, is a
    direct call; a call without a candidate (through a pointer that is only
    ever null) is undefined behavior and is removed, a result being zero.

    An indirect call of a variadic function, a call of a function through
    its own address with another signature, and an indirect call that one
    of its candidates calls back (the Host has no recursion; the diagnostic
    names the functions of the cycle) are errors.
  }];
}
def RewriteIntrinsicsToLibcallsPass
    : Pass<"vrc-rewrite-intrinsics-to-libcalls", "mlir::ModuleOp"> {
  let summary = "Rewrite LLVM intrinsics without a native Udon lowering to C library calls";
  let description = [{
    Clang emits some C library functions as LLVM intrinsics: the C math
    functions that cannot set errno (floorf, fmaxf, ...). This pass turns
    every scalar f32 math intrinsic of the LLVM dialect (llvm.intr.floor to
    @floorf, maxnum to @fmaxf, ...) back into an `llvm.call` of its C
    library function, and declares the function with the C calling
    convention when
    the module has no symbol of that name, so that a Host link library
    resolves it like any other C call. roundeven, rint and nearbyint
    become @rintf: without a floating-point environment the rounding mode
    is always to nearest, ties to even, and nothing observes the inexact
    exception that only rint raises. `llvm.modf.f32`, whose users extract
    the fraction and the integral part of its structure, becomes a call of
    @modff with a stack slot in the entry block for the integral part,
    which is loaded after the call. Fast-math flags are dropped.
    llvm.intr.fabs (expanded natively), memcpy, memmove and memset (raised
    natively) and the f64 and vector forms are left alone. A name taken by a symbol
    of another type, or an intrinsic inside the function it would call, is
    an error.
  }];
}
def ExpandScalarIntrinsicsPass
    : Pass<"vrc-expand-scalar-intrinsics", "mlir::ModuleOp"> {
  let summary = "Expand LLVM integer intrinsics without an Udon extern into scalar LLVM operations";
  let description = [{
    Clang emits some integer operations of C as LLVM intrinsics that have
    no Udon extern. This pass expands them into scalar LLVM operations that
    the Host recovery raises like any other C arithmetic.

    `llvm.intr.{u,s}{add,sub,mul}.with.overflow` on i32 and i64, whose
    structure result the scalar recovery would reject, become the wrapped
    result and the overflow bit when every user of the structure is an
    `llvm.extractvalue` of one of them: a sum or difference is compared
    with its operands (unsigned) or its sign is compared with theirs
    (signed); an i32 product is exact in i64; an unsigned i64 product
    overflowed when the multiplier is not zero and the product divided by
    it is not the multiplicand. The signed i64 product and other forms are
    left alone, and the scalar recovery then rejects them.

    `llvm.intr.usub.sat` and `llvm.intr.uadd.sat` on integers (Clang's form
    of `n ? n - 1 : 0` and of a sum clamped to the maximum) become the
    wrapped result selected against 0 when the subtrahend is above the
    minuend, or against all ones when the sum is below an operand.

    `llvm.intr.scmp` and `llvm.intr.ucmp` on integers of any width (Clang's
    form of a comparator's `(a > b) - (a < b)`) become the difference of the
    greater and less comparisons, each zero-extended to the result type.

    `llvm.intr.abs` on i32 and i64 (abs, labs, llabs) becomes a select of
    the value and its negation; the negation of the minimum wraps to itself,
    which refines the poison that `is_int_min_poison` allows.

    `llvm.intr.is.fpclass` on f32 (Clang folds isnan, isinf, isfinite,
    isnormal, fpclassify and `x != x` into it) becomes a test of the bits
    for every mask: the magnitude bits order the classes zero, subnormal,
    normal, infinity, signaling NaN and quiet NaN, so the classes the mask
    holds for both signs form intervals of the magnitude, each one integer
    comparison, and the classes of one sign also test the sign bit. The
    empty and the full mask are constants; f64 and vector forms are left
    alone.
  }];
}
def FoldUnreachableBranchesPass
    : Pass<"vrc-fold-unreachable-branches", "mlir::ModuleOp"> {
  let summary = "Fold LLVM branches into blocks that only hold llvm.unreachable";
  let description = [{
    Clang makes the default of a `switch` that covers every value its
    condition can take a block that holds only `llvm.unreachable`, which is
    the canonical LLVM form, and the Host recovery raises no
    `llvm.unreachable`. Reaching such a block is undefined behavior, so
    every branch into it is folded away:

    - a switch whose default is such a block takes its last case as the
      default (with that case's operands) and drops the case; a switch
      whose default is reachable drops the cases into such a block; a
      switch left without cases becomes an `llvm.br` to its default;
    - an `llvm.cond_br` with one such successor becomes an `llvm.br` to
      the other.

    The blocks left without predecessors are erased. A block with any
    other operation before `llvm.unreachable` (a call that does not return,
    for example) is left alone, as is a block that every path reaches, for
    the recovery to reject.
  }];
}
def NormalizeHostGlobalAddressSpacesPass
    : Pass<"vrc-normalize-host-global-address-spaces", "mlir::ModuleOp"> {
  let summary = "Move the static allocation bodies of LLVM GlobalOpt to address space 0";
  let description = [{
    LLVM's GlobalOpt replaces a constant-size allocation that is stored to
    one global, and only reached through it, with a static `.body` global
    (docs/architecture/host-typed-heaps.md, stage 6). It creates the body in
    the default global address space of the data layout, which is 1 for
    SPIR, while the C globals of the Host are in address space 0, the raw
    heap's.

    An internal or private global outside address space 0 and the
    `llvm.metadata` section, whose every symbol use is an
    `llvm.mlir.addressof` in a function, moves to address space 0 when every
    address computed from it is only offset (`llvm.getelementptr`), loaded
    or stored through or stored, used by a memory intrinsic, compared
    (`llvm.icmp`), converted to an integer, selected, forwarded to a block
    argument or cast to address space 0, and every other pointer such an
    operation combines it with is one of those addresses or a null, undef or
    poison constant. Those addresses then are address space 0 pointers, the
    constants are rebuilt in address space 0, and the casts go. Any other
    global is left alone.
  }];
}
def ZeroPoisonCallArgumentsPass
    : Pass<"vrc-zero-poison-call-arguments", "mlir::ModuleOp"> {
  let summary = "Refine poison call arguments to zeros";
  let description = [{
    When every call of an internal function passes the same constant for a
    parameter, Clang's IPSCCP uses the constant in the function and passes
    poison in the calls (a variadic printf wrapper that is always called
    with one buffer, for example). The Host recovery raises no
    `llvm.mlir.poison`, and poison may be refined to any value, so a
    poison integer, float or pointer whose only uses are operands of
    `llvm.call` becomes a zero of its type. Poison with another use or of
    another type is left alone.
  }];
}
def RaiseLLVMToScalarPass : Pass<"vrc-raise-llvm-to-scalar", "mlir::ModuleOp"> {
  let summary = "Raise proven scalar LLVM functions and CFG to func/arith/cf";
  let description = [{
    Fully converts the supported scalar subset of LLVM dialect. Preserves SSA
    block arguments, branch operands, source locations, and nsw/nuw flags.
    Unsupported memory, pointer, poison, ABI or instruction semantics fail with
    a diagnostic rather than being left in a supposedly recovered module.
    The opt-in portable-i32-bitwise mode accepts target code-generation hints
    only for single-block C-convention leaves with i32 constants, bitwise
    operations and a return. It verifies an integer result range when present.
    This is the first stage of comprehensive high-level recovery; it does not
    claim memref, affine, GPU or barrier/dependence recovery.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect",
                           "mlir::func::FuncDialect"];
  let options = [
    Option<"portableI32Bitwise", "portable-i32-bitwise", "bool", "false",
           "Recover target-independent i32 bitwise leaves with code-generation hints">
  ];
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
    arrays retain their higher-level representation. A variadic function, a
    variadic call or a va_* operation is rejected: vrc-lower-host-variadics
    lowers them first.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect",
                           "vrc::udonhl::UdonHLDialect"];
}
#endif
