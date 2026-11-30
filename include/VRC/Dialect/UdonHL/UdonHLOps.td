include "VRC/Dialect/UdonHL/UdonHLAttrs.td"
include "VRC/Dialect/UdonHL/UdonHLTypes.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def UdonHL_GlobalOp : Op<UdonHL_Dialect, "global",
    [Symbol, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Define instance-local storage for a C global";
  let description = [{
    `relocations` patches 32-bit words of the initializer whose value is only
    known once the raw heap is laid out. Each entry is a dictionary with a
    word-aligned byte `offset` inside the object and either

    - `symbol` and `addend`: the word is the logical byte address of the
      internal address-space-zero global `symbol` plus `addend`, the image of
      a pointer-typed C initializer; or
    - `assigned_buffer`: the word is the token of the compiler-assigned Unity
      buffer described by the attributes of a `vrc.assigned_buffer`.

    The initializer bytes under a relocation are ignored.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$storage_type,
    OptionalAttr<AnyAttr>:$initial_value, StrAttr:$linkage,
    DefaultValuedAttr<I32Attr, "0">:$address_space,
    DefaultValuedAttr<I64Attr, "1">:$alignment, UnitAttr:$constant,
    OptionalAttr<ArrayAttr>:$relocations);
  let hasVerifier = 1;
  let builders = [
    OpBuilder<(ins "::llvm::StringRef":$sym_name,
                   "::mlir::Type":$storage_type,
                   "::mlir::Attribute":$initial_value,
                   "::llvm::StringRef":$linkage, "int32_t":$address_space,
                   "int64_t":$alignment, "bool":$constant), [{
      build($_builder, $_state, sym_name, storage_type, initial_value, linkage,
            address_space, alignment, constant, ::mlir::ArrayAttr());
    }]>
  ];
  let extraClassDeclaration = [{
    /// Byte size of the object when the storage is a serialized byte array or
    /// a scalar the raw memory model supports.
    std::optional<uint64_t> getObjectByteSize();
  }];
}
def UdonHL_AddressOfOp : Op<UdonHL_Dialect, "address_of",
    [Pure, SymbolUserOpInterface]> {
  let summary = "Return the logical byte address of a C global";
  let arguments = (ins FlatSymbolRefAttr:$global);
  let results = (outs UdonHL_PtrType:$result);
  let assemblyFormat = "$global attr-dict `:` type($result)";
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(::mlir::SymbolTableCollection &symbolTable);
  }];
}
def UdonHL_AllocaOp : Op<UdonHL_Dialect, "alloca"> {
  let summary = "Allocate automatic C byte storage";
  let arguments = (ins I32:$byte_size, I64Attr:$alignment);
  let results = (outs UdonHL_PtrType:$result);
  let hasVerifier = 1;
}
def UdonHL_HeapAllocOp : Op<UdonHL_Dialect, "heap_alloc"> {
  let summary = "Allocate logical heap storage";
  let arguments = (ins I32:$byte_size, I64Attr:$alignment,
    UdonHL_MemoryKindAttr:$memory_kind);
  let results = (outs UdonHL_PtrType:$result, I1:$success);
  let hasVerifier = 1;
}
def UdonHL_HeapFreeOp : Op<UdonHL_Dialect, "heap_free"> {
  let summary = "Release logical heap storage";
  let arguments = (ins UdonHL_PtrType:$pointer);
}
def UdonHL_PtrAddOp : Op<UdonHL_Dialect, "ptr_add", [Pure]> {
  let summary = "Add a signed byte offset to a logical pointer";
  let arguments = (ins UdonHL_PtrType:$pointer, I32:$byte_offset);
  let results = (outs UdonHL_PtrType:$result);
  let hasVerifier = 1;
}
def UdonHL_PtrToIntOp : Op<UdonHL_Dialect, "ptrtoint", [Pure]> {
  let summary = "Convert a logical pointer to its u32 byte address";
  let description = [{
    The address of a pointer made from a nonzero constant address by
    `udonhl.inttoptr` is that constant, which the folder returns: a function
    id stored as a pointer folds back to its constant. Function ids are
    never 0, and the null pointer keeps the lowering of its comparisons.
  }];
  let arguments = (ins UdonHL_PtrType:$pointer);
  let results = (outs I32:$result);
  let hasFolder = 1;
}
def UdonHL_IntToPtrOp : Op<UdonHL_Dialect, "inttoptr", [Pure]> {
  let summary = "Convert a u32 byte address to a logical pointer";
  let arguments = (ins I32:$address);
  let results = (outs UdonHL_PtrType:$result);
}
def UdonHL_RefCmpOp : Op<UdonHL_Dialect, "ref_cmp", [Pure]> {
  let summary = "Compare two managed Udon object references";
  let arguments = (ins UdonHL_PtrType:$lhs, UdonHL_PtrType:$rhs,
    StrAttr:$predicate);
  let results = (outs I1:$result);
  let hasVerifier = 1;
}
def UdonHL_LoadOp : Op<UdonHL_Dialect, "load"> {
  let summary = "Load a scalar or vector through the C byte memory model";
  let arguments = (ins UdonHL_PtrType:$pointer, I64Attr:$alignment,
    UnitAttr:$volatile_);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def UdonHL_StoreOp : Op<UdonHL_Dialect, "store"> {
  let summary = "Store a scalar or vector through the C byte memory model";
  let arguments = (ins AnyType:$value, UdonHL_PtrType:$pointer,
    I64Attr:$alignment, UnitAttr:$volatile_);
  let hasVerifier = 1;
}
def UdonHL_VariableLoadOp : Op<UdonHL_Dialect, "variable_load",
    [MemoryEffects<[MemRead]>, SymbolUserOpInterface]> {
  let summary = "Read a C global that is held in a named Udon variable";
  let description = [{
    A `udonhl.global` marked `vrc.udon_variable` has no byte address: it is a
    named Udon heap slot that persists across events and continuations and is
    read and written only by these two operations.
  }];
  let arguments = (ins FlatSymbolRefAttr:$variable);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$variable attr-dict `:` type($result)";
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(::mlir::SymbolTableCollection &symbolTable);
  }];
}
def UdonHL_VariableStoreOp : Op<UdonHL_Dialect, "variable_store",
    [MemoryEffects<[MemWrite]>, SymbolUserOpInterface]> {
  let summary = "Write a C global that is held in a named Udon variable";
  let arguments = (ins AnyType:$value, FlatSymbolRefAttr:$variable);
  let assemblyFormat = "$value `,` $variable attr-dict `:` type($value)";
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(::mlir::SymbolTableCollection &symbolTable);
  }];
}
def UdonHL_CheckedAssignedBufferResolveOp : Op<UdonHL_Dialect,
    "checked_assigned_buffer_resolve", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Resolve an active mutable cl_mem to its assigned Unity buffer token";
  let arguments = (ins UdonHL_PtrType:$logical_handle,
    AnyType:$assigned_buffer, UdonHL_PtrType:$output_cell);
  let results = (outs I32:$status);
  let assemblyFormat = "$logical_handle `,` $assigned_buffer `,` $output_cell attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}
def UdonHL_MemcpyOp : Op<UdonHL_Dialect, "memcpy"> {
  let summary = "Copy non-overlapping byte ranges";
  let arguments = (ins UdonHL_PtrType:$destination,
    UdonHL_PtrType:$source, I32:$byte_size);
  let hasVerifier = 1;
}
def UdonHL_MemmoveOp : Op<UdonHL_Dialect, "memmove"> {
  let summary = "Copy possibly-overlapping byte ranges";
  let arguments = (ins UdonHL_PtrType:$destination,
    UdonHL_PtrType:$source, I32:$byte_size);
  let hasVerifier = 1;
}
def UdonHL_MemsetOp : Op<UdonHL_Dialect, "memset"> {
  let summary = "Fill a byte range";
  let arguments = (ins UdonHL_PtrType:$destination, I8:$byte_value,
    I32:$byte_size);
}
def UdonHL_LifetimeStartOp : Op<UdonHL_Dialect, "lifetime_start"> {
  let summary = "Mark the start of an automatic allocation lifetime";
  let arguments = (ins UdonHL_PtrType:$pointer, I32:$byte_size);
}
def UdonHL_LifetimeEndOp : Op<UdonHL_Dialect, "lifetime_end"> {
  let summary = "Mark the end of an automatic allocation lifetime";
  let arguments = (ins UdonHL_PtrType:$pointer, I32:$byte_size);
}
def UdonHL_ArrayViewOp : Op<UdonHL_Dialect, "array_view"> {
  let summary = "View an Udon typed array using C byte semantics";
  let arguments = (ins AnyType:$array, I32Attr:$element_byte_size,
    UdonHL_MemoryKindAttr:$memory_kind);
  let results = (outs UdonHL_PtrType:$result);
  let hasVerifier = 1;
}
def UdonHL_StringLengthOp : Op<UdonHL_Dialect, "string_length", [Pure]> {
  let summary = "Read the UTF-16 code-unit length of an immutable Udon string";
  let arguments = (ins UdonHL_PtrType:$string);
  let results = (outs I32:$result);
  let hasVerifier = 1;
}
def UdonHL_StringCodeUnitOp : Op<UdonHL_Dialect, "string_code_unit", [Pure]> {
  let summary = "Read one UTF-16 code unit from an immutable Udon string";
  let arguments = (ins UdonHL_PtrType:$string, I32:$index);
  let results = (outs I32:$result);
  let hasVerifier = 1;
}
def UdonHL_StringFromUtf16Op : Op<UdonHL_Dialect, "string_from_utf16",
    [MemoryEffects<[MemRead]>]> {
  let summary = "Create an Udon string from UTF-16 code units in C memory";
  let description = [{
    Reads `count` little-endian 16-bit code units starting at the raw C
    pointer `units` and returns a new `System.String` (address space 200)
    holding a copy of them. `count` must not be negative.
  }];
  let arguments = (ins UdonHL_PtrType:$units, I32:$count);
  let results = (outs UdonHL_PtrType:$result);
  let assemblyFormat = "$units `,` $count attr-dict `:` qualified(type($units)) `->` qualified(type($result))";
  let hasVerifier = 1;
}
def UdonHL_RawMemoryArrayOp : Op<UdonHL_Dialect, "raw_memory_array", [Pure]> {
  let summary = "The raw heap as an Udon int array";
  let description = [{
    Returns the `SystemInt32Array` (address space 201) that holds the raw C
    memory: the array itself, so an extern that writes its elements writes
    the C objects. Element `i` holds the bytes `4 * i` to `4 * i + 3`.
  }];
  let results = (outs UdonHL_PtrType:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}
def UdonHL_RawWordIndexOp : Op<UdonHL_Dialect, "raw_word_index", [Pure]> {
  let summary = "The raw heap element that holds a C address";
  let description = [{
    Returns the index of the `udonhl.raw_memory_array` element that holds
    the byte at the raw C pointer `pointer`: the byte address divided by
    four. The pointer is 4-byte aligned for the element to start at it.
  }];
  let arguments = (ins UdonHL_PtrType:$pointer);
  let results = (outs I32:$result);
  let assemblyFormat = "$pointer attr-dict `:` qualified(type($pointer))";
  let hasVerifier = 1;
}
def UdonHL_Int32ArrayLengthOp : Op<UdonHL_Dialect, "i32_array_length", [Pure]> {
  let summary = "Read the length of a caller-owned Udon int array";
  let arguments = (ins UdonHL_PtrType:$array);
  let results = (outs I32:$result);
  let hasVerifier = 1;
}
def UdonHL_Int32ArrayGetOp : Op<UdonHL_Dialect, "i32_array_get", [Pure]> {
  let summary = "Read one element from a caller-owned Udon int array";
  let arguments = (ins UdonHL_PtrType:$array, I32:$index);
  let results = (outs I32:$result);
  let hasVerifier = 1;
}
def UdonHL_Int32ArraySetOp : Op<UdonHL_Dialect, "i32_array_set"> {
  let summary = "Write one element of a caller-owned Udon int array";
  let arguments = (ins UdonHL_PtrType:$array, I32:$index, I32:$value);
  let hasVerifier = 1;
}
def UdonHL_VaStackGetOp : Op<UdonHL_Dialect, "va_stack_get",
    [MemoryEffects<[MemRead]>]> {
  let summary = "Read one word of the Host variadic argument stack";
  let description = [{
    The va stack is one `SystemInt32Array` of the program, separate from
    the raw heap, that holds the variadic arguments of every variadic call
    (`vrc-lower-host-variadics`). A C `va_list` holds a word index into it.
    The module attribute `vrc.va_stack_words` is its length, and an index
    outside it is undefined behavior, as reading an argument that was not
    passed is in C.
  }];
  let arguments = (ins I32:$index);
  let results = (outs I32:$result);
  let assemblyFormat = "`[` $index `]` attr-dict `:` type($result)";
}
def UdonHL_VaStackSetOp : Op<UdonHL_Dialect, "va_stack_set",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Write one word of the Host variadic argument stack";
  let arguments = (ins I32:$value, I32:$index);
  let assemblyFormat = "$value `,` `[` $index `]` attr-dict `:` type($value)";
}
def UdonHL_ByteHeapLoadOp : Op<UdonHL_Dialect, "byte_heap_load",
    [MemoryEffects<[MemRead]>]> {
  let summary = "Read one byte of the Host Byte heap";
  let description = [{
    The Byte heap is one `SystemByteArray` of the program, separate from the
    raw heap, that holds the Host objects `vrc-place-host-objects` moved out
    of the raw heap; the module attribute `vrc.byte_heap` describes it. A
    pointer that may address such an object holds a Byte heap address, the
    element index of the byte it points to (never 0), instead of a raw-heap
    byte address: the placement proves that the address is only ever
    offset, forwarded and accessed, or compared or subtracted with an
    address inside the same object (or compared with null), where the
    element index gives the C result. An i8 result is the byte,
    zero-extended in its Udon slot like a raw i8 load; an i1 result is
    whether the byte is nonzero, like a raw i1 load.
  }];
  let arguments = (ins UdonHL_PtrType:$address);
  let results = (outs AnyTypeOf<[I1, I8]>:$result);
  let assemblyFormat = "$address attr-dict `:` qualified(type($address)) `->` type($result)";
}
def UdonHL_ByteHeapStoreOp : Op<UdonHL_Dialect, "byte_heap_store",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Write one byte of the Host Byte heap";
  let description = [{
    Writes the low 8 bits of an i8 `value`, or 1 for a true and 0 for a
    false i1 `value` as a raw i1 store does, at the Byte heap address
    `address` (see `udonhl.byte_heap_load`).
  }];
  let arguments = (ins AnyTypeOf<[I1, I8]>:$value, UdonHL_PtrType:$address);
  let assemblyFormat = "$value `,` $address attr-dict `:` type($value) `,` qualified(type($address))";
}
def UdonHL_ByteHeapCopyOp : Op<UdonHL_Dialect, "byte_heap_copy",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy bytes to, from or within the Host Byte heap";
  let description = [{
    Copies `byte_size` bytes from `source` to `destination` with memmove
    semantics: the `udonhl.memcpy` or `udonhl.memmove` of an object
    `vrc-place-host-objects` moved to the Byte heap. An end is a Byte heap
    address (see `udonhl.byte_heap_load`) unless `raw_source` or
    `raw_destination` makes it a raw-heap byte address; the placement
    resolves the heap of each end at compile time, and at most one end is
    raw. Its Udon lowering is one `Buffer.BlockCopy`.
  }];
  let arguments = (ins UdonHL_PtrType:$destination, UdonHL_PtrType:$source,
    I32:$byte_size, UnitAttr:$raw_destination, UnitAttr:$raw_source);
  let assemblyFormat = "$destination `,` $source `,` $byte_size attr-dict `:` qualified(type($destination)) `,` qualified(type($source))";
  let hasVerifier = 1;
}
def UdonHL_ByteHeapFillOp : Op<UdonHL_Dialect, "byte_heap_fill",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Fill a byte range of the Host Byte heap";
  let description = [{
    Writes the low 8 bits of `byte_value` to the `byte_size` bytes from the
    Byte heap address `destination` (see `udonhl.byte_heap_load`): the
    `udonhl.memset` of an object `vrc-place-host-objects` moved to the Byte
    heap. A zero fill lowers to one `Array.Clear`.
  }];
  let arguments = (ins UdonHL_PtrType:$destination, I8:$byte_value,
    I32:$byte_size);
  let assemblyFormat = "$destination `,` $byte_value `,` $byte_size attr-dict `:` qualified(type($destination))";
}
def UdonHL_TypedHeapLoadOp : Op<UdonHL_Dialect, "typed_heap_load",
    [MemoryEffects<[MemRead]>]> {
  let summary = "Read one element of the Host Int32, Single or UInt16 heap";
  let description = [{
    The Int32, Single and UInt16 heaps are a `SystemInt32Array`, a
    `SystemSingleArray` and a `SystemUInt16Array` of the program, separate
    from the raw heap, that hold the `int32_t`, `uint32_t` and pointer parts,
    the `float` parts and the `int16_t` and `uint16_t` parts of the Host
    objects `vrc-place-host-objects` split out of the raw heap; the module
    attribute `vrc.typed_heaps` describes them. `index` is an element index,
    which the placement computes at compile time from the record and the
    field the access reaches; a pointer into such an object is never an
    element index (`udonhl.typed_heap_store`). `heap` is `"Int32"` (an i32 or
    pointer result), `"Single"` (an f32 result, with no bit conversion) or
    `"UInt16"` (an i16 result, zero-extended in its Udon slot like a raw i16
    load).
  }];
  let arguments = (ins StrAttr:$heap, I32:$index);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$heap `[` $index `]` attr-dict `:` type($result)";
  let hasVerifier = 1;
}
def UdonHL_TypedHeapStoreOp : Op<UdonHL_Dialect, "typed_heap_store",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Write one element of the Host Int32, Single or UInt16 heap";
  let description = [{
    Writes `value` to the element `index` of the heap `heap` (see
    `udonhl.typed_heap_load`); the UInt16 heap takes the low 16 bits of an
    i16 `value`.
  }];
  let arguments = (ins AnyType:$value, StrAttr:$heap, I32:$index);
  let assemblyFormat = "$value `,` $heap `[` $index `]` attr-dict `:` type($value)";
  let hasVerifier = 1;
}
def UdonHL_TypedHeapCopyOp : Op<UdonHL_Dialect, "typed_heap_copy",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy elements within the Host Int32, Single or UInt16 heap";
  let description = [{
    Copies `count` elements from the element `source` to the element
    `destination` of the heap `heap` (see `udonhl.typed_heap_load`), with
    memmove semantics: one part of the `udonhl.memcpy` or `udonhl.memmove`
    of whole records of split objects. Its Udon lowering is one
    `Array.Copy`.
  }];
  let arguments = (ins StrAttr:$heap, I32:$destination, I32:$source,
    I32:$count);
  let assemblyFormat = "$heap `[` $destination `]` `,` `[` $source `]` `,` $count attr-dict";
  let hasVerifier = 1;
}
def UdonHL_TypedHeapClearOp : Op<UdonHL_Dialect, "typed_heap_clear",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Zero elements of the Host Int32, Single or UInt16 heap";
  let description = [{
    Zeroes `count` elements from the element `index` of the heap `heap` (see
    `udonhl.typed_heap_load`): one part of the zero `udonhl.memset` of whole
    records of split objects. Its Udon lowering is one `Array.Clear`.
  }];
  let arguments = (ins StrAttr:$heap, I32:$index, I32:$count);
  let assemblyFormat = "$heap `[` $index `]` `,` $count attr-dict";
  let hasVerifier = 1;
}
def UdonHL_FloatToDoubleBitsOp : Op<UdonHL_Dialect, "float_to_double_bits",
    [Pure]> {
  let summary = "The i64 bits of a float widened to double";
  let description = [{
    `fpext` to f64 then a bitcast to i64, as one operation: the Host has no
    double storage, so a double travels as its bits (a double variadic
    argument, say). Its Udon lowering is `System.Convert.ToDouble(Single)`
    then `System.BitConverter.DoubleToInt64Bits`, and the `SystemDouble` in
    between is a transient of the lowering. Every float widens exactly.
  }];
  let arguments = (ins F32:$value);
  let results = (outs I64:$result);
  let assemblyFormat = "$value attr-dict";
}
def UdonHL_DoubleBitsToFloatOp : Op<UdonHL_Dialect, "double_bits_to_float",
    [Pure]> {
  let summary = "The float nearest to the double with the given i64 bits";
  let description = [{
    A bitcast of i64 bits to f64 then `fptrunc` to f32, as one operation:
    `System.BitConverter.Int64BitsToDouble` then
    `System.Convert.ToSingle(Double)`, which rounds to nearest, ties to
    even, like `fptrunc`. The `SystemDouble` in between is a transient of
    the lowering.
  }];
  let arguments = (ins I64:$bits);
  let results = (outs F32:$result);
  let assemblyFormat = "$bits attr-dict";
}
def UdonHL_SpillStoreOp : Op<UdonHL_Dialect, "spill_store"> {
  let summary = "Store an SSA value in a statically allocated typed spill bank";
  let arguments = (ins AnyType:$value, StrAttr:$storage_key, I32Attr:$index);
  let assemblyFormat = "$value `[` $index `]` attr-dict `:` type($value)";
}
def UdonHL_SpillLoadOp : Op<UdonHL_Dialect, "spill_load"> {
  let summary = "Load an SSA value from a statically allocated typed spill bank";
  let arguments = (ins StrAttr:$storage_key, I32Attr:$index);
  let results = (outs AnyType:$value);
  let assemblyFormat = "`[` $index `]` attr-dict `:` type($value)";
}
def UdonHL_LiteralMaterializeOp : Op<UdonHL_Dialect,
    "literal_materialize"> {
  let summary = "Materialize one allocator-selected typed literal into writable storage";
  let arguments = (ins AnyAttr:$literal, StrAttr:$literal_key,
    StrAttr:$instance_id, StrAttr:$recipe, StrAttr:$storage_domain,
    StrAttr:$physical_type, I32Attr:$color, ArrayAttr:$seed_bindings,
    ArrayAttr:$required_externs, I32Attr:$helper_scratch,
    I32Attr:$generated_version);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}
def UdonHL_CallOp : Op<UdonHL_Dialect, "call", [SymbolUserOpInterface]> {
  let summary = "C call with explicit recursion/suspension policy";
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$args,
                       UdonHL_CallPolicyAttr:$call_policy);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $results)";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::LogicalResult verifySymbolUses(::mlir::SymbolTableCollection &symbolTable);
  }];
}
def UdonHL_ExternCallOp : Op<UdonHL_Dialect, "extern_call",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Call a static Udon extern by its signature";
  let description = [{
    Calls the static Udon extern named by `signature`, for example
    `UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle`. The operands are
    the extern's parameters in order and the optional result is its return
    value. Every operand and result has an Udon storage type. In an extern
    stub (an `llvm.func` body) a `udon_string_t` or `udon_int32_array_t` is
    an `!llvm.ptr<200>` or `!llvm.ptr<201>`, which the Host recovery raises
    to the UdonHL object pointer. The extern may have any effect, so the
    operation is never merged or dropped.
  }];
  let arguments = (ins StrAttr:$signature, Variadic<AnyType>:$args);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$signature `(` $args `)` attr-dict `:` functional-type($args, $results)";
  let hasVerifier = 1;
}
def UdonHL_FrameCreateOp : Op<UdonHL_Dialect, "frame_create"> {
  let summary = "Create a persistent continuation frame";
  let arguments = (ins I32:$execution_id, I32Attr:$layout_version,
    ArrayAttr:$slot_types);
  let results = (outs UdonHL_FrameType:$frame);
  let assemblyFormat = "$execution_id attr-dict `:` type($execution_id) `->` type($frame)";
  let hasVerifier = 1;
}
def UdonHL_FrameStoreOp : Op<UdonHL_Dialect, "frame_store"> {
  let summary = "Store one live value into a continuation frame slot";
  let arguments = (ins UdonHL_FrameType:$frame, AnyType:$value,
    I32Attr:$layout_version, I32Attr:$slot, ArrayAttr:$slot_types);
  let assemblyFormat = "$frame `[` $slot `]` `,` $value attr-dict `:` type($value)";
  let hasVerifier = 1;
}
def UdonHL_FrameLoadOp : Op<UdonHL_Dialect, "frame_load"> {
  let summary = "Restore one live value from a continuation frame slot";
  let arguments = (ins UdonHL_FrameType:$frame, I32Attr:$layout_version,
    I32Attr:$slot, ArrayAttr:$slot_types);
  let results = (outs AnyType:$value);
  let assemblyFormat = "$frame `[` $slot `]` attr-dict `:` type($value)";
  let hasVerifier = 1;
}
def UdonHL_ResumeDispatchOp : Op<UdonHL_Dialect, "resume_dispatch", [Terminator]> {
  let summary = "Dispatch a persisted continuation state to its resume block";
  let arguments = (ins UdonHL_FrameType:$frame, I32:$state,
    DenseI32ArrayAttr:$registered_states);
  let successors = (successor VariadicSuccessor<AnySuccessor>:$destinations);
  let hasVerifier = 1;
}
def UdonHL_SuspendOp : Op<UdonHL_Dialect, "suspend", [Terminator]> {
  let summary = "End the current Udon event and persist a continuation";
  let arguments = (ins UdonHL_FrameType:$frame, Optional<AnyType>:$token,
    UdonHL_SuspendReasonAttr:$reason, I32Attr:$resume_state,
    I32Attr:$completion_slot);
  let hasVerifier = 1;
}
def UdonHL_AsyncResumeOp : Op<UdonHL_Dialect, "async_resume"> {
  let summary = "Resume one statically identified Udon coroutine continuation";
  let description = [{
    Requests the statically routed continuation frame_id/resume_pc. Udon
    lowering records it in a one-element ready slot that the completion event
    drains after the current activation returns, so continuations never nest
    through static return slots. A zero frame_id is a no-op. This operation
    does not imply a scheduler, queue, polling loop, or dynamic frame
    allocation.
  }];
  let arguments = (ins I32:$frame_id, I32:$resume_pc);
}
def UdonHL_AsyncResumePointOp : Op<UdonHL_Dialect, "async_resume_point"> {
  let summary = "Mark one statically routed coroutine resume target";
  let arguments = (ins I32Attr:$frame_id, I32Attr:$resume_pc);
}
def UdonHL_AsyncEnterOp : Op<UdonHL_Dialect, "async_enter"> {
  let summary = "Enter one statically selected coroutine resume target";
  let arguments = (ins I32Attr:$frame_id, I32Attr:$resume_pc);
}
def UdonHL_AsyncBindEventOp : Op<UdonHL_Dialect, "async_bind_event"> {
  let summary = "Bind one VRC completion event to a canonical async object";
  let arguments = (ins AnyType:$event, I32Attr:$object_id);
  let hasVerifier = 1;
}
