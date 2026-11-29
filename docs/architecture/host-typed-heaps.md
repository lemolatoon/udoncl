# Typed heaps of Host storage

Status: design agreed 2026-11-29; stage 0 (VM verification of the
externs), stage 1 (the points-to analysis in `lib/Analysis`), stage 2 (the
placement pass and the Byte heap), stage 3 (`memcpy`, `memmove` and
`memset` as `Buffer.BlockCopy` and `Array.Clear`) and the comparisons and
differences of addresses within one Byte heap object done 2026-11-29, the
other stages not implemented.

Today every Host C object that is not promoted to a Udon variable lives in
the raw heap: one `SystemInt32Array` (`__vrc_raw_heap`) addressed by byte
offsets, with `int8_t`/`int16_t` packed into words and `float` stored as
bits ([host-libc.md](host-libc.md#udon-externs)). Raw-memory lowering is
about half of all EXTERNs of the generated Host `.uasm` (48-56% statically
over the example Hosts and the UdonLibC tests; 45-53% dynamically in the
printf, sort and streams harnesses), and a byte, a `uint16_t` or a struct
copy is far dearer than a word.

Typed heaps stop forcing every object into the raw heap. An object whose
types are statically known lives in typed Udon arrays, and explicit
conversion code is inserted only where a type is reinterpreted.

## Heaps

| Heap | Udon array | Holds |
| --- | --- | --- |
| Int32 | `SystemInt32Array` | the raw heap (default) and the `int32_t`, `uint32_t` and pointer parts of split objects |
| Single | `SystemSingleArray` | `float` parts |
| Byte | `SystemByteArray` | `int8_t`, `uint8_t`, `char` and `_Bool` parts |
| UInt16 | `SystemUInt16Array` | `int16_t` and `uint16_t` parts |

An Int64 heap comes later. The raw heap stays an Int32 heap and keeps its
layout and contracts.

## Layout: partial structs

- A struct is first flattened: nested structs and in-struct arrays
  (`int v[4]`, `char name[16]`) become their scalar fields in declaration
  order.
- The flattened fields are split per (struct type, field primitive type)
  into *partial structs*: one per heap that holds at least one field.
- Within a heap a partial struct is stored as an array of structures (AoS)
  per element, not one array per field (SoA). One element of a struct, and
  any run of consecutive elements, is then one contiguous range in each
  heap, so a struct copy is one copy per heap.
- Padding is stored nowhere. A scalar or a plain array (`float w[64]`) is
  the degenerate case of one partial struct in one heap.
- `float` and `int` bits are converted only where a type is reinterpreted;
  a `float` in the Single heap is a `float`.

Example, `struct S { int a; float b; int c; char tag; } s[N];` (`sizeof`
16, `c` at offset 8):

```text
Int32  heap: [a0, c0, a1, c1, ..., a(N-1), c(N-1)]   2 slots per element
Single heap: [b0, b1, ..., b(N-1)]                    1 slot
Byte   heap: [tag0, tag1, ..., tag(N-1)]              1 slot
```

Flattening, `struct T { int v[4]; char name[16]; struct S inner; }`: the
Int32 part is `v[0..3], inner.a, inner.c` (6 slots), the Byte part
`name[0..15], inner.tag` (17 slots), and the Single part `inner.b`.

## Pointers and accesses

- A pointer value stays a logical, contiguous C byte address within its
  object: `sizeof`, `offsetof` and the offsets of pointer arithmetic keep
  their C meaning. A pointer to a split object is never observed as an
  integer beyond its own object (the eligibility rule below), so a split
  object needs no raw-heap address range at all: an address of it is its
  address in its typed heap (stage 2: the Byte heap element index, the
  object's base plus the byte offset). A comparison or difference of two
  addresses inside one Byte heap object, and a comparison with null, keep
  their C result ([below](#pointer-comparisons-and-differences)).
- Every access to a split object is resolved at compile time to a (heap,
  element index) pair. `s[i].c` is the Int32 element `base + 2*i + 1`,
  `s[i].b` the Single element `base + i`, `s[i].tag` the Byte element
  `base + i`.
- A constant-size struct `memcpy`, `memset` or assignment expands into one
  copy per part: one `Array.Copy` or `Buffer.BlockCopy` each (`Array.Clear`
  for a zero `memset`).
- There is no run-time address translation and no table of address ranges.
  An access that cannot be resolved statically does not reach a split
  object by construction (the eligibility rule below).

## Eligibility

The rule applies to every object: globals, statics, locals (allocas, which
already get a static range because the Host has no recursion), and the
qualifying `malloc` results below.

An object is split only when every use of every pointer to it can be traced
and is a typed access of a known type, including a constant-size
whole-struct copy. Anything else keeps the object in the raw heap:

- a pointer of unknown origin, or one that escapes to code the analysis
  does not see (an extern, an untracked function pointer target);
- a `char *` byte walk through a struct;
- `inttoptr` (and a pointer to integer round trip);
- a comparison or difference of addresses that may be of two objects or of
  raw memory, and any other integer use of an address (a comparison or
  difference within one Byte heap object, or a comparison with null, is
  allowed);
- a variable-size `memcpy`, `memmove` or `memset` of an object of several
  parts (an object of one Byte part takes any size, stage 3), or one whose
  end may be the object or raw memory at run time;
- a union read as a different member type than was stored;
- the raw-heap contracts: `udonRawMemoryArray`/`udonRawMemoryWordIndex`,
  the host pointer of an asynchronous buffer upload or readback, and
  `udonhl.string_from_utf16`.

The reason each object stayed in the raw heap is recorded in
`storage-report.json`, next to the existing `raw_objects` reasons
(`rawFallbackReason` in `LowerScalar.cpp`).

### Unions

- A union that stays eligible (every read is of the member type last stored
  through the same traced pointer, or a conversion is inserted) is one
  array: Int32 when every member is a multiple of 4 bytes, otherwise Byte,
  with conversion code at the reinterpreting accesses.
- A union reinterpreted across types in a way the analysis cannot pair with
  a conversion (Picolibc's `vfprintf` `union u { char buf[]; ... }` written
  as `int` and read as `char`) stays in the raw heap.

### malloc

A `malloc` call is replaced by a static typed slot only when all hold:

1. the size is a compile-time constant;
2. the call is known to execute at most once in the whole program: not in
   a loop, and not in a function called more than once or an unknown number
   of times. Udon exports run repeatedly, so this is mainly init-time code;
3. the eligibility rule holds for the result.

`free` of such a slot becomes a no-op, and any `realloc` use disqualifies
it. The slot is zero-initialized, as nano-malloc zeroes every block. Every
other `malloc` stays in nano-malloc in the raw heap. There is no typed
allocator and no heap growth.

## Contracts

- The Int32 raw heap keeps every existing contract unchanged:
  `<udoncl/raw_memory.h>`, the manifest `program.raw_heap_slot`,
  `raw_heap_initializer` (`raw-heap.bytes`) and `raw_heap_words`,
  `program.async_commands.raw_heap_slot`, and the
  `GeneratedBindingFinalizer` that packs the image into the `int[]` public
  variable.
- A new heap needs no manifest field and no binding change: its initial
  image is staged in the raw heap image and copied into the heap by the
  program itself (stage 2). Its own initializer image and manifest fields,
  validated like the raw heap's by `ArtifactManifestValidator`, would
  avoid the staging copy but need a `unity/Packages` change.
- `storage-report.json` records the placement of every object: its heap or
  heaps, the partial structs with their slot counts and base elements, and
  the reason of every raw object.

## Cheaper raw heap

The raw heap itself also gets cheaper, independent of splitting:

- a byte load or store uses `Buffer.GetByte`/`Buffer.SetByte` on the Int32
  array instead of a packed read-modify-write;
- `memcpy` and `memmove` are one `Buffer.BlockCopy` (memmove semantics);
- `memset` is `Array.Clear`, or a fill for a nonzero byte;
- `float` keeps `BitConverter.Int32BitsToSingle`/`SingleToInt32Bits`, as
  today.

## Cost per access

EXTERNs per access. "Today" is measured with the interpreter of
`tests/build/udon_uasm.py` (survey of 2026-11-29: one export, a dynamic
index `g[i]` into an address-taken static array, minus the export's own
baseline) and includes the address arithmetic. The other columns are
estimates counted from the extern list, not measured, and exclude the
element index arithmetic (about one add, plus one multiply for a stride).
The externs they rely on are verified on the editor VM (stage 0).

| Access | Today | Raw heap, cheaper | Typed heap |
| --- | --- | --- | --- |
| `int32_t` load or store | 4 | 4 | 1 (Get/Set) |
| `int32_t`, compile-time address | 1 | 1 | 1 |
| `uint8_t` load | 7 | 2 (`GetByte`, `ToInt32`) | 2 (Get, `ToInt32`) |
| `int8_t` load | 8 | 3 | 3 |
| `uint8_t` store | 14 | 3 (and, `ToByte`, `SetByte`) | 3 (and, `ToByte`, Set) |
| `uint16_t` load, aligned | 17 | about 3 (Get, shift, and) | 2 (Get, `ToInt32`) |
| `uint16_t` store | 29 | unchanged | 3 (and, `ToUInt16`, Set) |
| `float` load or store | 5 | 5 | 1 |
| 32-byte struct `memcpy` | 677 | 1 (`BlockCopy`) | 1 per part |
| 32-byte `memset` | 451 | 1 (`Array.Clear` for zero) | 1 per part |
| `int64_t` load | 15 | unchanged | unchanged (no Int64 heap yet) |

A typed `g[i]` today through `RaiseLLVMMemory`'s typed banks already costs
2 EXTERNs (11 instructions). A byte-address pointer whose element index is
not in reach adds a shift (or a division for a stride that is not a power
of two).

## Implementation

- Analysis: `HostPointsTo` (`include/VRC/Analysis/HostPointsTo.h`), the
  interprocedural, field-sensitive points-to analysis extracted from
  `FoldImmutableHostMemory.cpp`: `(object, base + stride*i)` targets per
  SSA value, store records per object, and the `exposed` and `clobbered`
  objects. It runs on UdonHL after `vrc-raise-llvm-raw-memory`;
  `vrc-test-host-points-to` prints it for lit tests.
  `FunctionPointerFlow`'s root, offset and struct-path TBAA machinery is
  not shared: it runs on the LLVM dialect (`llvm.getelementptr`, TBAA tags)
  and keeps only exact offsets, while `HostPointsTo` sees byte
  `udonhl.ptr_add` arithmetic, where no TBAA is left.
- Types: the layout is derived from the access types on UdonHL, where
  `HostPointsTo` runs, instead of carrying C struct types through
  `vrc-raise-llvm-raw-memory` (decided in stage 2). For an eligible object
  every offset class `base mod stride` is accessed with exactly one value
  type and width, and that is the partial struct; accesses of different
  types or widths that may share a byte reinterpret the object, which stays
  raw. C types would still be needed for what the accesses do not show:
  padding inside a constant-size `memcpy` of a struct that is never read
  field by field, and a union member that is only ever copied as a whole.
- Placement: `vrc-place-host-objects` decides each object's heap and
  partial structs from the analysis, rewrites typed accesses to (heap,
  index) and copies to per-part copies, and records the decision for
  `storage-report.json`.
- Unify with the existing typed path: `RaiseLLVMMemory`'s
  `MemoryPlan::canUseTyped` arrays and the `__vrc_global_bank_{i32,f32}`
  banks of `LowerScalar.cpp` become the Int32 and Single typed heaps instead
  of a second mechanism.

## Stages

Each stage is test-first (a failing test before each pass or lowering) with
fine-grained commits. Checks are functional; no performance measurement.

0. Verify on the real Udon VM the `Buffer` (`BlockCopy`, `GetByte`,
   `SetByte`, `ByteLength`), `BitConverter`, `Array.Clear`, `Array.Copy`
   and `Convert` externs and the `SystemByteArray`, `SystemUInt16Array` and
   `SystemSingleArray` `ctor`/`Get`/`Set` externs. Done; see below.
1. Extract the points-to analysis into `lib/Analysis`. Done.
2. The Byte heap and the placement pass. Done; see below.
3. `memcpy`/`memmove`/`memset` as `Buffer.BlockCopy` and `Array.Clear`.
   Done; see below.
4. The Single heap.
5. The UInt16 heap.
6. One-shot constant-size `malloc` calls as static typed slots.
7. Functions that receive both raw and Byte heap pointers (`strlen`,
   `memcpy` and the other libc string functions called on many buffers)
   cloned per heap combination of their pointer arguments, like the clones
   of the function-pointer specialization, so the objects they reach no
   longer stay raw as `shared_with_raw_memory`; the clone counts and the
   code growth are recorded in `storage-report.json`. Decided 2026-11-29
   (Q18) as a separate stage after stages 4 to 6; not implemented.

### VM verification

Done 2026-11-29. Method: batchmode Unity 2022.3.22f1 in an isolated copy
of the test template; hand-written `.uasm` assembled with
`UAssemblyAssembler` and run on the SDK's editor `IUdonVM`
(`UdonEditorManager.ConstructUdonVM` and `Interpret`). This is not the
VRChat client's runtime allowlist. The probe (an editor script, the `.uasm`
programs and their results) is kept outside the repository, in the side
session notes of the survey. `tests/build/udon_uasm.py` still implements
only the Int32Array externs.

Every extern below was accepted, and every result matched .NET exactly:

- `Buffer.GetByte`/`SetByte` on an `int[]` (little-endian).
- `Buffer.BlockCopy`: within one `int[]`, overlapping forward and backward
  (memmove semantics), unaligned (byte 1 to 2, 7 bytes); between distinct
  `int[]`s; `int[]` to `float[]`, `byte[]` to `int[]`, `int[]` to
  `ushort[]`.
- `Buffer.ByteLength`: `int[5]` 20, `float[3]` 12, `byte[7]` 7,
  `ushort[3]` 6.
- `BitConverter.ToInt16`/`ToUInt16`/`ToInt32`/`ToSingle` at aligned and
  unaligned offsets; `SingleToInt32Bits`/`Int32BitsToSingle` preserve the
  bits, including -0.0, the NaN payload `0xFFC00001` and -Inf.
- `Array.Clear(int[] or byte[], 2, 3)`; the five-argument `Array.Copy` of
  `int`, `float` and `byte` arrays, which within one array behaves as
  memmove in both directions.
- `SystemByteArray`, `SystemUInt16Array` and `SystemSingleArray`: `ctor`
  (zero-initialized), `Get` and `Set`.
- `Convert.ToInt32(Byte)` and `Convert.ToInt32(UInt16)`.

`Convert.ToByte(Int32)` and `Convert.ToUInt16(Int32)` are *checked*: an
out-of-range value (300 or -1, 70000 or -1) throws `UdonVMException` and
halts the VM. Lowering therefore masks the value (`& 0xFF`, `& 0xFFFF`)
before every narrowing `Convert` and never relies on `Convert` to truncate;
the store costs in the table above already count that `and`.

### Stage 2: the placement pass and the Byte heap

Done 2026-11-29.

- Analysis: every `HostMemoryObject` lists its accesses (load, store, fill,
  copy source or destination, with the offset class, the width and the
  type) and the other uses of its addresses with a reason
  (`escape_to_extern`, `returned_to_udon`, `raw_heap_contract`,
  `variadic_argument`, `pointer_compare`, `pointer_to_integer`,
  `integer_to_pointer`, `masking`, `integer_use`, `unmodeled_operation`).
  Offsets, branches, calls of defined functions, returns from internal
  functions, selects and stores of an address into memory are flows the
  analysis follows, not uses. `vrc-test-host-points-to` prints both.
- Placement: `vrc-place-host-objects` places an internal global or an
  alloca of constant size in the Byte heap when its address has no other
  use and the object is neither exposed nor clobbered, every access is an
  i8 load or store inside the object, and every access that may reach it
  goes through an address that can only reach Byte heap objects (iterated
  to a fixed point). A dynamic byte offset is fine: every offset class of
  such an object is i8. Every other object keeps the raw heap and records
  `vrc.raw_heap_reason`: the address use above, `clobbered`,
  `address_exposed`, `unaccessed`, `bulk_memory_operation` (a
  constant-size memory operation, stage 3), `variable_size_memory_operation`,
  `out_of_bounds_access`, `reinterpreted_access`, `non_byte_access` (a
  typed object of another heap, stages 4 and 5; `_Bool` too for now),
  `relocated_initializer`, `shared_with_raw_memory`, `symbol_referenced`,
  `address_in_scalar_initializer`, `dynamic_size`, `unserializable_initializer`
  or `unsized_storage`.
- Representation: an address of a placed object is `udonhl.inttoptr` of its
  Byte heap base, advanced by the unchanged `udonhl.ptr_add`s, so an
  address advanced in a loop or passed to a function stays exact. Its
  accesses are `udonhl.byte_heap_load` and `udonhl.byte_heap_store`. A
  relocation of a raw global that names a placed object becomes the
  little-endian bytes of the heap address. The module attribute
  `vrc.byte_heap` holds the heap length, the initial image and the placed
  objects; every alloca is named `vrc.object_name = "<function>:alloca<n>"`
  before placement, which the raw-heap report keeps.
- Lowering: the heap is the `SystemByteArray` `__vrc_byte_heap`, created by
  an export with the other arrays the program allocates itself. A load is
  `SystemByteArray.Get` and `Convert.ToInt32(Byte)` (2 EXTERNs); a store is
  `& 0xFF`, the checked `Convert.ToByte(Int32)` and `SystemByteArray.Set`
  (3 EXTERNs). The interpreter of `tests/build/udon_uasm.py` implements
  these externs and `Buffer.BlockCopy`, including the halt of
  `Convert.ToByte` out of range.
- Initial values: initialized objects are laid out first (after the
  reserved element 0 since the comparison decision below), so the initial
  image is one prefix of the heap. It is staged in the raw heap image
  (`raw-heap.bytes`, or the raw-heap start-up code without an external
  initializer) after every raw object, as the raw object
  `__vrc_byte_heap_image`, and copied into the Byte heap with one
  `Buffer.BlockCopy` when an export first runs. Nothing in `unity/Packages`,
  the manifest or the raw-heap contracts changes. The cost is the staged
  copy: an initialized byte table occupies its bytes in both heaps.
- Report: `storage-report.json` adds `typed_heaps` (heap, slot, element
  type, length, `initialized_length`, `image_base`), `typed_heap_objects`
  (name, kind, bytes and `parts`, one `{heap, base, length}` per heap), and
  `typed_heap_reason` in each `raw_objects` entry the placement kept. The
  existing fields are unchanged.
- Pipeline: `vrccl` runs the placement on the physical module after the
  second `vrc-promote-host-globals-to-udon-variables`, which holds the
  scalar `int` and pointer globals in Udon variables, and before the Host
  storage finalization. The async transform is done by then, so no
  function is cloned after placement and every alloca stays one static
  range; an
  address spilled across a suspension is an unmodeled use and keeps its
  object raw. `vrc-fold-immutable-host-memory` is not in the `vrccl`
  pipeline, so it has no ordering interaction; run after placement it would
  see a placed object's addresses as integers and fold nothing of it.
- Not unified: `RaiseLLVMMemory`'s typed banks (`__vrc_global_bank_{i32,f32}`
  and the memref allocas) stay a separate mechanism; they become the Int32
  and Single typed heaps in stages 4 and later.
- Tests: `tests/lit/Analysis/host-points-to.mlir`,
  `tests/lit/VRCToUdonHL/place-host-objects.mlir`,
  `tests/lit/UdonHLToUdonAsm/byte-heap.mlir` and the `host-byte-heap` build
  test, which runs a byte table, a byte buffer and a local byte buffer
  through the interpreter and checks the report, and a buffer whose
  address is observed as an integer that stays raw.

### Stage 3: memcpy, memmove and memset

Done 2026-11-29.

- Raising: `vrc-rewrite-intrinsics-to-libcalls` no longer turns
  `llvm.memmove` into a call of the C `memmove`; `vrc-raise-llvm-raw-memory`
  raises it to `udonhl.memmove` as it raises `llvm.memcpy` (a 64-bit length
  is truncated to the 32-bit `size_t`, a volatile one is rejected). A Host
  that links UdonLibC no longer links its `memmove` for the intrinsic.
- Raw heap (`LowerScalar.cpp`): a raw pointer is a byte offset of
  `__vrc_raw_heap`.
  - `memcpy` and `memmove` of any size, constant or dynamic, are one
    `Buffer.BlockCopy(raw, source, raw, destination, size)`: memmove
    semantics within one array at any alignment (stage 0); a size of zero
    copies nothing.
  - A zero `memset` is `Array.Clear`, which counts words of the
    `SystemInt32Array`. When the address (a raw global or alloca plus a
    constant offset) and a constant size are known word multiples it is one
    `Array.Clear` of literal words. When neither is known to be unaligned, a
    run-time test `((address | size) & 3) == 0` takes `Array.Clear(raw,
    address >> 2, size >> 2)`, and otherwise the fill below.
  - Every other `memset` (a nonzero or a non-constant value, or a zero one
    that is not word aligned) is a doubling fill: the value is masked to 8
    bits before the checked `Convert.ToByte`, `Buffer.SetByte` stores the
    first byte, and while fewer than `size` bytes are filled, one
    `Buffer.BlockCopy` copies min(filled, size - filled) bytes of the filled
    prefix right after it. The ranges of each copy are disjoint, and a fill
    is ceil(log2(size)) copies. A constant size unrolls them with literal
    counts (and literal destinations for a known address); a dynamic size
    loops and stores nothing for a size that is not positive. This was
    chosen over a `Buffer.SetByte` loop (4 EXTERNs per byte with the
    loop) and over a word-pattern fill (it needs an aligned start and saves
    at most two copies); no `Array.Fill` is verified on the VM.
- Byte heap: `vrc-place-host-objects` places an object whose accesses are
  i8 loads and stores and `memset`, `memcpy` or `memmove` ends of constant
  or dynamic size. A memory operation copies bytes whatever their type, so
  the reinterpretation and non-byte checks look at loads and stores only; a
  constant size at an exact offset is bounds checked. As before, every
  access that may reach a placed object, each end of a copy included, can
  only reach placed objects, so the heap of each end is known at compile
  time. A `memset` becomes `udonhl.byte_heap_fill`, a copy
  `udonhl.byte_heap_copy`, whose end that reaches no placed object reaches
  only raw memory and is marked `raw_source` or `raw_destination` (never
  both). An end that may reach a candidate or raw memory at run time keeps
  the candidate raw: `bulk_memory_operation` for a constant size,
  `variable_size_memory_operation` otherwise. The two reasons now mean
  that, not any memory operation as in stage 2. There is no run-time
  translation.
- Byte heap lowering: a copy is one `Buffer.BlockCopy` between the
  `SystemByteArray` and the `SystemByteArray` or the raw `SystemInt32Array`
  (little-endian, stage 0). `Array.Copy` would also copy `byte[]` to
  `byte[]`; `BlockCopy` covers the three cases with one extern. A zero fill
  is one `Array.Clear(heap, address, size)` at any alignment; a nonzero fill
  is the doubling fill with `SystemByteArray.Set` for the first byte.
- Contracts: `<udoncl/raw_memory.h>`, the manifest raw-heap fields, the
  asynchronous commands and the binding are unchanged. A program whose only
  raw-heap use is a memory operation still gets a raw heap.
- Interpreter: `tests/build/udon_uasm.py` implements `Array.Clear` (words of
  an `int[]`, bytes of a `byte[]`) and `Buffer.SetByte`, both throwing out
  of range as .NET does, next to `Buffer.BlockCopy`.

EXTERNs per operation, counted from the `.uasm` the lit tests emit
(excluding the address arithmetic of the operands); "stage 2" is the cost
table above:

| Operation | Stage 2 | Stage 3 |
| --- | --- | --- |
| raw `memcpy`/`memmove`, any size | about 21 per byte (677 for 32 bytes) | 1 |
| raw zero `memset`, word multiples known | 451 for 32 bytes | 1 |
| raw zero `memset`, word aligned at run time | byte loop | 6 (or, and, ==, 2 shifts, `Clear`) |
| raw `memset`, other value or alignment, constant size n, known address | byte loop | 3 + ceil(log2 n) (8 for 32 bytes) |
| the same at an address known at run time | byte loop | 3 + 2 ceil(log2 n) (13 for 32 bytes) |
| raw `memset`, dynamic size n (executed) | byte loop | 5 + 6 ceil(log2 n) (35 for 32 bytes), 3 more for the alignment test of a zero value |
| Byte heap copy (Byte to Byte, Byte and raw) | kept raw | 1 |
| Byte heap zero fill | kept raw | 1 |
| Byte heap nonzero fill | kept raw | as the raw fill, with `Set` for `SetByte` |

Remaining gaps:

- UdonLibC is compiled with `-fno-builtin`, so its own calls of `memcpy`,
  `memmove` and `memset` (in `vfprintf` and the string functions) still run
  the Picolibc C loops; definitions in terms of the builtins would now
  lower to one extern.
- The example Hosts and the packaged examples place nothing new: their byte
  buffers stay raw for other reasons (`pointer_compare`,
  `unmodeled_operation`, `shared_with_raw_memory` through the libc
  functions), which context sensitivity or the pointer-compare decision
  (since made, see below) would address.
- A zero `memset` that is not word aligned at run time takes the doubling
  fill instead of an `Array.Clear` of its aligned words plus up to three
  head and tail bytes.
- A copy between a split struct of several heaps and a raw object (one
  `BlockCopy` per contiguous field run) waits for the Single and UInt16
  heaps.
- Overlapping `memcpy` ranges get memmove semantics, which C allows.
- Tests: `tests/lit/LLVMToHighLevel/raise-llvm-raw-memory-memmove.mlir`,
  `tests/lit/UdonHLToUdonAsm/raw-memory-copy.mlir`, `raw-memory-fill.mlir`,
  `byte-heap-memory.mlir`, the memory-operation case of
  `tests/lit/VRCToUdonHL/place-host-objects.mlir`, and the
  `host-bulk-memory` build test, which runs copies (overlapping in both
  directions, unaligned, of size zero, constant and dynamic, between the
  Byte heap and raw words) and fills (zero and nonzero, aligned at compile
  time, at run time and not at all) of raw and Byte heap buffers through the
  interpreter, compares every byte with C, and checks the placements and
  reasons of `storage-report.json`.

### Pointer comparisons and differences

Decided (Q17) and done 2026-11-29. Byte heap addresses keep the order and
the distance of the bytes of an object, so a comparison or difference of
two addresses inside one placed object gives the C result:

- Analysis: `HostPointsTo` records an `arith.cmpi` whose operands can only
  be addresses inside one and the same object, either of which may also be
  null (the integer 0, never a raw-heap or Byte heap object address), as
  `same_object_compare`, and an `arith.subi` whose operands can only be
  addresses inside one and the same object as `same_object_difference`. A
  `udonhl.ptrtoint` whose every use is one of these is not a use of its
  own. These are the forms the raising produces: a pointer `icmp` is
  `udonhl.ptrtoint` of each side and `arith.cmpi` (eq, ne and the unsigned
  orders), and a pointer difference `udonhl.ptrtoint` of each side and
  `arith.subi`, as in Picolibc's `strlen` (`return str - start`, inlined at
  its call site).
- Placement: `vrc-place-host-objects` ignores both, so such an object is
  placed; the `udonhl.ptrtoint`, the comparison and the subtraction stay as
  they are and compute with the Byte heap addresses. A comparison or a
  difference whose operands may be of two objects, or may be raw memory or
  an address the analysis lost, is still a `pointer_compare` or a
  `pointer_to_integer` with an `integer_use`, and keeps the objects raw; so
  does every other integer use of an address. A difference with a possibly
  null operand is not allowed (`NULL - p` has no C meaning, and its value
  would differ between the heaps). The meaning of raw pointers is
  unchanged.
- Null: element 0 of the Byte heap is reserved, as the raw heap reserves
  its first word, so no object is at the null address. The first object is
  at element 1, and the initial image, when there is one, starts with the
  reserved zero byte, so it stays one prefix of the heap and is staged and
  copied as before (one more byte).
- Effect: the motivating case, UdonLibC's `strlen` on a static char buffer,
  places the buffer (the `host-byte-heap` build test, which also walks a
  byte buffer with `p < end` and `p != end` loops, returns `p - begin` and
  tests a search result against NULL, all through the interpreter). The
  packaged saxpy example places one more string. The onnx-mnist and
  water-md examples place nothing new: fewer of their objects are
  `pointer_compare` (onnx-mnist 19 to 4, water-md 37 to 29), and those now
  report the next reason, mostly `non_byte_access` (stages 4 and 5). A
  function called on several buffers still makes its comparisons and
  differences relate two objects in the context-insensitive analysis, so
  they stay `pointer_compare`; stage 7 addresses that.
- Tests: the comparison section of `tests/lit/Analysis/host-points-to.mlir`,
  the comparison section and the reserved element in
  `tests/lit/VRCToUdonHL/place-host-objects.mlir`, and `host-byte-heap`.

## Non-goals

Run-time pointer translation or address-range tables, a typed allocator,
growing heaps, the Int64 heap, and performance measurement (functional
checks only).

## Open follow-ups

- The manifest field names and the binding finalizer of the new heap
  images.
- Which code counts as "executed at most once": how an init-time export or
  path is established, given that every export may run repeatedly.
- 64-bit fields before the Int64 heap: two Int32 slots, low word first as
  in the raw heap, or a reason to stay raw.
- Element index recovery from a byte pointer that is kept in memory or
  advanced in a loop (`(p - object) / sizeof(T)`), and whether the
  placement pass rewrites such loops to carry an element index.
- A whole-struct copy between a split object and a raw object: one
  `BlockCopy` per contiguous field run.
- The raw-heap byte access through `Buffer.GetByte`/`SetByte` has no stage
  of its own; it needs only stage 0, which is done.
- A nonzero `memset` without an `Array.Fill` extern is a doubling
  `BlockCopy` fill (stage 3); an `Array.Fill`, if the VM allows it, would
  make it one extern.
- Contracts that could later accept typed heaps: `udonSortFloat` sorting a
  Single heap range directly, `udonhl.string_from_utf16` reading a UInt16
  heap, and asynchronous transfers staged with `BlockCopy`.
- Context sensitivity of placement: a function that receives both a raw
  and a Byte heap address (a libc string function called on many buffers)
  makes every object it reaches `shared_with_raw_memory`; cloning such
  functions per heap combination is stage 7 (Q18).
- `_Bool` (i1) parts in the Byte heap are not placed yet.
- The staged initial image doubles the memory of initialized byte tables.
  Decided 2026-11-29 (Q19): it stays as it is. A heap image of its own
  (a manifest field, the `unity/Packages` manifest validation and a binding
  finalizer change) is separate work, revisited only if the doubled bytes
  become a problem.
- Context sensitivity: the string sinks of every export flow into one
  `vfprintf`, which merges their objects in a context-insensitive analysis.
