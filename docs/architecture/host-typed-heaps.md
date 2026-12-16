# Typed heaps of Host storage

Status: design agreed 2026-11-29; stage 0 (VM verification of the
externs), stage 1 (the points-to analysis in `lib/Analysis`), stage 2 (the
placement pass and the Byte heap), stage 3 (`memcpy`, `memmove` and
`memset` as `Buffer.BlockCopy` and `Array.Clear`) and the comparisons and
differences of addresses within one Byte heap object done 2026-11-29;
stage 4 (the Single heap and partial structs over the Int32, Single and
Byte heaps), stage 5 (the UInt16 heap, and i1 bytes in the Byte heap) and
stage 6 (once-allocations of a constant size as static objects) and stage 7
(clones of out-of-line functions per combination of objects) done
2026-11-30; stage 8 (an initializer image per typed heap) done 2026-12-01.

The historical probes below used the former `tests/build/udon_uasm.py`
interpreter. Current Host C behavior runs in the SDK Udon VM as part of the
[Unity Editor gate](../validation/unity-ci.md).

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
  object needs no raw-heap address range at all: an address of an object
  of the Byte heap is its Byte heap element index, the object's base plus
  the byte offset (stage 2), and an address of an object split over several
  heaps a logical byte address in a range of its own (stage 4). A
  comparison or difference of two addresses inside one placed object, and
  a comparison with null, keep their C result
  ([below](#pointer-comparisons-and-differences)).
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
- a `memcpy`, `memmove` or `memset` of a split object that is not of whole
  records (a size the analysis cannot prove a multiple of the record
  stride, or a start inside a record; an object of the Byte heap takes any
  size, stage 3), a nonzero `memset` of one, a copy between a split object
  and raw memory or another layout, and a memory operation whose end may be
  the object or raw memory at run time;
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
   of times. Udon exports run repeatedly, so this is mainly init-time code
   (decided in stage 6: the static constructor, or a null guard that is
   never reset; [below](#stage-6-once-allocations));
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
- Each typed heap has an initializer image of its own (stage 8): the
  manifest's optional `program.typed_heap_initializers` names the heap,
  its public slot, element type, length and `<heap>-heap.bytes` resource,
  which `ArtifactManifestValidator` checks like the raw heap's and
  `GeneratedBindingFinalizer` sets as a typed public variable. Stages 2 to
  7 staged the image in the raw heap image instead and copied it in.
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
  of a second mechanism. The banks are the heaps since stage 4; the
  `canUseTyped` decision is still separate (see stage 4).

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
4. The Single heap, and partial structs over the Int32, Single and Byte
   heaps. Done; see below.
5. The UInt16 heap. Done; see below.
6. One-shot constant-size `malloc` calls as static typed slots. Done; see
   below.
7. Functions that receive both raw and Byte heap pointers (`strlen`,
   `memcpy` and the other libc string functions called on many buffers)
   cloned per heap combination of their pointer arguments, like the clones
   of the function-pointer specialization, so the objects they reach no
   longer stay raw as `shared_with_raw_memory`; the clone counts and the
   code growth are recorded in `storage-report.json`. Decided 2026-11-29
   (Q18) as a separate stage after stages 4 to 6. Done; see below.
8. An initializer image per typed heap, serialized into the UdonBehaviour
   like the raw heap's, instead of an image staged in the raw heap image
   and copied in by the program. Decided 2026-12-01 (Q22 to Q27), reversing
   Q19; see below.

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
  typed object of another heap, until stages 4 and 5; an i1 too until stage
  5),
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
- Initial values (replaced in stage 8 by an image of the heap's own):
  initialized objects are laid out first (after the reserved element 0
  since the comparison decision below), so the initial image is one prefix
  of the heap. It is staged in the raw heap image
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
  and the memref allocas) stay a separate mechanism; the banks became the
  Int32 and Single typed heaps in stage 4.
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

### Stage 4: the Single heap and partial structs

Done 2026-11-30.

- Layout (`vrc-place-host-objects`): an object whose loads and stores are
  all i8 still moves to the Byte heap as a whole (stages 2 and 3). Any other
  object is split. Its record stride is the smallest period at which every
  offset class (offset mod stride) of its loads and stores is one field of
  one type and width: a divisor of the strides of its accesses and a
  multiple of the distances of their offsets, or, for an object accessed
  only at constant offsets, any such period up to its size. `float w[16]`
  has stride 4 and one field, `struct { float x, y; } p[8]` also stride 4,
  and `struct { int a; float b; int c; char tag; } s[N]` stride 16 with four
  fields. The fields of each primitive type are one part, an array of
  structures in its heap: i32 and `!udonhl.ptr<0>` in the Int32 heap, f32
  in the Single heap, i8 in the Byte heap. A record of a part holds its
  fields in offset order (their ranks), and padding is stored nowhere. A
  field of i16 (`int16_field`, stage 5), i64 (`int64_field`, no Int64 heap),
  i1 (`bool_field`) or another type (`unsupported_field_type`, f64 and the
  buffer and event handles) keeps the object raw, as does an offset class
  with two types or widths, or two fields that share a byte, at every
  candidate stride (`inexact_element_index`: the byte offset does not
  determine the element). `non_byte_access` is gone.
- Objects of one layout (stride and fields) share addresses: a function
  called on two `float` arrays reaches both. Their parts follow each other
  in each heap, in the same order, as if they were one array of records, so
  one affine function of the address gives the element in every one of
  them. An address that may reach objects of different layouts, or the same
  layout at different fields, keeps them raw (`shared_with_other_layout`).
  These conflicts are found among all candidates at once, before the
  fixed point of `shared_with_raw_memory`, so each object of the conflict
  reports it.
- Pointer values: an address of a split object is a logical byte address,
  for single-part and multi-part objects alike. Every layout gets a range of
  its own after the Byte heap's, starting at a multiple of its stride, and
  an object's records follow each other in it: the address of byte `o` of
  record `r` of the layout is `origin + stride * r + o`. A comparison or
  difference of two addresses inside one object, and a comparison with
  null, therefore keep their C result for every object, so the Q17 rule of
  the analysis needs no change and no multi-part object stays raw for such
  a comparison. A logical address is never an element index, and no two
  ranges overlap or include 0. The other choice, the Byte heap rule for
  single-part objects only, would have kept every multi-part object with a
  comparison raw and still needed the element computation below.
- Elements: every load and store is resolved at compile time to its heap
  and to an affine function of the address. When the address is the
  object's own base plus a constant and terms whose coefficients are
  multiples of the stride (`ptr_add(ptr_add(s, i * 16), 8)`, the IR of
  `s[i].c`), the element is `part_base + (record + i * coefficient /
  stride) * fields + rank`, with `record` the record of the constant within
  the layout's records: `s[i].c` is Int32 element `part_base + 2 * i + 1`,
  `s[2].c` element `part_base + 5`, `s[i].tag` Byte element
  `part_base + i`. Otherwise (an address the IR only gives as a pointer: a
  block argument advanced in a loop, a select, a pointer loaded from
  memory, an address of several objects) the address is divided by the
  stride: `(address >> log2 stride) * fields + constant`, or `/` for a
  stride that is not a power of two. The division is exact by construction:
  the analysis proves that the address is `origin + stride * r + offset`
  with `offset` the field's class and the origin a multiple of the stride.
  The masked index LLVM emits for `a[i & 15]`, `(i << 2) & 60`, keeps its
  multiple of 4 in the analysis (an `and` of integers is a multiple of every
  power of two that divides either operand), so it is not mistaken for an
  unknown byte offset. Element computations are shared within a block, and
  the address arithmetic that only the rewritten accesses used is erased.
- Memory operations: a `memcpy`, `memmove` or `memset` of a split object
  takes whole records (its start at a record boundary, its size a constant
  or run-time multiple of the stride that the analysis proves) and becomes
  one `udonhl.typed_heap_copy` or `typed_heap_clear` per Int32 or Single
  part (`Array.Copy`, `Array.Clear`) and one Byte heap copy or fill per Byte
  part, of `size / stride * fields` elements: struct assignment, whole-array
  copies and clears. Otherwise the object is raw:
  `partial_record_memory_operation`, `nonzero_fill` (a `memset` with a value
  other than zero), or `copy_across_layouts` (the other end may be raw
  memory, a Byte heap object or another layout; a dense part copied to raw
  memory with one `BlockCopy` is not done yet).
- Ops and heaps: `udonhl.typed_heap_load`, `typed_heap_store`,
  `typed_heap_copy` and `typed_heap_clear` take a heap (`"Int32"` or
  `"Single"`) and element indices. The module attribute `vrc.typed_heaps`
  holds each heap's length and initial words and the split objects (name,
  kind, bytes, logical base, stride, and parts with heap, base, length and
  field offsets); the Byte parts extend `vrc.byte_heap`, whose `objects`
  stay the whole-object entries.
- Unification: the Int32 and Single heaps are the typed global banks of
  `LowerScalar.cpp`, `__vrc_global_bank_i32` (`SystemInt32Array`) and
  `__vrc_global_bank_f32` (`SystemSingleArray`). The placed parts are their
  first elements and RaiseLLVMMemory's typed globals (`memref.global`)
  follow, so the placement's element indices need no offset; the first
  typed global of a bank then pays the one addition every other typed
  global already pays. The decision of `MemoryPlan::canUseTyped` stays: it
  runs on the LLVM dialect before linking and also serves the pipelines
  that do not place objects, its `memref.alloca` arrays are one Udon array
  per alloca, and its globals initialize element by element; folding it
  into the placement is separate work.
- Initial values (replaced in stage 8): each heap's image is a prefix (the
  initialized layouts and, within a layout, the initialized objects come
  first), staged in the
  raw heap image after the Byte heap's as `__vrc_int32_heap_image` and
  `__vrc_single_heap_image` and copied into the bank with one
  `Buffer.BlockCopy` (int[] to int[], int[] to float[]) when an export
  first runs. The Byte parts of initialized split objects follow the
  initialized whole objects in the Byte heap image. No reserved element is
  needed in the Int32 and Single heaps: a pointer is never an element index
  there, and no logical range includes 0. A split global with a relocation
  in its initializer stays raw (`relocated_initializer`); a relocation of a
  raw byte image naming a split object becomes its logical address.
- Report: `typed_heaps` adds the Int32 and Single heaps (slot, element type,
  bank length with the typed globals, `initialized_length` in elements and
  `image_base`), and `typed_heap_objects` adds the split objects with
  `logical_base`, `stride` and `parts`, each with `heap`, `base`, `length`
  and `fields` (the offsets of its fields in rank order).
- Interpreter: `tests/build/udon_uasm.py` implements `SystemSingleArray`
  (`ctor`, `Get`, `Set`), `Buffer.BlockCopy`, `Buffer.SetByte` and
  `Array.Clear` of float arrays, and the five-argument `Array.Copy`, which
  throws for arrays of different element types. Every extern is one of the
  VM-verified ones of stage 0; `Array.Clear` of a `float[]` is the verified
  `SystemArray` extern, not separately probed with a `float[]`.

EXTERNs per access, counted from the `.uasm` of the `host-typed-heaps`
build test (excluding the export's initialization and the `i & 7` of the
C source):

| Access | Raw heap | Stage 4 |
| --- | --- | --- |
| `int32_t` field `s[i].a`, 2 Int32 fields per record | 4 | 2 (multiply, `Get`) |
| `int32_t` field `s[2].c`, constant index | 1 | 1 (`Get`) |
| `float` field `s[i].b`, 1 Single field | 5 | 1 (`Get`) |
| `char` field `s[i].tag` load | 8 | 5 (add, `Get`, `ToInt32`, sign extension 2) |
| `char` field store | 14 | 4 (add, and, `ToByte`, `Set`) |
| `float w[i]`, part base not 0 | 5 | 2 (add, `Get`) |
| `*p` of a float pointer advanced in a loop | 5 | 3 (shift, add, `Get`) |
| `p->c` of a struct pointer advanced in a loop | 4 | 4 (shift, multiply, add, `Get`) |
| struct assignment `copy[i] = s[j]` (3 parts) | 1 `BlockCopy` | 3 copies (2 `Array.Copy`, 1 `BlockCopy`) and 6 index operations |
| `memset(copy, 0, sizeof copy)` (3 parts) | 1 `Array.Clear` | 3 `Array.Clear` |
| `memset(w, 0, n * 4)`, dynamic size | 6 (aligned at run time, `Array.Clear`) | 2 (shift, `Array.Clear`) |

Example Hosts (placed objects per heap, and the most frequent remaining
raw reasons of their globals and allocas; stage 3 placed 2, 0 and 0 objects
in the three packaged examples):

| Host | Byte heap objects | Split objects (Int32, Single, Byte parts) | Raw | Most frequent raw reasons |
| --- | --- | --- | --- | --- |
| saxpy (packaged) | 2 | 5 (5, 0, 0) | 17 | `unaccessed` 5, `reinterpreted_access` 5, `pointer_compare` 4, `unmodeled_operation` 2 |
| onnx-mnist (packaged) | 0 | 22 (22, 0, 0) | 50 | `unaccessed` 34, `address_exposed` 8, `pointer_compare` 4, `int64_field` 2 |
| water-md (packaged) | 0 | 5 (5, 0, 0) | 88 | `unmodeled_operation` 44, `pointer_compare` 29, `int64_field` 8, `escape_to_extern` 3 |
| lfm2-chat (`lfm2-chat-unity-library`) | 24 | 96 (96, 0, 0) | 304 | `address_exposed` 141, `unaccessed` 74, `pointer_compare` 62, `unmodeled_operation` 20 |
| TinyLlama tokenizer (`cmake-package-consumer`) | 3 | 18 (18, 0, 0) | 10 | `unaccessed` 8, `int16_field` 1, `partial_record_memory_operation` 1 |

No object of these Hosts stays raw as `inexact_element_index`,
`shared_with_other_layout` or `copy_across_layouts`, so the element
computation blocks no placement there. Of the 123 rewritten accesses of
onnx-mnist none divides an address; of the 330 of the TinyLlama tokenizer,
50 do (its loops over token tables advance pointers). No example places a
Single part: their float data are device buffers, typed globals of
RaiseLLVMMemory (already the Single bank) or raw for the reasons above. The
split objects are mostly int tables and int locals, among them the
TinyLlama tokenizer's 386753 initialized words of token tables, now in the
Int32 heap.

Remaining gaps:

- A copy between a split object and raw memory or a Byte heap object keeps
  the split object raw, even when its one part is a dense array that one
  `BlockCopy` would copy.
- A field of a part with two or more fields per record accessed through a
  pointer advanced in a loop costs as much as the raw heap for an int (the
  division and the multiplication by the fields of a record); a loop that
  carries the element index instead of the pointer is not derived.
- i16 fields wait for the UInt16 heap (stage 5), i64 fields for a decision
  on two Int32 slots, and `_Bool` fields for i1 in the Byte heap (i16 and
  i1 done in stage 5).
- A split global with a relocation (a table of pointers, or a struct with a
  pointer field initialized to an address) stays raw.
- The layout is derived from the accesses alone: a whole-object copy of an
  object no field of which is read is a Byte heap object only if every
  access is a byte access.
- The staged image doubles the memory of initialized tables in the Int32
  and Single heaps as in the Byte heap (Q19): the TinyLlama tokenizer's
  tables occupy about 1.5 MB in both the raw heap image and the Int32 heap.
  Done in stage 8: each heap has an image of its own.
- Tests: `tests/lit/VRCToUdonHL/place-host-objects-split.mlir` (a struct of
  int, float and char split into three parts with constant and dynamic
  indices, a float array in the Single heap accessed through a loop
  pointer with comparisons and null, the raw reasons, and per-part
  `memcpy`, `memmove` and `memset`), `tests/lit/UdonHLToUdonAsm/typed-heaps.mlir`
  (the Int32 and Single heap ops, their images and the typed globals after
  the placed parts), the masked-integer case of
  `tests/lit/Analysis/host-points-to.mlir`, and the `host-typed-heaps`
  build test, which runs an initialized struct array, struct assignment,
  whole-array copies and clears, a float array summed and searched with
  pointer loops (`p < end`, `p != end`, NULL, `p - begin`), a dynamic-size
  `memset`, a local struct array, and the raw union and short-field
  structs through the interpreter, and checks the parts and the staged
  images of `storage-report.json`.

### Stage 5: the UInt16 heap

Done 2026-11-30.

- Layout (`vrc-place-host-objects`): an i16 field is a field of the UInt16
  part, an array of structures in the UInt16 heap like the Int32 and Single
  parts. An array of `short` or `unsigned short` is one UInt16 part of
  stride 2 and one field; `struct { int a; short h; char c; float f;
  unsigned short u; } m[N]` (stride 16) is four parts: Int32 `[a]`, Single
  `[f]`, Byte `[c]` and UInt16 `[h, u]` (two fields per record). The parts
  of a split object are listed Int32, Single, Byte, UInt16. `int16_field` is
  gone; i64 fields stay raw as `int64_field`.
- i16 values: the IR's i16 is sign-agnostic, and an i16 in a Udon slot is
  its 16 bits zero-extended (a SystemInt32 from 0 to 65535), as after a raw
  i16 load. A UInt16 heap load gives exactly that, so the extensions the
  host legalization (`LegalizeHostArith`, before placement) put after the
  load stay as they are: `zext` is a copy, and `sext`, which the Udon
  lowering has no extern for, is the legalized `xor 0x8000` and
  `- 0x8000`. Nothing differs from the raw heap but the load and the store.
- Ops and lowering: `udonhl.typed_heap_load`, `typed_heap_store`,
  `typed_heap_copy` and `typed_heap_clear` take the heap `"UInt16"`, which
  holds i16 elements. The heap is the `SystemUInt16Array`
  `__vrc_uint16_heap`, which an export creates with the other arrays (it is
  not a typed global bank). A load is `SystemUInt16Array.Get` and
  `Convert.ToInt32(UInt16)`; a store masks the value with `& 0xFFFF` before
  the checked `Convert.ToUInt16(Int32)` (out of range halts the VM, stage 0)
  and `SystemUInt16Array.Set`; a copy is `Array.Copy` and a clear
  `Array.Clear` of the `ushort[]`. `Array.Copy` and `Array.Clear` of a
  `ushort[]` are the VM-verified `SystemArray` externs, not separately
  probed with a `ushort[]`.
- Initial values (replaced in stage 8): as for the Int32 and Single heaps,
  the image is a prefix of the heap (`uint16` in `vrc.typed_heaps`,
  `initial_value` the 16 bits of
  each element), staged in the raw heap image after the Int32 and Single
  images as `__vrc_uint16_heap_image` (2 bytes per element) and copied in
  with one `Buffer.BlockCopy` from the `int[]` to the `ushort[]` (verified in
  stage 0).
- `_Bool`: LLVM's global optimization shrinks a `_Bool` (or a two-valued)
  global to an i1 global with i1 loads and stores (onnx-user-kernel's
  `initialized`); a `_Bool` field is otherwise an i8 byte in the IR. An i1
  load or store is now a byte access with the raw heap's semantics: the
  byte 0 or 1. An object of i1 and i8 accesses moves to the Byte heap as a
  whole, and an i1 field is a field of the Byte part; `udonhl.byte_heap_load`
  and `byte_heap_store` take i1. A load is `Get`, `ToInt32` and `!= 0`
  (3 EXTERNs), a store a conditional copy of 1 or 0, `ToByte` and `Set` (2
  EXTERNs). An i1 and an i8 access of one byte are still a
  `reinterpreted_access`. `bool_field` is gone.
- Report: `typed_heaps` adds the UInt16 heap (`slot` `__vrc_uint16_heap`,
  `element_type` `SystemUInt16`, `length`, `initialized_length` and
  `image_base`), and the parts of `typed_heap_objects` name it as `UInt16`.
- Interpreter: `tests/build/udon_uasm.py` implements `SystemUInt16Array`
  (`ctor`, `Get`, `Set`), `Buffer.BlockCopy` and `SetByte` with a
  `ushort[]`, `Array.Clear` and `Array.Copy` of a `ushort[]`,
  `Convert.ToInt32(UInt16)` and the checked `Convert.ToUInt16(Int32)`,
  which throws for 70000 and -1.

EXTERNs per access, counted from the `.uasm` of the `host-typed-heaps`
build test and of a probe Host that keeps the same arrays raw (their
addresses observed as integers), excluding the export's initialization and
the `i & 7` of the C source:

| Access | Raw heap | Stage 5 |
| --- | --- | --- |
| `unsigned short` element `uh[i]` load | 17 | 2 (`Get`, `ToInt32`), 3 with the add of a part base not 0 |
| `short` element `sh[i]` load | 19 | 4 (`Get`, `ToInt32`, sign extension 2) |
| `short` element store `sh[i] = (short)v` | 29 | 4 (the C truncation's and, and, `ToUInt16`, `Set`) |
| `short` field `m[i].h`, 2 UInt16 fields per record | 20 | 6 (multiply, add, `Get`, `ToInt32`, sign extension 2) |
| `unsigned short` field `m[i].u` | 18 | 4 (multiply, add, `Get`, `ToInt32`) |
| `short` field store | 30 | 6 (truncation and, multiply, add, and, `ToUInt16`, `Set`) |
| struct assignment, one UInt16 part | 1 `BlockCopy`, 4 index operations | 1 `Array.Copy`, 4 index operations |
| struct assignment `mcopy[i] = m[j]` (4 parts) | 1 `BlockCopy` | 4 copies (3 `Array.Copy`, 1 `BlockCopy`) and 10 index operations |
| `memset(mcopy, 0, sizeof mcopy)` (4 parts) | 1 `Array.Clear` | 4 `Array.Clear` |

The truncation `and` of `(short)v` is the C source's; the store masks again
because a value reaching a store need not be held in 16 bits.

Example Hosts (placed objects per heap, and the most frequent remaining
raw reasons of their globals and allocas):

| Host | Byte heap objects | Split objects (Int32, Single, Byte, UInt16 parts) | Raw | Most frequent raw reasons |
| --- | --- | --- | --- | --- |
| saxpy (packaged) | 2 | 5 (5, 0, 0, 0) | 17 | `unaccessed` 5, `reinterpreted_access` 5, `pointer_compare` 4, `unmodeled_operation` 2 |
| onnx-mnist (packaged) | 0 | 22 (22, 0, 0, 0) | 50 | `unaccessed` 34, `address_exposed` 8, `pointer_compare` 4, `int64_field` 2 |
| water-md (packaged) | 0 | 5 (5, 0, 0, 0) | 88 | `unmodeled_operation` 44, `pointer_compare` 29, `int64_field` 8, `escape_to_extern` 3 |
| lfm2-chat (`lfm2-chat-unity-library`) | 24 | 96 (96, 0, 0, 0) | 304 | `address_exposed` 141, `unaccessed` 74, `pointer_compare` 62, `unmodeled_operation` 20 |
| TinyLlama tokenizer (`cmake-package-consumer`) | 3 | 19 (18, 0, 0, 1) | 9 | `unaccessed` 8, `partial_record_memory_operation` 1 |

The three packaged examples and lfm2-chat have no i16 or i1 object, and
their output and the packaged archives are unchanged. The TinyLlama
tokenizer's one `int16_field` object, the UTF-16 code units of its added
token (`tinyllama_tokenizer_added_token_code_units`, 12 elements), is now a
UInt16 part. Outside the table, UdonHostUtils' UTF test Host places its
`units` array in the UInt16 heap, and onnx-user-kernel's i1 global
`initialized` (`bool_field` in stage 4) is a Byte heap object.

Remaining gaps:

- i64 fields stay raw (`int64_field`, 2 to 8 objects in onnx-mnist,
  water-md and lfm2-chat), waiting for the decision on two Int32 slots.
- `udonhl.string_from_utf16` still reads UTF-16 units from the raw heap
  (`raw_heap_contract`); a UInt16 heap source would need its own lowering.
- An i16 store masks even a value the legalization knows is held in 16
  bits (a truncation just before it); the mask could be dropped there.
- A short field of a part with two or more fields per record, accessed
  through a pointer advanced in a loop, divides the address by the stride
  as in stage 4.
- Tests: `tests/lit/VRCToUdonHL/place-host-objects-uint16.mlir` (a short
  array with the legalized signed and unsigned extensions, a struct of int,
  short, char and float split into four parts with dynamic and constant
  indices, per-part `memcpy` and `memset`, and i1 accesses of a Byte heap
  object and of a Byte part), `tests/lit/UdonHLToUdonAsm/uint16-heap.mlir`
  (the UInt16 heap ops, the mask before `ToUInt16`, the staged image, the i1
  Byte heap load and store, and the verifier), and the `host-typed-heaps`
  build test, which runs arrays of `short` and `unsigned short` (negative
  values, values of 32768 and above, stores outside 16 bits, signed and
  unsigned read-back), a short array searched with `p != end`, `p < end`,
  NULL and `p - begin`, a struct with a `short` and an `unsigned short`
  field assigned, copied and cleared, and the struct `{short; int}` of
  stage 4, through the interpreter, and checks the UInt16 parts and the
  staged 16-bit image of `storage-report.json`.

### Stage 6: once-allocations

Done 2026-11-30.

- The once-rule (step 0). Every Udon export may run any number of times:
  U# may call any export again, an "init" export included, and nothing in
  the Host model marks an export as one-shot. What runs at most once is:
  - the static constructor that is not an export (an
    `__attribute__((constructor))` function that is no `UDONCL_EXPORT`,
    `vrc.internal_static_constructor`). The closed-world artifact runs it
    exactly once, at build time (`vrc-evaluate-host-constructors` with the
    `HostEvaluator`), before any export, and removes it. A block of it that
    no cycle contains runs at most once, and so does such a block of a
    private function whose one reference is a call in such a block, to any
    depth (the Host has no recursion). A constructor that is also an export
    may run again from U#, and a function called twice, or from a loop,
    runs more than once;
  - a call guarded by a null test of a pointer global that nothing resets:
    `static T *p; if (!p) p = malloc(n);`. The global is internal, of
    address space 0, starts null, no initializer names it, and its only
    store is the guarded store of the call's result (every address of it is
    the pointer of a load or of that store). The guarded block has the test
    as its one predecessor, and nothing that may have an effect, a
    suspension included, runs between the load of the test and the branch,
    or in the guarded block before the call and between the call and the
    store. Once the call has run the global is not null, as a static
    address never is, and it never changes again.

  The static initializers of C globals are data, not calls, and are no
  source. These two are the narrowest sound sources; both are implemented,
  and both fire only on synthetic Hosts (below).
- Survey of the Hosts: saxpy, onnx-mnist, water-md, lfm2-chat, the
  TinyLlama tokenizer and the static-initialization component call no
  `malloc` or `calloc` in Udon code (their OpenCL objects are
  compiler-assigned resources; the `calloc` of `tests/infrastructure/runtime/*_host.c` is
  the native harness). UdonLibC's `fdevopen` calls `calloc(1, sizeof(FILE))`
  in the function that calls it, an export (`open_stream`) in the
  udonlibc-streams Host, so it is `malloc_not_once`. The malloc Host of
  udonlibc-cmake-package allocates sizes known at run time in exports.
  Nothing sound fires in a real Host.
- LLVM already does part of it. Clang's GlobalOpt (at the `-O1` of every
  Host) replaces an allocation of a constant size below 2048 bytes that is
  stored to one global, and only dereferenced through it, with a static
  `.body` global and an `.init` flag for a comparison with null: the null
  guard, a constructor's allocation, and even an allocation in an export
  that stores to the same global on every call (the earlier blocks are
  unreachable, so reusing one is a refinement). It made the body in the
  default global address space of the SPIR data layout, 1, so such a Host
  failed with "raw Udon globals currently require internal address-space
  zero"; and a constructor that called nano-malloc failed to evaluate
  ("compares an address or a buffer token with a non-null integer", sbrk's
  `(void *)-1`). `vrc-normalize-host-global-address-spaces`, first in the
  Host cleanup, moves an internal global outside address space 0 and the
  `llvm.metadata` section to address space 0 with every address computed
  from it (offsets, accesses, memory intrinsics, comparisons, selects, block
  arguments, casts back to address space 0, and the null constants combined
  with them); the body then is an ordinary object of the placement.
- Replacement (`vrc-replace-once-host-allocations`): udonclc runs it on the
  linked UdonHL Host right before the static constructor is evaluated, and
  before the whole-program inliner, while every allocation is a
  `func.call` of `malloc` or `calloc` (calls inside the allocator functions
  are not the program's). A call becomes `udonhl.address_of` a new internal
  global of its size, zero (calloc's zeros; a fresh arena block is zero as
  well), aligned to 8, marked `vrc.host_allocation` and named
  `<function>.<kind><n>`, when the size is a positive constant (at most 16
  MiB), the call runs at most once by the rule above, and the object meets
  the eligibility rule of the typed heaps. For a null guard the global then
  holds a flag instead of the address: the guarded store writes 1, a
  comparison of a loaded value with null stays, and every other use of a
  loaded value must dereference it (a load, a store through it, a memory
  operation, an offset or a `free`), which is undefined for null, so it
  takes the static address; any other use (a call argument, a store of the
  pointer) keeps the call (`malloc_guard_pointer_use`). Without the rewrite
  the address would sit in the guard global, which the promotion to Udon
  variables turns into a `variable_store` the points-to analysis does not
  follow.
- Frees, reallocs and eligibility are checked with `HostPointsTo` on a copy
  of the module with the replacements. In a first analysis every `free` is
  handed null, since nano-malloc's free list would otherwise carry a static
  object into every block `malloc` returns: a `free` whose operand can only
  be static objects or null is a no-op and is erased; one that may also free
  a nano-malloc block keeps its objects' calls
  (`malloc_freed_with_other_memory`), as does a `realloc` that may receive
  one (`malloc_realloc_use`). The second analysis sees the program as it
  would be, the no-op frees erased and every other free handed its operand:
  no remaining free may reach a static object, and every object must pass
  the use and access checks of the placement (`HostObjectEligibility.h`,
  the reasons of `raw_objects`: `escape_to_extern`, `reinterpreted_access`,
  ...). A rejected call leaves the candidates and the check runs again.
  Every other call keeps nano-malloc: there is no typed allocator, no heap
  growth and no run-time translation.
- Constructor allocations: the evaluation of the constructor then fills the
  static object instead of running nano-malloc and commits it as an
  initialized global; the pointer global the constructor stored the address
  in keeps it as a relocation of its scalar initializer.
  `vrc-place-host-objects` used to keep the target of such a relocation raw
  (`address_in_scalar_initializer`: only byte images were patched); a
  pointer word relocated at offset 0 that names a `vrc.host_allocation`
  object now becomes the object's logical address when it is placed (an
  integer word, as the evaluation leaves one). A scalar word naming any
  other object still keeps it raw, so no existing placement changes.
- Report: `storage-report.json` gets `host_allocations` (the module
  attribute `vrc.host_allocations`) whenever the Host has a `malloc` or
  `calloc` call: each call's `site` (`<function>:<kind><n>`), `function`,
  `kind`, constant `bytes`, and either the `object` with how it runs `once`
  (`static_constructor` or `null_guard`) or the `reason` it keeps
  nano-malloc (`malloc_dynamic_size`, `malloc_size_out_of_range` for zero,
  above 16 MiB or an overflowing calloc, `malloc_not_once`,
  `malloc_guard_pointer_use`, `malloc_realloc_use`,
  `malloc_freed_with_other_memory`, or an eligibility reason). The static
  objects appear in `typed_heap_objects` or `raw_objects` under their names
  like any other global. A Host without such a call has no field.

The `host-once-allocations` build test, with UdonLibC's nano-malloc and the
arena of `UdonLibC::heap`, through the interpreter:

| Allocation | Becomes | Placement |
| --- | --- | --- |
| `calloc(256, 12)` behind `if (!cells)`, freed once | `cell_add.calloc0`, `null_guard`, the free erased | 4 parts of 256 records: Int32 `count`, Single `weight`, Byte `tag`, UInt16 `level` |
| `malloc(4096)` in the static constructor, filled with squares | `init.malloc0`, `static_constructor`, filled at build time | Int32 part of 1024 initialized words, staged in the raw heap image (Q19) |
| `calloc(16, 4)` behind `if (!weights)` | GlobalOpt's `weights.body`; no call reaches the Host | Single part of 16, and the flag `weights.init` in the Byte heap |
| `malloc(n)`, `n` known at run time | `malloc_dynamic_size` | nano-malloc, in the raw `arena` |
| `free(last); last = malloc(8);` in an export | `malloc_not_once` | nano-malloc |

The dynamic blocks still round-trip after the free of the static cells,
which nano-malloc never sees.

Remaining gaps:

- No real Host allocates once; the rule fires on synthetic Hosts only.
- A constructor that calls nano-malloc and is not replaced (a constructor
  that is also an export, an allocation in its loop or in a helper called
  twice, an ineligible object) still fails to evaluate at build time.
- A once-allocation whose address is stored into a struct field or passed
  to a function from a guard pointer, or that sits in a pointer global
  without a null guard outside the constructor, keeps nano-malloc; GlobalOpt
  covers some of these below 2048 bytes.
- A constructor's static object is reached through its raw pointer global,
  one raw word load per access; folding that load to the address would
  save it.
- A static object is in addition to the arena, which keeps its
  `UDONLIBC_HEAP_BYTES`. An allocation the arena could not hold succeeds as
  a static object, a refinement C allows.
- The initialized static object of a constructor is staged in the raw heap
  image like every initialized table (Q19; an image of the heap's own since
  stage 8).
- Tests: `tests/lit/LLVMToHighLevel/normalize-host-global-address-spaces.mlir`,
  `tests/lit/VRCToUdonHL/replace-once-host-allocations.mlir` (the
  constructor, its once-called helper and its loop; an export, an exported
  constructor, a helper called twice and dynamic sizes; a null guard with an
  erased free; a reset guard, a guard pointer passed to a call, a realloc,
  an escape to an extern and a free of either a static object or a block;
  the free list of an allocator), the once-allocation case of
  `tests/lit/VRCToUdonHL/place-host-objects-split.mlir`,
  `tests/lit/UdonHLToUdonAsm/host-allocations-report.mlir`, and the
  `host-once-allocations` build test.

### Stage 7: clones per combination of objects

Done 2026-11-30 (Q18).

- What is context-insensitive. The whole-program inliner of udonclc
  (`optimizeUnityHostStorage`) inlines every function but the ones kept out
  of line: `UDONCL_NOINLINE` functions (UdonLibC's printf sinks and engines,
  `qsort` and `bsearch`, user helpers), may-suspend functions and recursive
  ones. UdonLibC's `strlen`, `memcpy`, `strcmp` and `memset` are inlined at
  each call site, so calling them on two buffers already makes two copies;
  the case of Q18 arises when they are called from a function kept out of
  line, and for the out-of-line functions themselves.
- Calls at the placement (the first step). The placement runs after
  `vrc-lower-host-to-udonhl`, where every call of a defined function is a
  `udonhl.call`, which `HostPointsTo` treated as an escape: every object
  passed to an out-of-line function was `escape_to_extern`. A `udonhl.call`
  with the normal policy is now followed like `func.call`; one that may
  suspend (the suspended callee keeps the address in its frame) or recurse
  still escapes, and its callee's parameters are addresses the analysis
  lost. This alone places objects of the printf tests (the UdonLibC printf
  Hosts place up to 10 more objects each, the `qsort` Hosts their sorted
  locals); in the packaged examples only raw reasons change
  (`escape_to_extern` or `address_exposed` becomes `pointer_compare`,
  `pointer_to_integer`, `int64_field`, ...), and their `.uasm` is
  unchanged.
- The combination of a call site (`vrc-specialize-host-object-arguments`):
  for each pointer argument, the objects it may reach, and `raw` when it may
  also reach raw memory (an address the analysis lost, an object the
  placement does not consider, or one whose storage keeps it raw whatever
  reaches it: `unsized_storage`, `unserializable_initializer`,
  `symbol_referenced`, `address_in_scalar_initializer`,
  `relocated_initializer`, `dynamic_size`). A combination is *wanted* when
  one of its objects is raw without clones or was born in a clone (an alloca
  of a cloned caller). A callee whose call sites pass at least two
  combinations, one of them wanted, gets one clone per wanted combination,
  `<callee>__<tag>` (the objects of each argument joined by `_`, the
  arguments by `__`, `raw` for raw memory, `clone<n>` for a tag longer than
  48 characters). Call sites with equal combinations share the clone, the
  other call sites keep the original, and an original left without call
  sites is erased. The calls inside the clones are specialized in turn,
  with a new analysis per round, up to a fixed point (at most 32 rounds).
- Only where it places an object. All clones are first made on a copy of
  the module, and the placement decisions of `vrc-place-host-objects`
  (`decideHostObjectPlacement`, shared with the placement) are computed on
  it. A clone is kept when an object of its combination is placed there,
  together with the clones its call sites are in. The kept clones are made
  again on a second copy, which replaces the module only when no object
  placed without clones stays raw; if one does, every wanted combination of
  the kept functions is tried, and otherwise the module keeps no clone
  (`cloning_regressed_placement`). Clones whose call sites can share one
  body are then dropped again: all clones of a function when the original,
  called from all their call sites, places as much (no object loses its
  placed copies or gains a raw one) with fewer operations, and one clone
  when the original it rejoins keeps call sites of its own. The functions
  cloned last are tried first, at most 16 tries.
- Not cloned, with the reason in the report: an export (`exported_callee`:
  Udon calls it with any address); a function called through a function
  pointer (`indirect_call`: a `vrc.function_id` target, a dispatcher, or a
  call site in a dispatcher, which merges every indirect call of its
  signature); a recursive function (`recursive_callee`: on a cycle of calls
  or called with the recursive policy, it has no single activation per
  call site); a may-suspend function (`may_suspend_callee`: its frame,
  spill slots and resume points are per function); and a function with
  another `vrc.*` attribute, a symbol use that is not a call, or a body
  with Device (`vrc`, `vrcgpu`), async (`udonhl.frame_*`, `spill_*`,
  `suspend`, `async_*`) or compiler-annotated operations (`vrc.*`
  attributes such as the static device-resource provenance), whose
  identity later passes keep per function (`unsupported_callee`). Their
  objects keep the placement without clones.
- Limits (pass options): `max-clones-per-function`, 8 clones of one
  function of the program (the clones of its clones included;
  `clone_limit`), and a growth budget, the larger of `max-growth-percent`,
  25 percent of the operations of the function bodies, and `growth-floor`,
  256 operations (`clone_growth_limit`). Call sites beyond a limit keep the
  original. The floor was 4096 first, which let the 1799 operations of
  UdonLibC's `__udonlibc_string_vfprintf` be cloned twice in a
  2383-operation Host and tripled its `.uasm` (the udonlibc-printf test
  guards against an inlined engine); with 256 no printf engine is cloned in
  the test Hosts. A combination whose clone places nothing is
  `no_placement_unlocked`.
- Growth measure: the operations of the function bodies (every operation
  nested in a `func.func`, right before placement). Unlike a count of
  `.uasm` instructions it does not depend on the later lowering.
- Pipeline: udonclc runs the pass right before `vrc-place-host-objects`, in
  the same pass manager. After the whole-program inliner, the only
  functions with call sites are the ones kept out of line, and every call
  site is final; cloning before it would clone functions the inliner copies
  anyway, and judge combinations on call sites in helpers it later inlines
  into several callers. After the once-allocation replacement (stage 6),
  whose static objects are then ordinary globals and whose at-most-once
  rule counted the calls of the program as written. After the async
  transform, so no may-suspend function, whose frame and resume points are
  per function, is cloned. And right before the placement, so the
  decisions it predicts are those the placement makes on the same IR. The
  allocas of a clone are objects of their own (`<clone>:alloca<n>`), with
  static ranges of their own.
- Report: `storage-report.json` gets `host_function_clones` (the module
  attribute `vrc.host_function_clones`) when some function is called with
  two combinations, one of them wanted: `clones` (each with `function`, the
  function of the program before cloning, `cloned_from`, `clone`,
  `combination`, a list of `{argument, objects, raw}` with `raw` present
  only when true, `call_sites` as `<caller>:call<n>`, the n-th call of its
  caller, and the clone's `operations`), `fallbacks` (`function`, `reason`,
  `call_sites`), the limits, `growth_budget`, and `operations_before` and
  `operations_after`.

The `host-object-clones` build test, through the interpreter, calls
UdonLibC's `strlen`, `memcpy`, `strcmp` and `memset` from `UDONCL_NOINLINE`
functions on four buffers and on `kept`, whose address the program returns
as an integer:

| Function | Combinations | Clones | Without clones | With clones |
| --- | --- | --- | --- | --- |
| `measure` (`strlen`) | `greeting`, `name`, `copy`, `scratch`, `kept` | 4 (`kept` keeps the original) | all five `pointer_to_integer` (`s - str` over several objects) | the four in the Byte heap, `kept` raw |
| `duplicate` (`memcpy`) | (`copy`, `greeting`), (`scratch`, `name`), (`kept`, `greeting`) | 3 | shared with the raw `kept` | placed; the copy into `kept` is a Byte heap copy with a raw destination |
| `same` (`strcmp`) | (`greeting`, `name`), (`copy`, `scratch`), (`kept`, `greeting`) | 3 | shared with the raw `kept` | placed |
| `clear` (`memset`) | `copy`, `scratch` | 0 (both dropped again: one body places both) | | placed |

The function bodies grow from 121 to 223 operations (10 clones of 5 to 24
operations).

Example Hosts, with the stage 6 compiler and with stage 7 (placed objects
of the Byte heap, split objects with their parts, raw objects):

| Host | Stage 6 | Stage 7 | Clones | Most frequent raw reasons, stage 7 |
| --- | --- | --- | --- | --- |
| saxpy (packaged) | 2, 5 (Int32 5), 17 | the same | none (no candidate) | `unaccessed` 5, `reinterpreted_access` 5, `pointer_compare` 5, `unmodeled_operation` 2 |
| onnx-mnist (packaged) | 0, 22 (Int32 22), 50 | the same | none (no candidate) | `unaccessed` 37, `pointer_compare` 5, `int64_field` 4, `relocated_initializer` 3 |
| water-md (packaged) | 0, 5 (Int32 5), 88 | the same | none; `__vrc_static_clEnqueueWriteBuffer_1_7` on two grids is `unsupported_callee` | `unmodeled_operation` 44, `pointer_compare` 29, `int64_field` 8, `pointer_to_integer` 3 |
| lfm2-chat (`lfm2-chat-unity-library`) | 24, 96 (Int32 96), 304 | the same | none (no candidate) | `address_exposed` 141, `unaccessed` 74, `pointer_compare` 63, `unmodeled_operation` 21 |
| TinyLlama tokenizer (`cmake-package-consumer`) | 3, 19 (Int32 18, UInt16 1), 9 | the same | none (no candidate) | `unaccessed` 8, `partial_record_memory_operation` 1 |

Only the raw reasons changed, with the first step (calls followed): in the
packaged examples 1 to 9 objects move from `escape_to_extern` or
`address_exposed` to the next reason, in lfm2-chat the 3
`escape_to_extern` objects (to `pointer_compare`, `pointer_to_integer`
and `unmodeled_operation`).
Their `pointer_compare` objects are compared with addresses of other
objects in inlined code (the handle tables of the OpenCL runtime, the ONNX
session), which no clone separates. The clones place objects in the
UdonLibC printf Hosts whose constant formats are expanded into the output
primitives: `__udonlibc_string_print_text`, `store` and `emit` are cloned
per text and destination (4 to 11 clones per Host, 92 to 495 operations of
growth, 4 to 7 more objects placed that were `shared_with_raw_memory`).
The generic printf Hosts keep their one engine (`clone_growth_limit`).

Remaining gaps:

- The example Hosts place nothing new: their raw objects are raw for
  comparisons across objects in inlined code, exposure, missing accesses
  or 64-bit fields, not for out-of-line functions.
- `UDONCL_NOINLINE` asks for one Udon body; a clone gives it more, bounded
  only by the growth limits. An engine such as `vfprintf` called on many
  buffers stays shared and keeps them raw.
- May-suspend functions are never cloned, and an address passed to one
  escapes (a call that may suspend is not followed): in the async Hosts
  every object passed to an async function stays raw.
- Function pointer targets and recursive functions are not cloned.
- An address carried in an integer argument is no part of a combination.
- The pruning drops all clones of a function or single clones; it does not
  merge two compatible combinations into one clone while keeping a third
  apart (`duplicate` keeps three clones where two bodies would do).
- Compile time: the analysis and the placement decisions run once more for
  every Host, and for a Host with candidates on two or more copies of the
  module, once more per pruning try.
- How large initialized tables are placed is unchanged (Q19; stage 8
  stores them once).
- Tests: the `udonhl.call` case of `tests/lit/Analysis/host-points-to.mlir`
  (the normal and the may-suspend policy),
  `tests/lit/VRCToUdonHL/specialize-host-object-arguments.mlir` (two
  placeable buffers and two clones, a raw and a placeable buffer and one
  clone, one clone for two call sites, nested clones to a fixed point,
  recursion and a function pointer target, a `raw` argument),
  `tests/lit/VRCToUdonHL/specialize-host-object-arguments-limits.mlir`
  (`clone_limit` and `clone_growth_limit`),
  `tests/lit/UdonHLToUdonAsm/host-function-clones-report.mlir`, and the
  `host-object-clones` build test.

### Stage 8: an initializer image per typed heap

Decided 2026-12-01 (Q22 to Q27); done 2026-12-01.

Until stage 7 the initial values of every typed heap were staged in the raw
heap image as the raw objects `__vrc_byte_heap_image`,
`__vrc_int32_heap_image`, `__vrc_single_heap_image` and
`__vrc_uint16_heap_image`, and copied into arrays the program created with
one `Buffer.BlockCopy` each when an export first ran. An initialized table
was therefore stored twice: the TinyLlama tokenizer's 386753 words of token
tables occupy about 1.5 MB in `raw-heap.bytes` and again in the Int32 heap.
Q19 kept that, to avoid a `unity/Packages` change; the user reversed it.

Serialization probe (2026-12-01; batchmode Unity 2022.3.22f1 in an isolated
copy of the test template; the editor script, its `.uasm` and its results
are kept outside the repository, in the side session notes of the survey):

- `.export` slots of type `SystemByteArray`, `SystemUInt16Array`,
  `SystemSingleArray` and `SystemInt32Array`, set as public-variable
  overrides of an UdonBehaviour with the `SetPublicVariable<T>` mechanism of
  `GeneratedBindingFinalizer`, round-trip bit-exactly through a prefab save
  and a load in a fresh Editor process (Odin's binary format). That holds
  for float -0.0, the NaN payloads `0x7FC00001` and `0x7F800001`, +Inf and
  subnormals, and for large arrays: `byte[1500000]`, `ushort[750000]`,
  `float[375000]` and `int[375000]` all matched.
- The editor Udon VM, given those public variables as its heap variables,
  read every element correctly; an element write persisted within the
  session, and the heap's array was the same object as the public
  variable's.
- Cost: the prefab with about 6 MB of arrays was 8008139 bytes; saving it
  took 786 ms and loading it 63 ms.
- Not confirmed: the path through a real UdonBehaviour in play mode.
  `InitializeUdonContent` throws in batchmode outside play mode, so the
  probe copied the public variables into the VM heap with
  `SetHeapVariable`, as the EditMode lifecycle tests already do for the raw
  heap.

Decisions:

- Q22, the format: one bytes resource per typed heap, `byte-heap.bytes`,
  `int32-heap.bytes`, `single-heap.bytes` and `uint16-heap.bytes`, holding
  the little-endian element data (the bits of each float). The manifest's
  `program` gets the optional `typed_heap_initializers`, one entry per
  heap: `{heap, slot, element_type, length, initializer}`, with
  `initializer` the path of a resource named
  `typed_heap_initializer_<heap>` (`byte`, `int32`, `single`, `uint16`) of
  kind `bytes`, as `raw_heap_initializer` names the resource
  `raw_heap_initializer`. `schema_version` stays 1: an absent field means
  that no typed heap has an image, so earlier manifests stay valid.
- Q23, the length: each image holds the whole array, its zeros included,
  like the raw heap's; no zero tail is trimmed. On the external
  initialization path the heap's slot becomes `.export` (public), and the
  program neither creates nor copies it. The staged raw objects disappear,
  and `raw-heap.bytes` and `raw_heap_words` shrink by their bytes. Every
  typed heap the program uses gets an image on that path, also one of only
  zeros, so every heap behaves the same.
- Q24, the fallback: without the external initializer (the lit and codegen
  tests and the other drivers, which `emitGlobalInitialization` serves) the
  program keeps creating each typed heap with its `ctor` and then writes
  its initial values with code directly into the typed array. Nothing is
  staged in the raw heap any more, on either path.
- Q25, the typed globals: the initial values of RaiseLLVMMemory's typed
  globals in the banks `__vrc_global_bank_{i32,f32}` go into the bank's
  image too, so the external path writes no element of them with code. The
  fallback's element writes skipped every value whose `APFloat` is zero,
  which turned a -0.0 into the +0.0 of the new array; that is fixed, with
  a failing test first.
- Q26, `unity/Packages`, changed for this work only:
  `UdonclArtifactImporter` copies each typed heap image into `Sources/`
  next to `raw-heap.bytes`; `ArtifactManifestValidator` checks each entry
  (the heap is one of the four, the element type the heap's, the slot a
  non-empty safe symbol, the length positive, the resource present with
  kind `bytes` and the entry's path, and the file exactly `length` times
  the element size bytes); `GeneratedBindingFinalizer` reads each file,
  builds the typed array with `Buffer.BlockCopy` (never through float
  arithmetic, so every bit survives) and sets it with
  `SetPublicVariable<T>`. `lib/ABI/Manifest/BindingSource.cpp`, the HLSL
  target, the word-texel emitter and `examples/water-md` are not touched.
- Q27, the order of the commits, each test-first: this record; the Unity
  side with EditMode tests (manifests without the field keep working); the
  compiler's images, manifest field, public slots and report; the removal
  of the staging on the external path; the fallback's direct writes; and
  the costs and results here.

Implementation:

- Lowering (`LowerScalar.cpp`). With `vrc.external_raw_heap_initialization`
  (the `vrccl` Unity library), the module attribute
  `udonasm.typed_heap_initializers` lists one entry per typed heap the
  program uses, Byte, Int32, Single (in bank order) and UInt16: `heap`,
  `slot`, `element_type`, `length`, `initializer` (the file name) and
  `image`, the little-endian bytes of the whole array. A bank's image holds
  the placed parts' initial words and then the initial elements of
  RaiseLLVMMemory's typed globals, as bits, so a -0.0 keeps 0x80000000.
  The heap slots are `.export`; no export creates, copies or writes a typed
  heap, the length slots `__vrc_byte_heap_length` and
  `__vrc_uint16_heap_length` are gone, and a program whose only array was
  a typed heap needs no global initialization at all. Nothing is staged in
  the raw heap.
- A bank of typed globals alone (no placed part) is reported as the Int32
  or Single heap too and gets its image: the packaged onnx-mnist and
  water-md examples, which placed no initialized object, now ship
  `int32-heap.bytes` (and water-md `single-heap.bytes`) instead of
  writing their typed globals element by element.
- Without an external initializer (`emitTypedHeapCreation`), an export
  creates every typed heap and writes each initial element that is not all
  zero bits with a literal index and value: a byte through the checked
  `Convert.ToByte`, a UInt16 element through `Convert.ToUInt16`, a word
  directly and a float through `BitConverter.Int32BitsToSingle`, so -0.0
  and NaN payloads keep their bits. The fallback skipped every value whose
  `APFloat` was zero before, which wrote nothing for a -0.0 and left the
  new array's +0.0; a value is skipped now only when its bits are zero.
- `vrccl` writes each image as `<heap>-heap.bytes` (`byte`, `int32`,
  `single`, `uint16`), with a resource `typed_heap_initializer_<heap>` of
  kind `bytes` and the entry in `program.typed_heap_initializers`.
- `storage-report.json`: each `typed_heaps` entry names its `initializer`
  file on the external path; `image_base` and the raw objects
  `__vrc_*_heap_image` are gone.
- Unity (`unity/Packages`): `ArtifactManifestValidator` checks each entry:
  a known heap at most once, its element type (`SystemByte`,
  `SystemUInt16`, `SystemInt32`, `SystemSingle`), a unique safe slot, a
  positive length, `initializer` the heap's fixed file name, and the
  resource `typed_heap_initializer_<heap>` of kind `bytes` at that path,
  whose recorded `bytes` and file are exactly `length` times the element
  size. Equality, not at most: the image is the whole array by Q23, and a
  shorter file would leave the array's length to the binding.
  `UdonclArtifactImporter` copies each image to `Sources/` under its fixed
  name next to `raw-heap.bytes`. `GeneratedBindingFinalizer` reads it,
  builds the `byte[]`, `ushort[]`, `int[]` or `float[]` with
  `Buffer.BlockCopy` (`TypedHeapImages.Decode`, little-endian hosts only)
  and sets it with `SetPublicVariable<T>`. A manifest without the field
  binds nothing more.
- Interpreter: `Program` of `tests/build/udon_uasm.py` takes the
  `typed_heaps` images (`typed_heap_images(artifact, manifest)`) and sets
  each slot to a fresh array of them, as the binding does.

Costs, from the `vrccl` artifacts before and after the stage (raw heap
image bytes, the typed heap images, and the `.uasm` instructions, EXTERNs
and data slots):

| Host | `raw_heap_bytes` | Typed heap images | `.uasm` instructions | EXTERNs | Data slots |
| --- | --- | --- | --- | --- | --- |
| saxpy (packaged) | 15165 to 15152 | Byte 13, Int32 176 | 10976 to 10844 | 1871 to 1847 | 273 to 263 |
| onnx-mnist (packaged) | 16212 (unchanged) | Int32 252 | 36513 to 36417 | 6339 to 6323 | 366 to 358 |
| water-md (packaged) | 159568 (unchanged) | Int32 2252, Single 80 | 120549 to 112224 | 20321 to 18431 | 1006 to 998 |
| TinyLlama tokenizer (`cmake-package-consumer`) | 2124332 to 577296 | Byte 13, Int32 1547044, UInt16 24 | not compared | not compared | 260 to 247 |
| lfm2-chat (`lfm2-chat-unity-library`) | 4335684 to 4335288 | Byte 97, Int32 2100 | not compared | not compared | 3762 to 3752 |

The packaged archives shrink with the code that wrote typed globals
(saxpy 634516 to 628806 bytes, onnx-mnist 1893789 to 1889704, water-md
6021030 to 5624218), well within the 16 MB extraction limit. The
TinyLlama tokenizer's token tables are now stored once, in
`int32-heap.bytes`; its raw heap image keeps 577296 bytes of raw objects.
The cost moves to the prefab: the binding serializes each image as a
public-variable override (Odin binary, about 1.3 times the array bytes in
the probe), like the raw heap's.

Tests:

- `tests/lit/UdonHLToUdonAsm/typed-heap-initializers.mlir` (the external
  path: the four images with the placed values, a typed global's -0.0 and
  zeros, public slots, no creation, no length slot, no raw heap, the
  report) and `typed-heap-initializers-fallback.mlir` (the fallback's
  creation and literal writes of a byte, two UInt16 elements, a word, a
  -0.0 and a 1.5, and no staging), `typed-global-initializers.mlir` (the
  -0.0 of a typed global, test-first), and the updated `byte-heap.mlir`,
  `byte-heap-memory.mlir`, `typed-heaps.mlir` and `uint16-heap.mlir`.
- The `host-byte-heap` and `host-typed-heaps` build tests read the images
  from the artifact (whole heaps, the placed values first, nothing staged)
  and run with them through the interpreter, as do the other Host build
  tests; `host-typed-heaps` checks the manifest entries against the report
  and that the program creates no typed heap.
- EditMode: `ArtifactManifestValidatorTests` (a manifest without the
  field, two valid entries, twelve malformed entries, a missing resource,
  a heap named twice, and the importer's copies to `Sources/`),
  `GeneratedBindingFinalizerTests` (bit-exact decoding of all four element
  types, including -0.0, a quiet NaN with a payload, a signalling NaN, +Inf
  and a subnormal, wrong lengths, and the four typed public variables the
  finalizer binds), and the SDK VM lifecycle tests, which set the typed
  heap images next to the raw heap (`SetTypedHeapImages`); the MNIST
  binding prefab test compares the Host's typed heaps with the images bit
  for bit, and the TinyLlama tokenizer test runs its binding prefab, whose
  token tables are now an `int[]` public variable, in play mode.

Remaining gaps:

- The path through a real UdonBehaviour in play mode is covered by the
  TinyLlama tokenizer lifecycle test of the validation service, not by the
  probe.
- Each image is the whole heap, zeros included (Q23); a heap with a long
  zero tail (a large zero-initialized buffer) serializes its zeros in the
  prefab.
- The fallback writes every nonzero element with literal code, which for a
  large table is far larger than the image; only the lit and codegen tests
  and the drivers without a binding use it.

## Non-goals

Run-time pointer translation or address-range tables, a typed allocator,
growing heaps, the Int64 heap, and performance measurement (functional
checks only).

## Open follow-ups

- Which code counts as "executed at most once": decided in stage 6 (the
  static constructor and null guards); an export that U# calls only once by
  convention is not established by anything and stays out.
- 64-bit fields before the Int64 heap: two Int32 slots, low word first as
  in the raw heap, or a reason to stay raw.
- Element index recovery from a byte pointer that is kept in memory or
  advanced in a loop: done in stage 4 by an exact division of the logical
  address by the record stride; a loop that carries the element index
  instead, saving the division, is not derived.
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
- Context sensitivity of placement: done in stage 7 for the functions kept
  out of line, by cloning them; see its remaining gaps.
- Context sensitivity: the string sinks of every export flow into one
  `vfprintf`, which merges their objects in a context-insensitive analysis;
  stage 7 does not clone it beyond its growth limit.
