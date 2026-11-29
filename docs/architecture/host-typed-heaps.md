# Typed heaps of Host storage

Status: design agreed 2026-11-29; stage 0 (VM verification of the
externs) and stage 1 (the points-to analysis in `lib/Analysis`) done
2026-11-29, the other stages not implemented.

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

- A pointer value stays a logical, contiguous C byte address. `sizeof`,
  `offsetof`, pointer difference, comparison and `NULL` (0) keep their C
  meaning, and a split object keeps a unique byte address range; the
  range is not backed by raw-heap words.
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
- a variable-size `memcpy`, `memmove` or `memset`;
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
- Each new heap gets its own initializer image and its own manifest fields,
  validated like the raw heap's by `ArtifactManifestValidator`.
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
- Types: keep the element type information through
  `vrc-raise-llvm-raw-memory`. Today `AllocaPattern` keeps only a byte size
  and alignment, `GEPPattern` lowers to a byte-offset `udonhl.ptr_add`, and
  `GlobalPattern` keeps aggregate initializers as bytes and drops TBAA.
- Placement: a new MLIR pass decides each object's heap and partial structs
  from the analysis, rewrites typed accesses to (heap, index) and copies to
  per-part copies, and records the decision for `storage-report.json`.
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
2. The Byte heap and the placement pass.
3. `memcpy`/`memmove`/`memset` as `Buffer.BlockCopy` and `Array.Clear`.
4. The Single heap.
5. The UInt16 heap.
6. One-shot constant-size `malloc` calls as static typed slots.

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
- A nonzero `memset` fill without an `Array.Fill` extern.
- Contracts that could later accept typed heaps: `udonSortFloat` sorting a
  Single heap range directly, `udonhl.string_from_utf16` reading a UInt16
  heap, and asynchronous transfers staged with `BlockCopy`.
- What placement needs beyond `HostPointsTo`: the analysis records only
  the offset and width of stores, not the type of every load and store
  per object, and it does not say whether an object's address reached a
  use other than a typed access (an exposed object is one sign, but a
  pointer comparison or a tracked `ptrtoint` round trip is not exposure).
  The element types of objects (alloca and global aggregate types, GEP
  source element types, TBAA) are gone after `vrc-raise-llvm-raw-memory`.
- Context sensitivity: the string sinks of every export flow into one
  `vfprintf`, which merges their objects in a context-insensitive analysis.
