# Host C library (UdonLibC)

Status: design agreed 2026-11-27; implementation in progress.

Host C is compiled with `-nostdlibinc` and today sees only Clang's
freestanding headers. UdonLibC adds a C standard library for Host code. It is
based on Picolibc and uses Udon externs wherever Udon already provides the
operation.

## Packages

- `libraries/udonlibc` (`UdonLibCConfig.cmake`, target `UdonLibC::libc`): the
  C standard library. It is active only for targets that link it.
- A separate Udon-specific helper package holds non-standard helpers: bridges
  between C buffers and `udon_int32_array_t`, UTF-16 helpers, and typed sorts
  backed by `System.Array.Sort` (`udonSortInt32`, `udonSortFloat`). Standard
  names stay in UdonLibC; UdonCL-only helpers use the `udon` camelCase prefix.

## Source and build

- Picolibc is pinned to one stable release. Only the files that are used are
  vendored unmodified under `third_party/picolibc`, with per-file digests in
  `SOURCE.json` and licenses in `docs/dependencies.md`. Udon-specific
  configuration and overrides live in `libraries/udonlibc`.
- The library is compiled once at build time to MLIR bytecode and passed to
  udonclc with `--host-link-library <file>`. `udonclc --emit-host-link-library
  --host-llvm <lib.bc> -o <lib.mlirbc>` produces it from the linked LLVM IR
  of the library: the calling-convention normalization, `importLLVM` and the
  libcall intrinsic rewrite the C Host gets, then MLIR bytecode (text for a
  `.mlir` output). A link library must not use UdonCL annotations. `udoncl_add_unity_library` adds
  the flag when a target links `UdonLibC::libc`: a Host library target names
  its link libraries (absolute `.mlir`/`.mlirbc` paths) in the target
  property `UDONCL_HOST_LINK_LIBRARIES`, collected transitively through
  `UDONCL_HOST_LIBRARIES` like the Host sources. A target may provide only
  link libraries. The files are build dependencies of the Unity library and
  of its Host buffer plan; `udoncl_add_artifact` rejects them.

## Linking at the MLIR level

`LinkHostLibraries` is a dialect-agnostic MLIR pass with archive semantics:

- Every program symbol is kept. Only the undefined references of the
  program (symbols it references but does not have or only declares) are
  resolved from the public library definitions, transitively: the references
  of a pulled definition are resolved from the program first, then from the
  libraries.
- References are found with `SymbolTable::getSymbolUses`, which covers
  `llvm.call`, `llvm.mlir.addressof`, `func.call`, `udonhl.addressof` and
  symbol references nested in attributes.
- Only library definitions that are transitively referenced are pulled in, and
  every pulled symbol becomes private. Unused library code is never raised.
- A program definition wins over a library definition. Two libraries that
  define the same symbol are an error.
- Name-recognized intrinsic declarations (`__vrc_opencl_*`, `vrc.intrinsic`)
  may stay unresolved.
- Definition and linkage queries go through small per-dialect hooks
  (`llvm.func` linkage; `func.func` external/visibility).

The pass runs right after `importLLVM` (LLVM dialect) for Picolibc and the
Udon extern stubs. Before linking, `vrc-rewrite-intrinsics-to-libcalls`
turns the intrinsics Clang emits for C library functions that have no native
Udon lowering back into C calls, so the libraries resolve them like any other
call: the scalar f32 math intrinsics of the math functions that cannot set
errno (`floorf` as `llvm.floor.f32`, `fmaxf` as `llvm.maxnum.f32`, ...) and
`llvm.memmove`. `llvm.fabs` (expanded natively) and `llvm.memcpy` and
`llvm.memset` (raised to `udonhl.memcpy`/`udonhl.memset`) stay. udonclc links every `--host-link-library` module (the flag
may be repeated) into the C Host (`--host-llvm`) after calling-convention
normalization and import, before the SROA/Mem2Reg cleanup and the raise
passes, so pulled definitions are recovered together with the Host. This
also holds when the C Host is combined with `--host-mlir` or
`--host-library-llvm`, and for `--plan-host-buffer-capacity`. The OpenCL AOT
runtime (`--host-library-llvm`) and the Host MLIR (`--host-mlir`, ONNX) are
not resolved against the link libraries for now; `--host-link-library`
without `--host-llvm` is an error. It is designed to also replace `linkUnityHostLibrary` after
recovery (func dialect) for ONNX-derived modules and operator libraries; that
switch is a separate task because it touches the real-model gates.

## Udon externs

`udonhl.extern_call "<signature>"(args)` calls an arbitrary static Udon extern.
Extern stubs are written in MLIR as `llvm.func` bodies, for example:

```mlir
llvm.func @sqrtf(%x: f32) -> f32 {
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  llvm.return %r : f32
}
```

Stage 1 uses externs for `float` math (`UnityEngineMathf`), `System.Array.Sort`,
`System.String` construction and `UnityEngine.Debug.Log`. `spir_func` calls that
Clang emits for libc names are normalized to the C calling convention.

## Stages

1. Without varargs or indirect calls: `string.h`, `ctype.h`, `stdlib.h` number
   conversion and `rand`, `errno`, the `float` subset of `math.h`, and
   `putchar`/`puts`/`fputs`/`fwrite`/`fgetc`/`fgets`. stdio goes through link-time
   hooks `udonlibc_write`/`udonlibc_read`. The bundled backends are a
   `Debug.Log` backend and a buffer backend that U# drains and fills; a user
   may define the hooks instead. Last, `malloc`/`free`/`calloc`/`realloc` use
   nano-malloc over a static arena of `UDONLIBC_HEAP_BYTES` (default 64 KiB).
   Exhaustion returns `NULL` with `errno = ENOMEM`.
2. Varargs in the compiler, then the `printf` family.
3. Indirect calls lowered to a switch over function ids, then `qsort`,
   `bsearch` and Picolibc `FILE` streams.

`double` is not supported: Host has no f64 storage, so only `float` math
functions are declared.

## Tests

Every pass and function gets a failing test first: lit/FileCheck for passes,
native tests plus an Udon compile check through the CMake package path for
library functions.
