# Host C library (UdonLibC)

Status: design agreed 2026-11-27; implementation in progress.

Host C is compiled with `-nostdlibinc` and today sees only Clang's
freestanding headers. UdonLibC adds a C standard library for Host code. It is
based on Picolibc and uses Udon externs wherever Udon already provides the
operation.

The historical measurements below used the former `tests/build/udon_uasm.py`
interpreter. Current Host C behavior runs in the SDK Udon VM as part of the
[Unity Editor gate](../validation/unity-ci.md).

## Quick reference

```cmake
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)
find_package(UdonHostUtils 0.1 CONFIG REQUIRED)
udoncl_add_host_library(app host.c)
target_link_libraries(app INTERFACE
  UdonLibC::libc            # or only the targets below, which link it
  UdonLibC::heap            # malloc needs an sbrk
  UdonLibC::stdio_debuglog  # or UdonLibC::stdio_buffer, or your own hooks
  UdonLibC::printf_int      # optional: the integer-only printf family
  UdonHostUtils::utils)
target_compile_definitions(app INTERFACE UDONLIBC_HEAP_BYTES=16384)
udoncl_add_unity_library(app_unity HOST_LIBRARIES app)
```

| Target | Provides | Definition (default) |
| --- | --- | --- |
| `UdonLibC::libc` | headers and link libraries (`udonlibc.mlirbc`, `udonlibc-mathf.mlirbc`) | |
| `UdonLibC::heap` | `sbrk` over a static arena (Host C) | `UDONLIBC_HEAP_BYTES` (65536) |
| `UdonLibC::stdio_buffer` | stdio hooks over ring buffers; U# exports `UdonlibcStdioDrain`, `UdonlibcStdioPending`, `UdonlibcStdioFeed` | `UDONLIBC_STDIO_BUFFER_BYTES` (4096 per stream, power of two) |
| `UdonLibC::stdio_debuglog` | stdio hooks that log each stdout/stderr line with `Debug.Log`/`LogError` | `UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES` (256, power of two) |
| `UdonLibC::printf_int` | the integer-only `printf` family (no float conversions, no positional arguments) | `UDONLIBC_PRINTF_INT` |
| `UdonHostUtils::utils` | `<udonhost/...>` and `udonhostutils.mlirbc`, `udonhostutils-sort.mlirbc`; no UdonLibC needed | |

udonclc links only the functions a Host calls. Link at most one stdio
provider; a stdio call without one fails with "requires a definition:
udonlibc_write", and `malloc` without `UdonLibC::heap` (or a Host `sbrk`)
with "requires a definition: sbrk". Everything listed below is linked and
lowered for Udon unless marked otherwise.

- `<string.h>`: `memchr`, `memcmp`, `memcpy`, `memmove`, `memset`, `strcat`,
  `strchr`, `strcmp`, `strcpy`, `strcspn`, `strlen`, `strncat`, `strncmp`,
  `strncpy`, `strpbrk`, `strrchr`, `strspn`, `strstr`; `strnlen` and
  `strtok_r` need `_POSIX_C_SOURCE` or `_DEFAULT_SOURCE`.
- `<ctype.h>`: `isalnum`, `isalpha`, `isblank`, `iscntrl`, `isdigit`,
  `isgraph`, `islower`, `isprint`, `ispunct`, `isspace`, `isupper`,
  `isxdigit`, `tolower`, `toupper` (ASCII, C locale, inlined).
- `<stdlib.h>`: `abs`, `labs`, `llabs`, `div`, `ldiv`, `lldiv`, `atoi`,
  `atol`, `atoll`, `strtol`, `strtoul`, `strtoll`, `strtoull`, `rand`,
  `srand`, `rand_r`; `malloc`, `free`, `calloc`, `realloc` (nano-malloc,
  `NULL` with `ENOMEM` when the arena is full); `qsort`, `bsearch`, and
  `qsort_r` in the GNU order with `_GNU_SOURCE` or the BSD order with
  `_DEFAULT_SOURCE` or `_BSD_SOURCE` (a constant comparator gets its own
  specialized copy). `long` is 64-bit.
- `<errno.h>`: a global `errno`.
- `<math.h>` (float only, UdonLibC's header): `sqrtf`, `expf`, `exp2f`,
  `logf`, `log2f`, `log10f`, `powf`, `sinf`, `cosf`, `tanf`, `asinf`,
  `acosf`, `atanf`, `atan2f`, `floorf`, `ceilf`, `fabsf`, `rintf`,
  `nearbyintf` (`UnityEngineMathf` externs); `truncf`, `roundf`, `modff`,
  `copysignf`, `fminf`, `fmaxf`, `fmaf` (not fused), `fmodf`, `ldexpf`,
  `frexpf` (C); `fpclassify`, `isnan`, `isinf`, `isfinite`, `isnormal`,
  `signbit`, the comparison macros, `INFINITY`, `NAN`, `HUGE_VALF` and the
  `M_*` constants as `float`. No `errno`, no exceptions.
- `<stdio.h>` (stage 1, UdonLibC's header, unbuffered): `fputc`, `putc`,
  `putchar`, `fputs`, `puts`, `fwrite`, `fflush`, `fgetc`, `getc`,
  `getchar`, `fgets`, `fread`, `feof`, `ferror`, `clearerr`, `EOF`,
  `stdin`, `stdout`, `stderr`. A Host may instead define the hooks
  `udonlibc_write`, `udonlibc_read` and optionally `udonlibc_flush`
  (`<udonlibc/stdio_hooks.h>`).
- `<stdio.h>` user streams (stage 3, as in Picolibc): `FDEV_SETUP_STREAM`,
  `fdevopen` (needs `UdonLibC::heap` like `malloc`), `fclose`,
  `fdev_close`, `_FDEV_SETUP_READ`/`_WRITE`/`_RW`, `_FDEV_EOF`,
  `_FDEV_ERR`: a `FILE` whose `put`, `get` and `flush` functions do its
  I/O, usable with every function above. A `put` that writes, a `get` that
  reads or a `flush` that flushes through `<stdio.h>`, on any `FILE`, is
  rejected as recursive; a `get` may `fflush(stdout)`.
- `<stdio.h>` `printf` family (stage 2, Picolibc's `vfprintf`): `printf`,
  `fprintf`, `vprintf`, `vfprintf` (through the hooks) and `snprintf`,
  `sprintf`, `vsnprintf`, `vsprintf` (no hook needed). Every conversion
  except `%n` and wide characters, with flags, width, precision, `*` and
  positional arguments (`%1$d`); `%f %e %g %a` format the `double` a
  `float` is promoted to, with Picolibc's non-exact digits (a halfway case
  such as `%.0f` of 1.5 is not rounded to even). With `UdonLibC::printf_int`
  the same calls use the integer variant: `%f` prints `*float*` and there
  are no positional arguments.
- `<udonhost/utf.h>`: `udonUtf8Decode`, `udonUtf8Encode`, `udonUtf16Decode`,
  `udonUtf16Encode`, `udonUtf8ToUtf16`, `udonUtf16ToUtf8`,
  `udonUtf8CodePointCount`, `udonUtf16CodePointCount` (U+FFFD for invalid
  input, `snprintf`-style converters).
- `<udonhost/array.h>`: `udonInt32ArrayWrite`, `udonInt32ArrayRead`,
  `udonInt32ArrayWriteBytes`, `udonInt32ArrayReadBytes`,
  `udonInt32ArrayWriteUtf16`, `udonStringToUtf16`, `udonStringToUtf8`.
- `<udonhost/sort.h>`: `udonSortInt32`, `udonSortFloat` (`System.Array.Sort`
  on the raw heap).
- UdonCL headers every Host sees, lowered as intrinsics without a link
  library: `udonStringFromUtf16` (`<udoncl/string.h>`); `udonDebugLog`,
  `udonDebugLogWarning`, `udonDebugLogError` (`<udoncl/debug.h>`);
  `udonRawMemoryArray`, `udonRawMemoryWordIndex` (`<udoncl/raw_memory.h>`,
  SPIR only). In a native build the string and debug functions are only
  declared.
- Declared but not provided (link error "requires a definition"): the
  other Picolibc `string.h`/`stdlib.h` functions, such as `strdup`,
  `strerror`, `strtok`, `strtod`, `atof`, `aligned_alloc` and
  `reallocarray`.
- `<fenv.h>` is Picolibc's header (no exceptions, `FE_TONEAREST` only).
- Not yet: the `scanf` family and `ungetc`; `double` arithmetic is not
  supported (no f64 storage on the Host).

## Packages

- `libraries/udonlibc` (`UdonLibCConfig.cmake`, target `UdonLibC::libc`): the
  C standard library. It is active only for targets that link it.
- `libraries/udonhostutils` (`UdonHostUtilsConfig.cmake`, target
  `UdonHostUtils::utils`, headers `<udonhost/...>`) holds the Udon-specific
  helpers that are not part of the C standard: UTF-8 and UTF-16
  conversions, bridges between C buffers and `udon_int32_array_t`, and
  typed sorts backed by `System.Array.Sort` (`udonSortInt32`,
  `udonSortFloat`). Standard names stay in UdonLibC; UdonCL-only helpers use
  the `udon` camelCase prefix.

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
  `.mlir` output). A link library must not use UdonCL annotations other
  than `UDONCL_NOINLINE`, which its functions keep until they are linked.
  `udoncl_add_unity_library` adds the flag when a target links
  `UdonLibC::libc`: a Host library target names
  its link libraries (absolute `.mlir`/`.mlirbc` paths) in the target
  property `UDONCL_HOST_LINK_LIBRARIES`, collected transitively through
  `UDONCL_HOST_LIBRARIES` like the Host sources. A target may provide only
  link libraries. The files are build dependencies of the Unity library and
  of its Host buffer plan; `udoncl_add_artifact` rejects them.

## UdonLibC package

- `libraries/udonlibc/UdonLibCSources.cmake` lists what UdonLibC compiles:
  the Picolibc sources, UdonLibC's own C sources (`src/math`, `src/stdio`,
  `src/stdlib`, `src/malloc`), the Host C sources that consumers compile
  (`host/heap.c`, `backends/stdio_buffer.c`, `backends/stdio_debuglog.c`),
  the MLIR
  modules of Udon extern stubs (`src/math/mathf.mlir`), the public include
  directories
  (`libraries/udonlibc/include` with the hand-written `picolibc.h`, and
  Picolibc's `libc/include`), the private Picolibc include directories
  (`libc/locale`, `libc/search`, `libc/stdio`) and the compile definitions
  (`__IEEE_LITTLE_ENDIAN`:
  `machine/ieeefp.h` needs the float byte order before it includes
  `picolibc.h`, and the SPIR target does not predefine
  `__FLOAT_WORD_ORDER__`).
- `picolibc.h` replaces the header Picolibc generates from `picolibc.h.in`:
  one Udon thread (`__GLOBAL_ERRNO`, `__SINGLE_THREAD`, no TLS), the C locale
  only (`_PICOLIBC_CTYPE_SMALL`, no `__MB_CAPABLE`), byte loops over
  word-at-a-time string code (`__PREFER_SIZE_OVER_SPEED`), tinystdio and
  nano-malloc. It documents every option that stays off.
- `libraries/udonlibc/CMakeLists.txt` builds the link libraries when UdonCL
  is built (target `udonlibc`, part of `all`): each C source is compiled
  with the Host flags of `udoncl_add_host_library` plus `-ffreestanding
  -fno-builtin` (Clang must not turn the loops of `memcpy` and `memset` into
  calls of themselves). The Picolibc sources see Picolibc's `libc/include`
  before the UdonLibC replacement headers (`stdio.h`, `math.h`): the
  `strto*` sources include Picolibc's tinystdio `<stdio.h>` through
  `local-stdio.h`, while consumers and UdonLibC's own sources see the
  UdonLibC headers. The objects are linked with `llvm-link` and imported
  with `udonclc
  --emit-host-link-library` into `udonlibc.mlirbc`. Each extern stub module
  is verified and written as bytecode by `udoncl-opt` into
  `udonlibc-<name>.mlirbc` (`udonlibc-mathf.mlirbc`); the libraries define
  disjoint symbols. Building them once with the compiler keeps the
  installed consumers free of Picolibc builds; they need only udonclc to
  link them.
- The `UdonCLCompiler` install component puts the link libraries, the headers
  (`share/udonlibc/include`, apart from the UdonCL headers every Host sees;
  an UdonLibC header replaces the Picolibc header of the same name),
  `UdonLibCSources.cmake` and `lib/cmake/UdonLibC/UdonLibCConfig.cmake` into
  the prefix, and Picolibc's `COPYING.picolibc` into
  `share/licenses/UdonCL/Picolibc.COPYING`. From a source tree the
  configuration uses `build/udoncl/libraries/udonlibc/udonlibc.mlirbc`;
  `UDONLIBC_LINK_LIBRARY` overrides the path, and the extern stub libraries
  are taken from the same directory.
- `UdonLibC::libc` is a Host library without sources that carries the
  include directories, the compile definitions and the link libraries
  (`UDONCL_HOST_LINK_LIBRARIES`). A Host library links it like a CMake
  library:

  ```cmake
  find_package(UdonLibC 0.1 CONFIG REQUIRED)
  udoncl_add_host_library(app host.c)
  target_link_libraries(app INTERFACE UdonLibC::libc)
  udoncl_add_unity_library(app_unity HOST_LIBRARIES app)
  ```

  `udoncl_add_unity_library` follows the `INTERFACE_LINK_LIBRARIES` of
  UdonCL source libraries transitively, as CMake propagates usage
  requirements: the sources of a linked library of the same kind join the
  unit of the linking library, and its include directories, definitions,
  compile options and Host link libraries apply to that unit. An aggregate
  Host library may instead name it next to its sources
  (`UDONCL_HOST_LIBRARIES app_sources UdonLibC::libc`); as a separate
  `HOST_LIBRARIES` entry it is linked, but gives the other entries no
  headers. A Host library that does not link it does not see the UdonLibC
  headers.
- The headers follow the C standard: `-std=c11` hides POSIX functions such
  as `strnlen` and `strtok_r` unless the Host defines `_POSIX_C_SOURCE`
  (or `_DEFAULT_SOURCE`) before including them, and `qsort_r` unless it
  defines `_GNU_SOURCE`, `_DEFAULT_SOURCE` or `_BSD_SOURCE`.
- `string.h` (stage 1): `memchr`, `memcmp`, `memcpy`, `memmove`, `memset`,
  `strcat`, `strchr`, `strcmp`, `strcpy`, `strcspn`, `strlen`, `strncat`,
  `strncmp`, `strncpy`, `strnlen`, `strpbrk`, `strrchr`, `strspn`, `strstr`
  and `strtok_r`. In a Host compiled without `-fno-builtin`, Clang emits
  `memcpy`, `memset` and `memmove` with constant or variable sizes as LLVM
  intrinsics: `memcpy` and `memset` are raised natively, and `memmove`
  becomes a call of the library `memmove`.

- `ctype.h`: `isalnum`, `isalpha`, `isblank`, `iscntrl`, `isdigit`,
  `isgraph`, `islower`, `isprint`, `ispunct`, `isspace`, `isupper`,
  `isxdigit`, `tolower` and `toupper` for ASCII in the C locale
  (`_PICOLIBC_CTYPE_SMALL`: comparisons, no `_ctype_` table). The header
  also defines them as `extern inline` (`gnu_inline`, `always_inline`)
  functions, so Host calls are inlined; the library definitions serve
  calls made without the header.

- `errno.h`: `errno` is a global `int` (`__GLOBAL_ERRNO`).
- `stdlib.h` integer functions: `abs`, `labs`, `llabs`, `div`, `ldiv`,
  `lldiv`, `atoi`, `atol`, `atoll`, `strtol`, `strtoul`, `strtoll`,
  `strtoull` (`ERANGE` and `EINVAL` in `errno`), `rand`, `srand` (Picolibc's
  64-bit linear congruential `random`/`srandom`, `RAND_MAX` 0x7fffffff) and
  `rand_r` (the minimal standard generator). `long` is 64-bit on the Host.
  All of them are in the link library, checked natively and lowered for
  Udon (`udonlibc-cmake-package` calls each of them). They rely on these
  Host compiler expansions, since Udon has only signed SystemInt64 externs:
  - `abs`, `labs`, `llabs`: Clang emits `llvm.abs` for the builtin call in
    the Host (so the library definitions are not linked) and for
    `i < 0 ? -i : i` in the library; `vrc-expand-scalar-intrinsics`
    expands it to a select of the value and its negation.
  - `atoi`, `atol`, `atoll`, `strtol`, `strtoll`: the overflow cutoff of
    `strtoi.h` zero-extends an `i8` to `i64` (`LowerHostToUdonHL` extends
    through i32) and divides with `udiv i64`. `LowerHostToUdonHL` expands
    the unsigned i64 division and remainder with signed operations
    (Hacker's Delight 9-3): a divisor of 2^63 or more gives 0 or 1, a
    smaller one divides the halved dividend as a signed value and corrects
    the doubled quotient by one.
  - `strtoul`, `strtoull`: `__builtin_mul_overflow` and
    `__builtin_add_overflow` on 64-bit values become
    `llvm.umul.with.overflow.i64` and `llvm.uadd.with.overflow.i64`, which
    `vrc-expand-scalar-intrinsics` expands (the product overflowed when
    the multiplier is not zero and the product divided by it is not the
    multiplicand; the sum when it is below an operand).
  - `rand`, `srand`: `random` shifts its 64-bit state with `lshr i64`,
    which `LowerHostToUdonHL` expands to the arithmetic shift masked below
    the copies of the sign bit.
  - `rand_r`: `udiv i64` by 127773, the halved division only.

  `stdlib.h` also declares functions UdonLibC does not provide yet, such as
  `strtod`, `atof`, `aligned_alloc` and `reallocarray`; calling them fails
  at link time ("requires a definition").

- `stdlib.h` memory: `malloc`, `free`, `calloc` and `realloc` are
  Picolibc's nano-malloc (`libc/stdlib/{malloc,free,calloc,realloc}.c`) in
  `udonlibc.mlirbc`. They take memory from `sbrk`, which a Host library
  provides: the bundled arena `UdonLibC::heap` or the Host's own `sbrk`.
  A Host that calls `malloc` without one fails to compile with "Unity
  library helper requires a definition: sbrk".
  - `UdonLibC::heap` (`libraries/udonlibc/host/heap.c`) defines `sbrk` over
    a static array of `UDONLIBC_HEAP_BYTES` bytes (default 65536), aligned
    to `max_align_t`. The link library is built once, but each Host sizes
    its arena, so like `UdonLibC::stdio_buffer` it is Host C installed as
    source (`share/udonlibc/host`) that links `UdonLibC::libc` and joins
    the unit of the linking Host library, whose definitions apply to it:

    ```cmake
    target_link_libraries(app INTERFACE UdonLibC::heap)
    target_compile_definitions(app INTERFACE UDONLIBC_HEAP_BYTES=16384)
    ```

    As a separate `HOST_LIBRARIES` entry it is its own unit and gets the
    default size.
  - `sbrk` only grows the arena. When it cannot hold the increment, `sbrk`
    sets `errno` to `ENOMEM` and returns `(void *)-1`, and `malloc`,
    `calloc` and `realloc` return `NULL` with `errno == ENOMEM`; `realloc`
    keeps the block. `calloc` also fails with `ENOMEM` when `n * size`
    overflows. Freed blocks are kept in an address-ordered free list and
    merged with their neighbors; there are no small-block buckets
    (`__MALLOC_SMALL_BUCKET` is off). nano-malloc zeroes every block it
    returns. `malloc(0)` returns a minimal block, `realloc(NULL, n)` is
    `malloc(n)` and `realloc(p, 0)` frees `p` and returns `NULL`. A double
    free is ignored and sets `errno` to `ENOMEM`. The lock is a no-op
    (`__SINGLE_THREAD`).
  - The arena is part of the raw heap only of a Host that links
    `UdonLibC::heap`: a Host that links only `UdonLibC::libc` has no `sbrk`
    and no arena, whether or not it calls other library functions. The
    arena is not part of `UdonLibC::libc` because udonclc keeps an
    unreferenced Host global in the raw heap: the `sbrk` of a Host that
    never calls `malloc` is removed, but its arena would stay.
  - `src/malloc/{malloc,free,calloc,realloc}.c` include the vendored
    sources unmodified after `src/malloc/alias.h`, which works around two
    Host compiler limits. Picolibc defines `free` as an LLVM alias of
    `__malloc_free` (`__strong_reference`), and `LinkHostLibraries` does not
    link aliases, so `__strong_reference` is undefined after
    `<sys/cdefs.h>` and `local-malloc.h` names `free` and `malloc`
    directly. `_is_free` returns `bool` from `size & 1`, which Clang folds
    into `trunc i32 to i1`, and the Udon scalar lowering truncates only i64
    to i32 and i32 to i8 or i16 ("unsupported integer truncation"), so
    `bool` is `int` in these sources.
  - Not provided: `memalign`, `aligned_alloc`, `posix_memalign`,
    `malloc_usable_size`, `reallocarray`, `mallinfo` and the other
    `malloc.h` extensions.

- `stdlib.h` sorting and searching (stage 3): `qsort`, `qsort_r`,
  `__bsd_qsort_r` and `bsearch` in `udonlibc.mlirbc`.
  - `qsort` is UdonLibC's own (`src/stdlib/qsort.c` and the template
    `qsort_body.h`), derived from Picolibc's `libc/search/qsort.c`
    (Bentley and McIlroy's "Engineering a Sort Function") and keeping its
    University of California notice. Picolibc keeps the larger part of a
    partition on a stack of 8 levels and calls itself when the stack is
    full; the Host has no recursion, so the stack has
    `sizeof(size_t) * CHAR_BIT` levels and the call is gone. The larger
    part is pushed and the smaller one, at most half of the elements,
    sorted first, so the depth stays below log2 of the count. Elements are
    swapped as 32-bit words when the base and the size are multiples of 4,
    and as bytes otherwise; Picolibc's `unsigned long` would be a 64-bit
    Udon value per word.
  - The three argument orders share that body: `qsort`, the GNU
    `qsort_r(base, n, size, compar, thunk)` that Picolibc's `<stdlib.h>`
    declares with `_GNU_SOURCE`, and the BSD
    `__bsd_qsort_r(base, n, size, thunk, compar)` that its `qsort_r` names
    (assembler label) with `_DEFAULT_SOURCE` or `_BSD_SOURCE` otherwise.
    Under `-std=c11` without these macros no `qsort_r` is declared.
  - `bsearch` is Picolibc's `libc/search/bsearch.c`, vendored unmodified
    and iterative; `src/stdlib/picolibc_bsearch.c` declares it
    `UDONCL_NOINLINE` before including it (built like the printf wrapper
    sources, with `libc/search` as a private include directory).
  - All four are `UDONCL_NOINLINE`, so
    `vrc-specialize-host-function-pointer-arguments` gives a call with a
    constant comparator its own clone (`qsort__compare_ints`) whose
    comparisons are direct, inlined calls, and no dispatcher is left. A
    comparator chosen at run time is called through the dispatcher of its
    signature from one generic body.
  - Clang folds the comparator idiom `(a > b) - (a < b)` into `llvm.scmp`
    or `llvm.ucmp`, which `vrc-expand-scalar-intrinsics` expands, for every
    operand and result width, into the difference of the zero-extended
    greater and less comparisons.
  - Cost of sorting 64 random `int`s, measured by `udonlibc-sort` with the
    interpreter of `tests/build/udon_uasm.py`: with a constant comparator
    46,271 Udon instructions (7,627 externs); with a comparator picked
    from a table, 51,599 instructions (8,017 externs). The line counts are
    those of the whole test Hosts: 50,337 lines of Udon assembly for the
    constant one, which holds a clone for each of its 9 comparator calls,
    and 8,671 for the run-time one, which holds one `qsort` and one
    `bsearch` body.

- `math.h`: UdonLibC's own header, not Picolibc's, which is built around
  `double`. It declares only `float` functions, `float_t`, `HUGE_VALF`,
  `INFINITY`, `NAN`, the `FP_*` classes, the classification and comparison
  macros, and (with `_DEFAULT_SOURCE`, `_BSD_SOURCE` or `_XOPEN_SOURCE`)
  the `M_*` constants as `float` literals, unlike POSIX, so that
  `x * M_PI` stays `float`. No `double` function is declared, so a call of
  `sqrt` instead of `sqrtf` fails in Clang rather than in the Udon backend.
  - `UnityEngineMathf` extern stubs (`udonlibc-mathf.mlirbc`): `sqrtf`,
    `expf`, `logf`, `log10f`, `powf`, `sinf`, `cosf`, `tanf`, `asinf`,
    `acosf`, `atanf`, `atan2f`, `floorf`, `ceilf`, `fabsf`, `rintf` and
    `nearbyintf` (`Mathf.Round`), `exp2f` (`Mathf.Pow(2, x)`) and `log2f`
    (`Mathf.Log(x, 2)`). Mathf computes in `System.Math` double precision
    and rounds to `float`. `Mathf.Round` is `(float)Math.Round(x)`, which
    rounds halfway cases to even: that is `rintf` (round to nearest without
    a floating-point environment), not `roundf`.
  - C (`libraries/udonlibc/src/math`, in `udonlibc.mlirbc`): `truncf`;
    `roundf` (halfway cases away from zero); `modff`; `copysignf`; `fminf` and
    `fmaxf` (`Mathf.Min`/`Max` return their second operand when the
    comparison is false, so `Mathf.Max(1, NaN)` would be NaN); `fmaf`,
    which is not fused (`a*b` is rounded before `c` is added; Udon has no
    fused multiply-add); `fmodf`, exact by binary long division with float
    subtractions; `ldexpf` and `frexpf` with subnormals; and
    `__fpclassifyf`. Clang folds classifying comparisons of one float
    (`isnan(x) || isinf(x)`, `__builtin_isnormal`) into `llvm.is.fpclass`.
    The Host did not lower it when the header was written, so
    `fpclassify`, `isnan`, `isinf`, `isfinite` and `isnormal` call
    `__fpclassifyf`, and `islessgreater` is not `fcmp one`, which the Host
    then lowered like `!=`. Both are lowered correctly now
    (`vrc-expand-scalar-intrinsics` tests the bits for `llvm.is.fpclass`,
    and `one` is `olt` or `ogt`); the macros stay correct as they are.
  - The C code avoids float comparisons that Clang turns into unordered
    predicates (`ult`, `uge`, `ueq`, ...), which the Host did not lower
    then: `fmodf` compares the bits of non-negative floats and `roundf`
    truncates twice the fraction. `LowerHostToUdonHL` now composes every
    unordered predicate from the ordered System.Single comparisons and
    `x != x`.
  - Clang emits `nearbyintf` as `llvm.nearbyint`, which the libcall
    rewrite turns into `rintf` (nothing observes the inexact exception
    that only `rint` raises), and `modff` as `llvm.modf`, which returns a
    structure and becomes a call of `modff` with a stack slot for the
    integral part. No function sets `errno` or raises floating-point exceptions
    (`math_errhandling` is 0).

- `stdio.h` (stage 1): UdonLibC's own header and code
  (`libraries/udonlibc/src/stdio`), not Picolibc's tinystdio, whose `FILE`
  calls its `put`, `get` and `flush` function pointers. Stage 1 had no
  indirect calls; stage 3 adds the user streams of tinystdio (below) and
  keeps UdonLibC's direct paths for the standard streams and strings. It
  provides `fputc`, `putc`, `putchar`, `fputs`,
  `puts`, `fwrite`, `fflush`, `fgetc`, `getc`, `getchar`, `fgets`, `fread`,
  `feof`, `ferror`, `clearerr`, `EOF` and the streams `stdin`, `stdout` and
  `stderr`, (stage 2) the `printf` family over Picolibc's `vfprintf` (see
  "Varargs and printf") and (stage 3) `FDEV_SETUP_STREAM`, `fdevopen`,
  `fclose` and `fdev_close`; it declares nothing else, so a call of
  `scanf` fails in Clang.
  - `FILE` (`struct __file`, spelled as in Picolibc's `wchar.h`) is
    complete in `<stdio.h>` since stage 3, so a Host can define a user
    stream. It is layout-compatible with Picolibc's tinystdio
    `struct __file`, which Picolibc's `vfprintf` reads: the 16-bit
    `unget`, the `flags` byte with Picolibc's bits (`__SRD`, `__SWR`,
    `__SERR`, `__SEOF`, and `__SCLOSE` for a `FILE` of `fdevopen`) and the
    `put`, `get` and `flush` pointers. `src/stdio/file_layout.h` holds the
    shared offsets and bits, which the UdonLibC and Picolibc sides check
    with static assertions. After them come the UdonLibC fields
    (`__sink`, `__fd`, `__pos`, `__space`), zero in a user stream. The sink
    is 0 (`UDONLIBC_SINK_FUNCTIONS`) for a user stream, 1 for a standard
    stream (`__fd`, passed to the hooks) and 2 for a string buffer
    (`__pos` and the bytes of `__space` left, for `snprintf`), and
    `__udonlibc_write` and `__udonlibc_put` write to any of them.
  - The standard streams are three `FILE`s of the library with null
    function pointers, which `__udonlibc_stream(fd)` returns (`stdin` is
    `__udonlibc_stream(0)`, a `__const__` function that the Host inlines to
    the address). The Host never declares the array, and the
    constant-format expansion recognizes `stdout` and `stderr` as these
    calls. `stdin` is open for reading (`__SRD`) and `stdout` and `stderr`
    for writing (`__SWR`); `clearerr` clears only the indicators.
  - The standard streams read and write through two link-time hooks declared
    in `<udonlibc/stdio_hooks.h>`: `int udonlibc_write(int fd, const void
    *buf, size_t n)` and `int udonlibc_read(int fd, void *buf, size_t n)`.
    Each returns the bytes it transferred or -1 on an error; a read of 0 is
    the end of the file (no input available). Exactly one provider defines
    them: a bundled backend (`UdonLibC::stdio_buffer`) or the Host's own
    definitions. A Host that calls a stdio function without a provider fails
    to compile with "Unity library helper requires a definition:
    udonlibc_write".
  - UdonLibC buffers nothing. `fwrite`, `fputs` and `fputc` call
    `udonlibc_write` again for the rest of a partial write; a return of 0 or
    -1 ends the write and sets the error indicator, and `fwrite` returns the
    complete elements written. `fgetc` and `fgets` read one byte per
    `udonlibc_read` call, so no byte after a newline is consumed.
  - `fflush(stream)` calls a third, optional hook, `int udonlibc_flush(int
    fd)`, for a backend that buffers; `fflush(NULL)` flushes stdout and
    stderr. A return of -1 makes `fflush` return `EOF` and sets the error
    indicator. The link library defines a weak `udonlibc_flush` that
    returns 0 (`src/stdio/flush.c`): a backend or Host definition replaces
    it, because `LinkHostLibraries` resolves only the references the
    program does not define, and a native linker prefers the strong
    definition.
  - The end-of-file indicator is sticky (C11 7.21.7.1): once `udonlibc_read`
    returned 0, every read returns `EOF` without calling the hook until
    `clearerr`. A Host that waits for U# to supply more input calls
    `clearerr(stdin)` before it reads again.
  - User streams (stage 3, as in Picolibc): a `FILE` of the Host whose
    `put`, `get` and `flush` functions do its I/O; the hooks are not used.
    `FDEV_SETUP_STREAM(put, get, flush, flags)` initializes one (each
    function may be null; `flags` is `_FDEV_SETUP_READ`, `_FDEV_SETUP_WRITE`
    or `_FDEV_SETUP_RW`). `fdevopen(put, get, flush)` allocates one with
    `calloc`, open for writing when `put` is not null and for reading when
    `get` is not null, and returns `NULL` when both are null or the
    allocation fails; like `malloc` it needs `UdonLibC::heap` or a Host
    `sbrk`, and fails to link with "requires a definition: sbrk" otherwise.
    `fclose` flushes any `FILE` and frees one of `fdevopen` (`__SCLOSE`),
    returning 0 or `EOF` when the flush fails; Picolibc's closes only the
    `FILE`s of `fdevopen`. `fdev_close(f)` is `fflush(f)`.
    - Every function of `<stdio.h>` calls `put` once per byte it writes and
      `get` once per byte it reads, and `fflush` calls `flush`. A `put`
      returns the byte, or a negative value on an error; a `get` returns the
      byte as an `unsigned char`, `_FDEV_EOF` at the end of the input or
      `_FDEV_ERR` on an error. A `put` or `get` that fails or is null sets
      the error indicator, and `_FDEV_EOF` sets the sticky end-of-file
      indicator. A `flush` that returns a negative value makes `fflush`
      return `EOF` with the error indicator set; a null `flush` succeeds.
      A stream not open for writing writes nothing, and one not open for
      reading reads nothing and sets the error indicator, as in Picolibc.
      `fflush(NULL)` flushes only `stdout` and `stderr`.
    - The calls through the pointers are each in one out-of-line
      `UDONCL_NOINLINE` function (`write_functions`, `read_functions` and
      `flush_functions` of `write.c`, `read.c` and `stream.c`), reached
      when the sink is 0. The standard streams and strings keep their
      direct paths and make no indirect call.
    - The constant-format expansion covers only `stdout` and `stderr`: a
      `fprintf` to a user stream stays on the generic path (`vfprintf`),
      which writes it through `__udonlibc_put`.
    - Limitation: the Host has no recursion, and udonclc cannot tell which
      `FILE` a call reaches. A `put` that writes, a `get` that reads or a
      `flush` that flushes through the `<stdio.h>` functions, on any `FILE`
      (the standard streams included), makes the program recursive, which
      udonclc rejects. They may call the hooks
      and `snprintf`, and a `get` may `fflush(stdout)` (as Picolibc's
      buffered `stdin` does), since the flush of a standard stream makes no
      indirect call.
  - `UdonLibC::stdio_buffer` (`libraries/udonlibc/backends/stdio_buffer.c`)
    is the bundled buffer backend. It is Host C, not a link library: its
    exports must be part of the program and a link library must not use
    the UdonCL export annotations. `UdonLibCConfig.cmake` defines it as a Host library
    over the installed source (`share/udonlibc/backends`) that links
    `UdonLibC::libc`, so a Host links it like any CMake library and its
    source joins the Host unit, compiled with the Host's definitions:

    ```cmake
    target_link_libraries(app INTERFACE UdonLibC::stdio_buffer)
    target_compile_definitions(app INTERFACE UDONLIBC_STDIO_BUFFER_BYTES=1024)
    ```

    It defines the hooks over three ring buffers in Host memory, one per
    stream, of `UDONLIBC_STDIO_BUFFER_BYTES` bytes each (default 4096). The
    capacity must be a power of two: a position masked with the capacity
    minus one is an index the Host memory recovery proves in bounds. U#
    calls three exports, which run also while another export is suspended
    (`UDONCL_EXPORT_WHILE_BUSY`; the hooks never suspend, so no buffer is
    in the middle of an update):
    - `UdonlibcStdioDrain(int fd, int[] bytes)` moves up to
      `bytes.Length` buffered bytes of stdout (1) or stderr (2), oldest
      first, into `bytes` and returns how many it moved (-1 for another
      fd). Each element is one byte, 0 to 255: the output is UTF-8 when the
      Host writes UTF-8, and decoding it into a `string` is left to U# or to
      the helper package.
    - `UdonlibcStdioPending(int fd)` returns the bytes buffered for fd:
      output not yet drained, or input not yet read (fd 0).
    - `UdonlibcStdioFeed(int[] bytes, int count)` appends the low 8 bits of
      the first `count` elements (at most `bytes.Length`) to stdin and
      returns how many fit.

    A full output buffer accepts no more bytes: `udonlibc_write` stores what
    fits and returns that count, so the stdio function sees a short write,
    returns its failure value (`fwrite` the complete elements written) and
    sets the stream's error indicator. The buffered bytes are kept and the
    newest are dropped, so U# never sees a stream with its beginning cut
    off. A full stdin likewise takes only what fits. An empty stdin reads 0
    bytes, which is the end of the file. A Host that links the backend and
    also defines the hooks fails to link ("symbol multiply defined").
  - `UdonLibC::stdio_debuglog`
    (`libraries/udonlibc/backends/stdio_debuglog.c`) is the bundled
    `Debug.Log` backend. Like the buffer backend it is Host C installed as
    source that links `UdonLibC::libc` and joins the Host unit:

    ```cmake
    target_link_libraries(app INTERFACE UdonLibC::stdio_debuglog)
    target_compile_definitions(app INTERFACE
                               UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=128)
    ```

    It collects one line per output stream, of at most
    `UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES` bytes (default 256, a power of two
    of at least 4, so every index is masked), and logs it with
    `udonDebugLog` (stdout) or `udonDebugLogError` (stderr) of the
    `System.String` that `udonStringFromUtf16` builds from its UTF-16 code
    units: `UnityEngine.Debug.Log`/`LogError` of a `string` made from a
    `char[]`.
    - A newline logs the line without the newline; an empty line is an
      empty message. A byte that does not fit in a full line first logs the
      line, so a longer line is logged in pieces of that many bytes (and a
      line of exactly that many bytes is one message). A piece ends before
      a UTF-8 sequence it would cut, which starts the next piece.
      `fflush` (`udonlibc_flush`) logs a partial line; `fflush(NULL)` logs
      stdout's, then stderr's.
    - The bytes are decoded as UTF-8: invalid UTF-8 becomes U+FFFD, one per
      maximal subpart as in UdonHostUtils, and a sequence that the end of
      the line or `fflush` cuts off is one U+FFFD. Code points above U+FFFF
      become surrogate pairs.
    - The backend has its own small decoder rather than linking
      UdonHostUtils: UdonLibC stays usable without UdonHostUtils, and the
      decoder must tell a sequence cut off by the end of a full line (kept
      for the next piece) from an invalid one, which the `snprintf`-style
      converters of `<udonhost/utf.h>` do not report.
    - `udonlibc_write` accepts every byte; stdin has no input
      (`udonlibc_read` returns 0, the end of the file). A Host that links
      both backends, or a backend and its own hooks, fails to link
      ("symbol multiply defined").
    - The lengths of the two lines are separate variables, not an `int`
      array: Clang indexes an `int` array with a constant index by bytes
      (`getelementptr i8, @lengths, 4`), which the Host memory recovery of
      an array that is not part of the raw heap rejects ("GEP type
      reinterpretation").

## UdonHostUtils package

- `libraries/udonhostutils/UdonHostUtilsSources.cmake` lists the C sources
  (`src`) and the public include directory (`include`, `<udonhost/...>`).
  The sources use no UdonCL annotations and no C library function, so
  UdonHostUtils is a Host link library like UdonLibC, not Host C that every
  consumer compiles: `libraries/udonhostutils/CMakeLists.txt` compiles them
  with the Host flags plus `-ffreestanding -fno-builtin`, links them with
  `llvm-link` and imports them with `udonclc --emit-host-link-library` into
  `udonhostutils.mlirbc` (target `udonhostutils`, part of `all`), and
  udonclc links only the helpers a Host calls. Its MLIR modules of Udon
  extern stubs (`UDONHOSTUTILS_EXTERN_STUBS`: `src/sort.mlir`) are written
  as bytecode by `udoncl-opt` into `udonhostutils-<name>.mlirbc`
  (`udonhostutils-sort.mlirbc`) next to it, and `UdonHostUtils::utils`
  links both. UdonHostUtils does not need UdonLibC.
- The `UdonCLCompiler` install component puts the link library and the
  headers into `share/udonhostutils` (apart from the UdonCL headers every
  Host sees) and `UdonHostUtilsConfig.cmake` into
  `lib/cmake/UdonHostUtils`. From a source tree the configuration uses
  `build/udoncl/libraries/udonhostutils/udonhostutils.mlirbc`;
  `UDONHOSTUTILS_LINK_LIBRARY` overrides the path. `UdonHostUtils::utils`
  is a Host library without sources that carries the include directory and
  the link library (`UDONCL_HOST_LINK_LIBRARIES`):

  ```cmake
  find_package(UdonHostUtils 0.1 CONFIG REQUIRED)
  target_link_libraries(app INTERFACE UdonHostUtils::utils)
  ```

- Lengths, capacities and offsets are `int32_t` and count units: bytes of
  UTF-8 (`char`), code units of UTF-16 (`uint16_t`, the units of a
  `System.String`) or array elements.
- `<udonhost/utf.h>`: `udonUtf8Decode`, `udonUtf8Encode`, `udonUtf16Decode`,
  `udonUtf16Encode`, `udonUtf8ToUtf16`, `udonUtf16ToUtf8`,
  `udonUtf8CodePointCount` and `udonUtf16CodePointCount`.
  - An invalid sequence decodes to U+FFFD, one per maximal subpart (The
    Unicode Standard 3.9, as in the WHATWG Encoding Standard): overlong
    forms, encoded surrogates and values above U+10FFFF are replaced byte by
    byte, a truncated sequence once, and an unpaired UTF-16 surrogate once.
    Encoding a value that is not a scalar value encodes U+FFFD.
  - The decoders return the units consumed and the encoders the units
    produced, negated when the input was invalid and U+FFFD was used; the
    encoders write nothing when the capacity is too small. A decoder with
    an empty input returns 0 and stores nothing.
  - The converters follow `snprintf`: they write complete code points only
    (never half of a surrogate pair or of a UTF-8 sequence) up to
    `capacity - 1` units, then a 0 unit when `capacity > 0`, and return the
    units of the whole conversion; the result is complete when it is less
    than `capacity`. A negative source length reads up to the first 0 unit.
  - The code avoids two Host compiler limits: comparison results are
    `int`, not `bool` (`trunc i32 to i1`); and no `x < 0 ? -x : x`, which
    Clang folds into `llvm.abs`. Clang narrows the range checks of a
    zero-extended `i8` or `i16` load into `i8`/`i16` comparisons, which
    `LowerHostToUdonHL` widens to `i32` (the operands masked to their low
    bits, and sign-extended for a signed predicate), so bytes and units are
    loaded directly.
- `<udonhost/array.h>` bridges C buffers and the Udon objects of
  `<udoncl/array.h>` and `<udoncl/string.h>`:
  - `udonInt32ArrayWrite` and `udonInt32ArrayRead` copy `int32_t` elements
    from and to `array[offset, offset + count)`, and
    `udonInt32ArrayWriteBytes` and `udonInt32ArrayReadBytes` copy bytes
    (elements 0 to 255; the low 8 bits of each element). The range is
    clamped to the array (nothing for a negative offset or count, or an
    offset beyond the array) and they return the elements copied.
  - `udonInt32ArrayWriteUtf16` writes the UTF-16 units of UTF-8 text into
    the elements from `offset` on, one unit per element, for U# to build a
    `string` from them. It writes the code points that fit completely, no
    terminator, and returns the units of the whole text.
  - `udonStringToUtf16` copies the units of a `udon_string_t` unchanged and
    `udonStringToUtf8` converts it to UTF-8 (unpaired surrogates become
    U+FFFD), both `snprintf`-style.
  - The Udon objects are read and written only through the accessors
    (`SystemInt32Array.__Get`/`__Set`/`__get_Length`,
    `SystemString.__get_Length` and `ToCharArray` of one unit), which stay
    declarations in the link library and are lowered in the linking Host.
    Helpers that take an Udon object are `always_inline`, so the objects
    are passed only to the public functions.
  - `src/utf.c` shares its decoder and encoder with `src/array.c` as
    external definitions with reserved names (`__udonhost_decode_utf8`,
    ...), which the Host links with the bridges.
- `<udonhost/sort.h>`: `void udonSortInt32(int32_t *values, int32_t
  count)` and `void udonSortFloat(float *values, int32_t count)` sort in
  place in ascending order. A count of 0 or 1, or a negative one, sorts
  nothing (`values` may then be null); otherwise the values are 4-byte
  aligned, as C requires of `int32_t` and `float` objects.
  - In Udon `udonSortInt32` calls `System.Array.Sort(Array, int, int)` on
    the raw heap: `src/sort.c` passes `udonRawMemoryArray()`,
    `udonRawMemoryWordIndex(values)` and `count` to the extern stub
    `__udonhost_sort_int32_words` (`src/sort.mlir`). A misaligned pointer
    would sort the elements that contain it (undefined behavior, as in C).
  - `udonSortFloat` sorts the numbers in the IEEE 754 total order (`-inf <
    ... < -0.0 < +0.0 < ... < +inf`) and puts every NaN after them with its
    bits (sign and payload) kept; the order of the NaNs is unspecified. It
    moves the numbers to the front, maps their bits to `int32_t` values in
    the same order (a negative pattern `b` becomes `b ^ 0x7fffffff`, so
    `-0.0` is -1), sorts them with `udonSortInt32` and maps them back. The
    float bits are accessed through a `may_alias` `int32_t` type.
  - `<udoncl/raw_memory.h>` exists only for SPIR, so `src/sort.c` selects
    the implementation of `udonSortInt32` with `__SPIR__`: a native build
    (the native tests) sorts with a heap sort in C, without recursion. The
    float sort is the same C in both builds, so the native tests check its
    order and NaN placement.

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
without `--host-llvm` is an error.

The same pass also links whole objects, as the LLVM linker links object files
before it searches archives: every `builtin.module` marked
`udoncl.host_library` nested in the program is merged first, in full, and the
archive libraries of its `libraries` option are searched after that.
udonclc's `linkUnityHostLibrary` uses the object form after recovery (func
dialect) to link the recovered OpenCL AOT runtime into the Host and the
runtime-free Host C into an ONNX Host. The two forms differ where object and
archive linking differ: a symbol that both the program and a nested object
define publicly fails ("Host library redefines ..."), while a program
definition wins over an archive library definition, which is then never
pulled. Local symbols stay apart in both: a colliding static is renamed
([refactor-baseline-and-mlir-pipeline.md](refactor-baseline-and-mlir-pipeline.md),
"Linking").

## Udon externs

`udonhl.extern_call "<signature>"(args)` calls an arbitrary static Udon extern.
Extern stubs are written in MLIR as `llvm.func` bodies, for example:

```mlir
llvm.func @sqrtf(%x: f32) -> f32 {
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  llvm.return %r : f32
}
```

A stub sees a `udon_string_t` or `udon_int32_array_t` as `!llvm.ptr<200>`
or `!llvm.ptr<201>` (the reserved address spaces of `udoncl/string.h` and
`udoncl/array.h`), and passes it to the extern as the `SystemString` or
`SystemInt32Array` object; `vrc-raise-llvm-raw-memory` raises the call with
the stub. Raw C pointers (address space 0) are byte offsets, not Udon
objects, and are rejected:

```mlir
llvm.func @sortRange(%array: !llvm.ptr<201>, %index: i32, %length: i32) {
  udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
  llvm.return
}
```

Stage 1 uses externs for `float` math (`UnityEngineMathf`,
`libraries/udonlibc/src/math/mathf.mlir`), `System.Array.Sort`,
`System.String` construction and `UnityEngine.Debug.Log`. `spir_func` calls that
Clang emits for libc names are normalized to the C calling convention.

The UdonCL headers provide the string and logging primitives as
name-recognized Host intrinsics (`vrc-lower-host-object-intrinsics`, like
`udonStringLength`), so no link library is needed for them:

- `udon_string_t udonStringFromUtf16(const uint16_t *units, int32_t count)`
  (`udoncl/string.h`) becomes `udonhl.string_from_utf16`: a
  `SystemCharArray` of `count` chars, filled by a loop of little-endian i16
  raw-heap loads, `SystemConvert.ToChar` and `SystemCharArray.Set`, then
  `new string(chars, 0, count)`. The string is a copy; `count` must not be
  negative, and the units need only 2-byte alignment.
- `void udonDebugLog(udon_string_t)`, `udonDebugLogWarning` and
  `udonDebugLogError` (`udoncl/debug.h`) become `udonhl.extern_call` of
  `UnityEngineDebug.__Log__SystemObject__SystemVoid` (`__LogWarning__`,
  `__LogError__`): the `SystemString` is the `System.Object` message.
- A native build has neither managed strings nor a Unity console. The
  headers only declare these functions there, and the native program that
  links the Host defines them (a test driver can return a descriptor of the
  caller's units and record the messages).

Bulk externs such as `System.Array.Sort(Array, int, int)` work on C memory
through `udoncl/raw_memory.h`. The raw heap is one `SystemInt32Array`
(`__vrc_raw_heap`) that holds every raw global, raw alloca and the constant
pool; a C pointer is a byte offset into it, and every raw load and store
indexes that one variable. Element `i` holds bytes `4i` to `4i + 3`
little-endian: an aligned `int32_t` is one element, a `float` is one
element holding its bits (`BitConverter.Int32BitsToSingle` on load), and
`int8_t`/`int16_t` values are packed bytes of an element.
The typed heaps that take statically typed objects out of the raw heap,
each with an initializer image of its own, are described in
[host-typed-heaps.md](host-typed-heaps.md).

- `udon_int32_array_t udonRawMemoryArray(void)` becomes
  `udonhl.raw_memory_array`, whose value is the `__vrc_raw_heap` variable
  itself (no copy), so an extern that writes elements writes the C objects.
  The raw heap is created also when no raw object is planned.
- `int32_t udonRawMemoryWordIndex(const void *p)` becomes
  `udonhl.raw_word_index`, the byte address shifted right by two. `p` must
  be 4-byte aligned for the element to start at it.
- An extern may only touch elements of non-const objects the caller owns.
  Sorting a range of `int32_t` sorts those values; a `float` range would be
  ordered by its bit patterns, which is wrong for negative values, so
  `udonSortFloat` maps the bits first.
- `vrc-fold-immutable-host-memory` treats the raw heap array as an address
  of every raw object, so loads after an extern that was handed it are not
  folded.
- The functions exist only in the Udon (SPIR) build; a native build has no
  raw heap, and a helper that uses them provides a native implementation of
  its own operation.

## Varargs and printf (stage 2)

Status: varargs, the generic `printf` family and the constant-format
expansion implemented 2026-11-28.

- Scope: the `printf` family (`printf`, `fprintf`, `sprintf`, `snprintf`
  and their `v` forms). `scanf` is deferred.
- Varargs are a compiler feature, so a variadic Host C function with
  `va_start`, `va_arg`, `va_end` and `va_copy` works like `printf`. Clang
  `-target spir` keeps the `va_arg` instruction (no backend fixes a
  layout, and `va_list` is a 4-byte `void *`), promotes `char` and `short`
  to `int` and `float` to `double` in the caller, and passes a structure
  as a pointer to a `byval` copy. LLVM's `ExpandVariadics` does not
  support `spir` and skips `printf`.
- `vrc-lower-host-variadics` (`lib/Conversion/LLVMToHighLevel`) lowers them
  on the LLVM dialect after `LinkHostLibraries` and before the cleanup and
  raise passes, so it sees the whole linked program:
  - The variadic arguments live in the va stack, one Udon
    `SystemInt32Array` of the program (`__vrc_va_stack`), separate from the
    raw heap. A `va_list` holds a word index into it, an opaque 4-byte
    value that may be stored in memory or passed like any `int`.
  - The Host has no recursion and the program is whole, so every function
    that makes variadic calls owns a static region of the va stack, as
    large as its largest variadic call. The regions are disjoint; the
    module attribute `vrc.va_stack_words` is their total length.
  - Every variadic function, defined or declared, takes a trailing `i32`
    in place of `...`: the index of its first variadic argument.
  - Each variadic call stores its promoted variadic arguments into its
    caller's region at constant indices (`udonhl.va_stack_set`, one
    `__Set` per word) and passes the region's index (0 without variadic
    arguments).
  - `va_start` stores that index into the `va_list`, `va_copy` copies it,
    `va_end` does nothing, and `va_arg` reads the words at the current
    index (`udonhl.va_stack_get`, one `__Get` per word) and advances the
    index by the slot words. `va_arg(int)` is a `__Get` and an addition,
    with no byte-to-word shift and no raw-heap access.
  - The scalar Udon lowering declares `__vrc_va_stack` and
    `__vrc_va_stack_length` only for a program with va stack operations,
    and creates the array in the global initialization of every export,
    like the typed global banks: it has no initial content, so the
    binding does not initialize it. The manifest does not change.
  - `vrc-fold-immutable-host-memory` tracks the va stack as one cell, so an
    address passed as a variadic argument is followed into the callee.
  - `vrc-raise-llvm-raw-memory` rejects a variadic function, a variadic
    call or a `va_*` operation that reaches it, instead of dropping the
    `...`.
  - `host-variadics` compiles variadic C (`int`, `long long` and pointer
    arguments, a promoted `char`, a forwarded `va_list`, `va_copy`, a
    `va_list` in a structure and in a global, a variadic call between the
    `va_arg`s of a variadic function) with udonclc and runs the exported
    Udon assembly with the interpreter of `tests/build/udon_uasm.py`, which
    mimics the C# semantics of the externs. A program with only `int`
    varargs has no raw heap and no shift.
- Slots are words: an `int` (or smaller, sign- or zero-extended), a `float`
  (its bits) or a pointer (its byte address) takes one word, a
  `long long` or `double` two words, low word first as in the raw heap. A
  structure argument is its `byval` copy, which stays in the raw heap; its
  byte address fills one word.
- A `double` is passed as its i64 bits; general `double` stays
  unsupported. The caller's `fpext float to double` for a slot becomes one
  conversion, `udonhl.float_to_double_bits`: `System.Convert.ToDouble(Single)`
  then `System.BitConverter.DoubleToInt64Bits`, whose `SystemDouble` is a
  transient variable of the lowering (`__vrc_double_transient`). A `double`
  constant is its bits, and a `va_arg double` passed on to another variadic
  call is the bits it was read as. A `va_arg double` truncated to `float`
  becomes `udonhl.double_bits_to_float`, `BitConverter.Int64BitsToDouble`
  then `Convert.ToSingle(Double)`; one bitcast to `i64`, how Picolibc reads
  it, is just the two-word read. Any other `double` variadic argument or use
  of a `va_arg double` is an error. `host-variadics` averages floats passed
  as doubles and checks the double bits of signed zeros, subnormals,
  infinities and NaNs.
- Constant formats are the fast path: a `printf`, `fprintf(stdout)`,
  `fprintf(stderr)`, `snprintf` or `sprintf` call whose format is a
  constant string is expanded at compile time into direct calls of the
  output primitives, with no varargs at all (see "Constant-format
  expansion" below). It covers `%d %i %u %x %X %o %c %s %p %%` with flags,
  width and precision, including `*`, and the integer length modifiers.
  Float conversions (`%f %e %g %a`) and positional arguments (`%1$d`) fall
  back to the generic `vfprintf`, as do a non-constant format, a forwarded
  `va_list` and user variadic functions, which are not specialized.
- The generic printf is Picolibc's `vfprintf.c`, unmodified, through a wrapper TU that
  defines `my_putc` as a direct call (`stream->put` is vfprintf's only
  indirect call) and neutralizes `__strong_reference` (`LinkHostLibraries`
  does not link aliases). Floats use the non-exact `dtoa_engine` (integer
  only, no Ryu tables) and `%a` the `dtox_engine`. Every specifier except
  `%n` and wide characters is supported; `%f %e %g %a` format a `float`
  promoted to `double`, so the digits have float precision. Positional
  arguments (`%1$d`) are supported: the double variant always includes them.
- The UdonLibC `FILE` becomes layout-compatible with Picolibc's
  `struct __file`: the `flags` byte at the same offset (`__SWR`, `__SERR`)
  and `put`, `get` and `flush` left null, so no function address is stored
  as data (until the user streams of stage 3, which set them). An UdonLibC
  sink-kind field after it selects the `udonlibc_write` stream or a string
  buffer (`snprintf`, `sprintf`), or since stage 3 a user stream, and
  `my_putc` dispatches on it. UdonLibC defines its own `printf` wrappers,
  since Picolibc's store `put` pointers.
- `UdonLibC::libc` links the default double variant. An integer-only light
  variant target (`UdonLibC::printf_int`, without the float and positional
  code) replaces it for small Hosts.
- Implementation (`libraries/udonlibc/src/stdio`):
  - `picolibc_printf.h` is included first by the four sources that compile
    the vendored `vfprintf.c` (`UDONLIBC_PICOLIBC_WRAPPER_SOURCES`, built
    like Picolibc sources): it statically checks Picolibc's `struct __file`
    against `file_layout.h`, undefines `__strong_reference` (so
    `__d_vfprintf` is a call of `vfprintf`, not an alias) and provides
    `UDONLIBC_PRINTF_PUTC`, the `my_putc` of each source.
  - `picolibc_vfprintf.c` is `vfprintf` (output `__udonlibc_put`, either
    sink) and `picolibc_vfprintf_string.c` a second copy of the double
    variant, `__udonlibc_string_vfprintf`, whose output is
    `__udonlibc_put_string`: `snprintf` and `sprintf` use it, so a Host
    that formats only into strings links no hook. `picolibc_vfiprintf.c`
    (Picolibc's `vfiprintf.c`, `__i_vfprintf`) and
    `picolibc_vfiprintf_string.c` (`__udonlibc_string_i_vfprintf`) are the
    integer variant.
  - Each of the four engines is `UDONCL_NOINLINE`: its source declares it
    with `UDONLIBC_PRINTF_ENGINE` (`picolibc_printf.h`) before including
    `vfprintf.c`, whose definition inherits the annotation, so the vendored
    file stays unmodified. A Host holds one Udon body of each engine it
    links however many printf calls it makes; the calls (`snprintf` and the
    other small wrappers are still inlined) pass the engine a `FILE`
    address and a va stack index. `__udonlibc_put` (`write.c`), which the
    stream engines call from every place they output a byte, is
    `UDONCL_NOINLINE` too, so the stream sink and the hook are not inlined
    at each of them; the string engines put through the small
    `__udonlibc_put_string`, which stays inlined.
  - `snprintf.c` builds a string `FILE` on the stack
    (`UDONLIBC_STRING_FILE`: `pos` is the buffer and `space` is `n - 1`, or
    0 when `n` is 0; `sprintf` passes `SIZE_MAX`) and stores the terminator
    after the conversion; the result is vfprintf's count of every byte.
    `printf.c` calls `vfprintf` with `stdout` or the given stream.
  - Variant selection: `<stdio.h>` gives each function of the family the
    assembler label `__i_<name>` when `UDONLIBC_PRINTF_INT` is defined, and
    `UdonLibC::printf_int` is a Host library that defines it for the
    linking Host library (and names the UdonLibC link libraries, which
    `udoncl_add_unity_library` links once). `printf_int.c` compiles
    `printf.c` and `snprintf.c` again under the macro, so both variants
    are in `udonlibc.mlirbc` under different names and udonclc links only
    the one the Host calls. Two link libraries that define the same
    symbol, which `LinkHostLibraries` rejects, are never needed, and no
    library order matters. A unit compiled without the definition (a
    separate `HOST_LIBRARIES` entry) uses the double variant.
  - `picolibc.h` defines `_LDBL_EQ_DBL` (long double is double on SPIR;
    `machine/ieeefp.h`, which derives it, is skipped because UdonLibC
    predefines `__IEEE_LITTLE_ENDIAN`) and `__IO_C99_FORMATS` (Picolibc's
    default), so the integer variant has `%jd %zu %td`.
  - Compiler support it needed, each a pass of its own:
    `vrc-fold-unreachable-branches` (the `unreachable` switch defaults that
    Clang makes canonical), `vrc-expand-scalar-intrinsics` for
    `llvm.usub.sat`/`uadd.sat` (`n ? n - 1 : 0`) and
    `vrc-zero-poison-call-arguments` (the poison that IPSCCP passes for a
    parameter that is constant in every call).
  - Size on the generic path (`--no-host-printf-expansion`, or a format
    that is not constant): one `snprintf(buffer, n, "%d", x)` in a Host is
    about 15200 lines of Udon assembly (2600 externs) with the double variant and 5900
    (970 externs) with `UdonLibC::printf_int`; formatting -123456 executes
    about 4250 instructions (920 externs) and 4100 (860 externs). Ten
    calls with different formats are about 18600 and 9400 lines: each call
    adds a few hundred lines to the one engine body. Before the engines
    were `UDONCL_NOINLINE`, every call inlined its own copy (about 13800
    and 5200 lines for one call, 136000 and 50000 for ten).

## Constant-format expansion

`vrc-expand-constant-format-printf` (`lib/Conversion/LLVMToHighLevel`)
rewrites a `printf`, `fprintf` on `stdout` or `stderr`, `snprintf` or
`sprintf` call (or its `__i_` name of `UdonLibC::printf_int`) whose format
is a constant string into calls of the UdonLibC output primitives
(`libraries/udonlibc/src/stdio/print.h`), one per literal text run or
conversion. The common case then needs neither the vfprintf engine nor the
va stack.

- Pipeline: udonclc runs the pass when the link libraries define the
  primitives (UdonLibC does), on the imported C Host and on its own copy of
  every link library, after the libcall intrinsic rewrite and before
  `LinkHostLibraries`. Before linking, the family is still declared, so
  the pass recognizes UdonLibC's functions (an external variadic
  declaration with the C signature) and leaves a Host or library
  definition of the same name alone; archive linking then pulls in exactly
  the primitives the expansions introduce, and `vfprintf`, the va stack and
  the float engines only for the calls that keep the generic path. A
  library emitted with `--emit-host-link-library` keeps its calls, because
  the emission does not know the UdonLibC it will be linked with: they are
  expanded when a Host links the library. `--no-host-printf-expansion`
  keeps every call on the generic path (the generic tests use it).
- Scope: the format is read as Picolibc's vfprintf reads it: flags
  (`-+ #0` and the ignored `'`), a literal or `*` width and precision, the
  length modifiers `hh h l ll j z t` of the integer conversions, then
  `%d %i %u %x %X %o %c %s %p` or `%%`. Each variadic argument must have the
  type of its promoted C argument (`long`, `long long` and `intmax_t` are
  64-bit on the Host, `size_t` and `ptrdiff_t` 32-bit). Anything else keeps
  the generic path for the whole call: float conversions, positional
  arguments, `%n`, length modifiers of `%c %s %p` (wide characters), `L`,
  `%%` with flags, unknown or cut-off conversions, a width or precision
  that mixes digits and `*`, missing or mistyped arguments, a format that is
  not a constant string (or a constant offset into one), `stdin` or a
  stream that is not `__udonlibc_stream(1)` or `(2)`, and a primitive name
  taken by a symbol of another type.
- Primitives: every primitive takes the count of bytes the call has
  produced so far and returns it plus its own, so the expansion threads one
  value from 0 to the result of the call. Text runs of two or more bytes
  become shared private constants (`__udonlibc_printf_text`), a single byte
  a constant `%c`; `%c`, `%s` and the integer conversions pass their width
  (0 without one) and precision (-1 without one) and the flags of
  `print.h`, where a negative `*` width is the `-` flag and a negative `*`
  precision none, as in vfprintf. An argument of at most 32 bits uses the
  `int32` primitive, so an `int` needs no i64 arithmetic in Udon; `hh` and
  `h` narrow it in the caller, and `%p` is the alternate hexadecimal form
  of the 32-bit address. Only `l`, `ll` and `j` use the `int64` primitive.
  - `__udonlibc_print_{text,char,string,int32,int64}` write a `FILE`
    through `__udonlibc_write`. A failed write sets the error indicator and
    returns -1, and a primitive given a negative count writes nothing, so
    the output ends at the byte where vfprintf ends it. The bytes reach the
    hook in larger pieces than vfprintf's one byte per call (a text run, a
    field's digits), which a hook that accepts bytes by count does not
    observe.
  - `__udonlibc_string_print_*` take snprintf's buffer and size (`SIZE_MAX`
    for sprintf) instead of a `FILE`: byte `i` of the output is stored at
    `s[i]` when `i + 1 < n`, and `__udonlibc_string_print_end` stores the
    terminator, so the result, the truncation, `n == 0` and the terminator
    are those of the string `FILE`, and no stdio hook is referenced.
  - `print_fields.h` is a template over the sink, included by `print.c` and
    `print_string.c`, that follows Picolibc's `vfprintf_{int,str,char}.c`
    step by step. The primitives, their write and fill helpers and
    `__udonlibc_string_print_end` are `UDONCL_NOINLINE`, so a call site is
    a few calls and each primitive has one Udon body.
- Size: one `snprintf(buffer, n, "%d", x)` expands to an `int32` and an
  `end` call; its Host is about 1300 lines of Udon assembly (190 externs) in
  both printf variants instead of 15200 and 5900, and formatting -123456
  executes about 2300 instructions (450 externs) instead of 4250 (920) and
  4100 (860). Ten calls with different formats are about 2500 lines
  instead of 18600 and 9400, and the ten calls execute 25800 instructions
  instead of 47200 and 45500.

## Function pointers (stage 3)

Status: the compiler part is implemented (2026-11-28); `qsort`, `qsort_r`,
`bsearch` and the user streams of `<stdio.h>` followed (2026-11-29).

- Function pointers are a general Host compiler feature, for user code as
  well as the library: taking `&f`, storing it in variables, structures,
  arrays and global initializers (constant tables), passing and returning
  it, calling through it, null checks and equality comparisons.
- A function pointer is a dense integer id. 0 is `NULL`, and every function
  whose address the whole linked program takes gets a unique id from 1 to
  N in module order (`vrc.function_id`), so `==` and casts between function
  pointer types keep working.
- Pipeline: udonclc runs `vrc-specialize-host-function-pointer-arguments`
  and then `vrc-lower-host-function-pointers`
  (`lib/Conversion/LLVMToHighLevel`) on the LLVM dialect of the linked C
  Host, after `LinkHostLibraries` and `vrc-zero-poison-call-arguments` and
  before `vrc-lower-host-variadics` and the raise passes. The whole program
  is visible there, so the ids are unique. A function address becomes
  `llvm.inttoptr` of its constant id, which a global initializer holds as
  plain data (`vrc-raise-llvm-raw-memory` reads an integer cast to a
  pointer as that integer), so the raw heap image needs no new relocation
  kind and is planned as before. The OpenCL AOT runtime
  (`--host-library-llvm`) is recovered and linked on its own, so it is not
  lowered and takes no addresses; a link library emitted with
  `--emit-host-link-library` keeps its addresses until a Host links it.
- An indirect call becomes a direct call of a dispatcher of its signature
  and candidates (`__udoncl_indirect_call_<n>`, `vrc.indirect_call_dispatch`),
  whose first argument is the id (`ptrtoint` of the callee): a switch on the
  id with one direct call of each candidate. The dispatcher holds only
  direct calls, so the whole-program inliner (which inlines it into every
  call site), SCCP and constant folding (`udonhl.ptrtoint` of
  `udonhl.inttoptr` folds, so a constant id folds the switch and
  devirtualizes the call), the bank and recursion checks, the may-suspend
  propagation and the static Device resource discovery work on it
  unchanged. `__udoncl_async_resume_dispatch` (`AsyncHost.cpp`) is the
  precedent. Calling an id that is not a candidate, including 0, is
  undefined behavior: the switch default is `llvm.unreachable`, which
  `vrc-fold-unreachable-branches` folds into the last case, so the last
  candidate costs no comparison.
- Candidates: a candidate has exactly the signature of the call (opaque
  pointers make the classes coarse: `i32(ptr, ptr)` for every comparator).
  A flow-insensitive, interprocedural analysis of the whole program
  (`FunctionPointerFlow.cpp`) narrows each call to the address-taken
  functions that can reach its callee: through selects, block arguments,
  the arguments and results of direct calls and of the candidates of
  indirect calls, pointer loads and stores, `memcpy` and `memmove`, and
  global initializers.
  - Memory is a set of locations with the functions stored there. Two
    different objects (globals or allocas) never alias, and a dynamic
    index makes any offset of its object, so two constant tables keep
    their own candidates.
  - Accesses through pointers of unknown origin are told apart by Clang's
    struct-path TBAA tags: the base structure of the access with its
    offset, and the structures nested at that offset. Two accesses with
    such tags alias only when they share one of these (structure, offset)
    pairs; an access without a structure (a scalar tag,
    `-fno-strict-aliasing`, `memcpy`) may be any field. This is the strict
    aliasing that Clang's own TBAA metadata states. A global initializer
    entry has the fields of the type descriptor of its identified
    `struct.<tag>`, or else of every type descriptor with the layout of its
    structure (Clang initializes a global with a literal structure that
    spells out the padding). So the `get` and `flush` pointers of a `FILE`
    (one signature) have separate candidates, and a `get` that flushes
    another stream is not a recursion.
  - By the same strict aliasing, a pointer loaded or stored with the TBAA
    type of a data pointer holds no function: Clang gives a C function
    pointer the type `any pointer` and a data pointer its own type below
    it (`p1 <pointee>`). Such accesses are not followed. The free list of
    nano-malloc moves its pointers, some of them aligned addresses cast
    from integers, through such accesses without a structure path; read as
    function pointers they mixed up the `get` and `flush` of a `FILE` from
    `fdevopen`.
  - An alloca whose address does not escape (only loads, stores to it,
    GEPs and memory intrinsics such as `va_start`, `va_copy`, `memcpy` and
    the lifetime markers use it) is reached only through its own address,
    so it aliases no access through a pointer of unknown origin. `fprintf`
    loads its `va_list` from such an alloca with a scalar `any pointer`
    access and `vfprintf` stores it into another; without this rule they
    read and published every function stored through an unknown pointer,
    which mixed up the `get` and `flush` of a user stream.
  - A callee with an origin the analysis does not follow (an integer cast
    to a pointer, the result of a declared function, an aggregate, a
    `va_arg`) may be every address-taken function of the signature.
    Function pointers copied by non-pointer accesses (bytes or integers)
    are not followed: one moved that way into an object of another
    structure type is not a candidate there.
  - A call left with one candidate is a direct call; one left with none (a
    callee that is only ever null, such as an unset `put`) is undefined
    behavior and is removed, a result being zero.
- An indirect call that one of its candidates calls back, directly or
  through other calls, is rejected (the Host has no recursion) with the
  cycle, without the dispatchers: "an indirect call makes the Host call
  graph recursive: start -> back -> middle -> start; the Host does not
  support recursion".
- Optimizations: an indirect call of a known constant callee is a direct
  call. `vrc-specialize-host-function-pointer-arguments` clones a
  `UDONCL_NOINLINE` function for each list of function addresses that a
  call passes it as arguments: the internal clone `<callee>__<function>`
  takes the other arguments and uses the address in place of the parameter,
  calls with the same addresses share it, and its own calls are
  specialized in turn. `sort(a, n, compare)` then has one body per
  comparator, each with a direct, inlined compare and no id at all. Only
  `UDONCL_NOINLINE` callees are specialized; every other function is
  inlined into its callers, where SCCP folds the dispatch of a constant.
- Rejected with a diagnostic:
  - taking the address of a function that may suspend, directly or through
    its callees (`vrc-lower-host-to-async`: "cannot take the address of
    may-suspend Host function 'f'"), since its dispatcher would make every
    indirect call of the signature a suspension;
  - an export whose pointer parameter is called or that returns the address
    of a function, while the annotations are read ("UDONCL_EXPORT parameter
    f of first is a function pointer, which a U# caller cannot pass"): U#
    has no function values;
  - an indirect call of a variadic function, and a call of a function
    through its own address with another signature.
- No recursion support is added.
- Cost, measured with the interpreter of `tests/build/udon_uasm.py`: a
  direct, inlined `twice(b)` executes 8 Udon instructions (1 extern).
  `table[a & 1](b)` over a constant table of two functions executes 41 to
  42 (7 externs): about 20 load the id from the raw heap (4 externs) and
  about 11 are the switch (one `SystemInt32.__op_Equality`, a
  `JUMP_IF_FALSE` and jumps); each further candidate tested adds about 6
  instructions and one comparison. A devirtualized call (a constant, a
  single candidate or a specialized `UDONCL_NOINLINE` function) costs
  nothing over the direct call: `apply(twice, b)` of a `UDONCL_NOINLINE`
  `apply` executes 22 instructions (the Udon call and return), the same
  call with an id from a table of four 62 to 74.

## Stages

1. Without varargs or indirect calls: `string.h`, `ctype.h`, `stdlib.h` number
   conversion and `rand`, `errno`, the `float` subset of `math.h`, and
   the byte I/O of `stdio.h` (`putchar`, `puts`, `fputs`, `fwrite`, `fgetc`,
   `fgets`, `fread`, ...). stdio goes through link-time hooks
   `udonlibc_write`/`udonlibc_read` (and the optional `udonlibc_flush`).
   The bundled backends are a buffer backend that U# drains and fills
   (`UdonLibC::stdio_buffer`) and a `Debug.Log` backend
   (`UdonLibC::stdio_debuglog`); a user may define the hooks instead. Last, `malloc`/`free`/`calloc`/`realloc` use
   nano-malloc over a static arena of `UDONLIBC_HEAP_BYTES` (default 64 KiB,
   `UdonLibC::heap`). Exhaustion returns `NULL` with `errno = ENOMEM`.
2. Varargs in the compiler (`vrc-lower-host-variadics`), then the `printf`
   family and the expansion of its constant formats (see above).
3. Indirect calls lowered to a switch over function ids (see "Function
   pointers" above), then `qsort`, `qsort_r` and `bsearch` (with the
   `llvm.scmp`/`llvm.ucmp` expansion of their comparators) and Picolibc's
   user streams (`FDEV_SETUP_STREAM`, `fdevopen`, `fclose`), with two
   refinements of the function pointer analysis. Done 2026-11-29.

`double` is not supported: Host has no f64 storage, so only `float` math
functions are declared.

## Tests

Every pass and function gets a failing test first: lit/FileCheck for passes,
native tests plus an Udon compile check through the CMake package path for
library functions.

- No Udon VM or Host IR interpreter runs general Host C (the ONNX Host
  interpreter of the boundary tests covers only the generated ONNX
  dispatchers), so `udonlibc-native` checks the behavior of the library code
  natively: the same Picolibc and UdonLibC C sources, headers and
  configuration (`UdonLibCSources.cmake`), compiled for the build machine by the pinned
  Clang without system headers. `tests/infrastructure/runtime/udonlibc_rename.h` renames
  every library symbol to `udonlibc_<name>` with assembler labels, which
  also hold where Picolibc `#undef`s a name, so the native C library of the
  test driver is not replaced. Native `long` and `size_t` differ from the
  SPIR Host (64-bit `long` and 32-bit `size_t`); the `string.h` code does
  not depend on them, and the `long` checks of `stdlib.h` use values and
  `<limits.h>` bounds that hold for both widths, while `long long` covers
  the 64-bit code. The `div_t`-returning functions are renamed with
  `#pragma redefine_extname`, because their types exist only after
  `<stdlib.h>`. The C `math.h` functions are compared bit for bit with the
  native C library, which the test names with assembler labels
  (`native_truncf` is `truncf`); the extern stubs have no native
  counterpart. The `stdio.h` functions are renamed with
  `#pragma redefine_extname`, because the Picolibc `strto*` sources include
  Picolibc's tinystdio `<stdio.h>`, whose `FILE` differs. The stdio test
  defines `udonlibc_write`, `udonlibc_read` and `udonlibc_flush` itself:
  they record the output of each stream and the flushed streams, can accept
  fewer bytes or fail, and read a scripted input. The stdio buffer backend
  defines the hooks too, so its test (with `UDONLIBC_STDIO_BUFFER_BYTES=8`)
  is a second executable, `udonlibc-native-stdio-buffer`, that links the
  backend instead and uses the default `udonlibc_flush`. The `Debug.Log`
  backend is a third executable, `udonlibc-native-stdio-debuglog`, with
  `UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES=8`; its test defines
  `udonStringFromUtf16` and `udonDebugLog*`, which `<udoncl/debug.h>` only
  declares natively, to record each message with its UTF-16 code units,
  and checks line splitting, `fflush`, two-, three- and four-byte
  sequences (also across pieces) and U+FFFD for invalid and cut-off
  sequences. The
  malloc test runs nano-malloc over `host/heap.c` with
  `UDONLIBC_HEAP_BYTES=4096`: block reuse, `calloc` zeroing and overflow,
  `realloc` growing, shrinking, `NULL` and 0, and exhaustion of the arena
  with `ENOMEM`, then merging of the freed blocks. Its checks depend only
  on the arena size, because the native chunk header and alignment differ
  from the SPIR Host. The sort test (`tests/infrastructure/runtime/udonlibc_sort.c`)
  compares `qsort`, the GNU `qsort_r` and `__bsd_qsort_r` with an
  insertion sort under the same comparator: random, sorted, reversed,
  constant and few-valued arrays of every count from 0 to 64 and of 1000
  and 5000 elements, with elements of 1, 2, 3, 4, 8 and 12 bytes on an
  aligned and an unaligned base, and records ordered by a key only; it
  checks `bsearch` too. The stdio test also runs user streams
  (`FDEV_SETUP_STREAM` and `fdevopen`/`fclose`): every output and input
  function, failing `put`, `get` and `flush`, the sticky `_FDEV_EOF`,
  streams open only for reading or writing, a null `flush`, and standard
  streams untouched by `fflush(NULL)`.
- The `printf` family natively (`tests/infrastructure/runtime/udonlibc_printf.c`,
  `udonlibc_printf_int.c` and the stream checks of `udonlibc_stdio.c`):
  integers of every length, flags, width, precision, `*`, `%s %c %p %%`,
  positional arguments, `%f %e %g %a` of float values (zeros, subnormals,
  extremes, infinities, NaNs), truncation and the result, `printf` and
  `fprintf` through the hooks with failed and short writes and `stdin`,
  and the integer variant. Native `long` may be 32-bit, so the 64-bit
  checks use `long long`.
- `udonlibc-native` also compares the output primitives of the
  constant-format expansion (`tests/infrastructure/runtime/udonlibc_print.c`) with
  `snprintf` for every flag set, width and precision (including negative
  `*` values) of every integer conversion, `%c` and `%s` at several buffer
  sizes, sequences of primitives that are cut at every byte, and the stream
  primitives with `fprintf` through the hooks of `udonlibc_stdio.c`,
  including a write that fails at every byte.
- `udonlibc-printf` compiles Host C with the UdonLibC headers and link
  libraries through the real pipeline, on the generic path
  (`--no-host-printf-expansion`) and runs its Udon assembly with the
  interpreter of `tests/build/udon_uasm.py`: the same expected strings for
  every kind of argument (including positional ones that skip `long long`
  and `double` slots), `snprintf` bounds, a second Host with its own
  `udonlibc_write` for `printf`, `fprintf`, `vprintf` and `vfprintf`, and
  the integer variant, which links no float engine.
- `udonlibc-printf-expand` compiles each Host twice, with the
  constant-format expansion and on the generic path, runs both with the
  interpreter of `tests/build/udon_uasm.py` and compares every result and
  every byte: snprintf and sprintf calls of every covered conversion, flag,
  width, precision and length modifier at four buffer sizes, in both printf
  variants; printf and fprintf on stdout and stderr with a hook that fails
  at every byte, next to a float call that stays generic; and a link
  library emitted with `--emit-host-link-library` that calls snprintf. The
  expanded string Host links no engine and has no va stack, and one
  expanded snprintf call is less than half the size of the generic one.
- `host-function-pointers` compiles Host C that keeps function pointers
  in a constant table, a structure initializer, a structure filled through
  a pointer, a global restored by a structure copy and locals, passes them
  to helpers, selects them, compares them with each other and with NULL
  and calls them; streams like Picolibc's `FILE` whose `get` calls the
  `flush` of another stream; and a `UDONCL_NOINLINE` sort called with
  constant comparators and with one chosen at run time. It runs every
  export with the interpreter of `tests/build/udon_uasm.py` and compares
  the results with the same C compiled natively by the pinned Clang. The
  sort with constant comparators has one clone per comparator and no
  function id left (`host.async-runtime.mlir`), and the one with a run-time
  comparator keeps its dispatched body. The lit tests of the passes cover
  the ids, the dispatchers, the narrowing (constants through calls,
  selects and block arguments, two tables, the TBAA fields of structures
  and of literal structure initializers, data-pointer TBAA accesses that
  carry no function, private allocas), the specialization and the
  diagnostics; those of `vrc-expand-scalar-intrinsics` cover `llvm.scmp`
  and `llvm.ucmp` of several operand and result widths.
- `udonlibc-sort` compiles Hosts that link the UdonLibC link libraries and
  runs them with the interpreter of `tests/build/udon_uasm.py`, comparing
  the elements with Python's sort under the same order: `qsort`, the BSD
  `qsort_r` and `bsearch` with constant comparators of 1- to 12-byte
  elements (Clang folds their comparisons into `llvm.scmp` and `llvm.ucmp`
  of i8 to i64), whose Host has one clone per call
  (`<function>__<comparator>`) and no dispatcher; `qsort` and `bsearch`
  with a comparator picked from a table at run time, which keep one
  dispatched body each; and the GNU `qsort_r`. It prints the cost of
  sorting 64 ints with both kinds (see "`stdlib.h` sorting and
  searching").
- `udonlibc-streams` runs user streams in Udon the same way, with the
  constant-format expansion on, next to standard streams over the Host's
  hooks: `fputc`, `fputs`, `fwrite`, `fgetc`, `fgets`, `feof` and `fflush`
  on a `FDEV_SETUP_STREAM` stream whose `get` flushes `stdout`, with
  expanded `printf` and `fprintf(stderr)` and no `vfprintf` linked;
  `fprintf` and `vfprintf` to a user stream on the generic path; and a
  stream from `fdevopen` over UdonLibC's arena, written, read and closed
  with `fclose`.
- `udonlibc-cmake-package` installs UdonCL, builds a Unity library whose Host
  links `UdonLibC::libc` through the installed package (with
  `target_link_libraries` and as an aggregate), checks its exports, that
  exactly the called library functions were linked, that the `math.h` stubs
  call the expected `UnityEngineMathf` externs, and that a Host library
  without `UdonLibC::libc` does not find the UdonLibC headers. A Host that
  uses `stdio.h` with its own hooks links only the stdio functions it calls
  (and the default `udonlibc_flush` for its `fflush`); one without a provider of the hooks fails with "requires a definition:
  udonlibc_write". A Host that links `UdonLibC::stdio_buffer` with a
  capacity of 1024 has the backend's exports next to its own and calls the
  `SystemInt32Array` externs; one that also defines the hooks fails to
  link. A Host that links `UdonLibC::stdio_debuglog` with lines of 128
  bytes and calls `puts`, `fputs(stderr)`, `putchar` and `fflush` builds a
  `SystemCharArray` and a `SystemString` and calls
  `UnityEngineDebug.__Log__SystemObject__SystemVoid` and `__LogError__`;
  one that links both backends fails to link. A Host that calls `snprintf`
  with a format picked at run time links the string copy of `vfprintf` and
  the float engines and no hook; the same Host with `UdonLibC::printf_int`
  links `__i_snprintf` and the integer variant instead. Its call with the
  constant format `"%d"` links only `__udonlibc_string_print_int32` and
  `__udonlibc_string_print_end` of the output primitives. A Host that calls `malloc`, `free`, `calloc` and `realloc` and
  links `UdonLibC::heap` links them and `sbrk` and has an arena of
  `UDONLIBC_HEAP_BYTES` (4096) bytes; the same Host with the default arena
  has exactly 65536 - 4096 bytes more raw heap. Without `UdonLibC::heap`
  it fails with "requires a definition: sbrk". The Hosts that link only
  `UdonLibC::libc` have neither `malloc`, `free` nor `sbrk`, and no arena
  in their raw heap.
- `udonhostutils-native` compiles the UdonHostUtils sources natively with
  the pinned Clang (freestanding, without system headers) and runs their
  behavior tests (`tests/infrastructure/runtime/udonhostutils_<module>.c`): every UTF-8
  length, the maximum code point, overlong forms, encoded surrogates,
  truncated sequences, unpaired surrogates, empty input and destinations
  that are too small, the bridges on the native `udon_int32_array_t` and
  `udon_string_t` structures with clamped offsets and counts, and the
  sorts against `qsort` on random arrays (negative, extreme and duplicate
  values; `-0.0` and `+0.0`, infinities, subnormals and NaNs of either sign;
  counts 0, 1 and negative; a range inside an array).
- `udonhostutils-cmake-package` installs UdonCL, builds a Unity library
  whose Host links `UdonHostUtils::utils` through the installed package,
  checks its exports and that exactly the called helpers were linked, and
  that a Host library without `UdonHostUtils::utils` does not find
  `<udonhost/utf.h>`. A Host whose exports take an `int[]` and a `string`
  calls the `SystemInt32Array` and `SystemString` externs through the
  bridges. A Host that calls `udonSortInt32`, and one that calls
  `udonSortFloat`, call the `SystemArray.__Sort__SystemArray_SystemInt32_`
  `SystemInt32__SystemVoid` extern once with `__vrc_raw_heap`; the sorts
  they do not call, and in the other Hosts both sorts and the extern, are
  absent.
