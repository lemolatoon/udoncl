# What UdonLibC compiles: the vendored Picolibc sources (third_party/picolibc),
# the UdonLibC C sources, the Udon extern stubs and the configuration they are
# compiled with. libraries/udonlibc builds them into the Host link libraries;
# the native UdonLibC tests compile the same C sources with the same
# configuration.

# Picolibc sources, relative to third_party/picolibc.
set(UDONLIBC_PICOLIBC_SOURCES
  # <ctype.h>: ASCII classification in the C locale (_PICOLIBC_CTYPE_SMALL).
  # The header also defines them as extern inline functions, so Host calls
  # are inlined; the library definitions serve calls that are not.
  libc/ctype/isalnum.c
  libc/ctype/isalpha.c
  libc/ctype/isblank.c
  libc/ctype/iscntrl.c
  libc/ctype/isdigit.c
  libc/ctype/isgraph.c
  libc/ctype/islower.c
  libc/ctype/isprint.c
  libc/ctype/ispunct.c
  libc/ctype/isspace.c
  libc/ctype/isupper.c
  libc/ctype/isxdigit.c
  libc/ctype/tolower.c
  libc/ctype/toupper.c
  # <errno.h>: a global errno (__GLOBAL_ERRNO).
  libc/errno/errno.c
  # <stdlib.h> integer functions. `long` is 64-bit on the Host.
  libc/stdlib/abs.c
  libc/stdlib/labs.c
  libc/stdlib/llabs.c
  libc/stdlib/div.c
  libc/stdlib/ldiv.c
  libc/stdlib/lldiv.c
  libc/stdlib/atoi.c
  libc/stdlib/atol.c
  libc/stdlib/atoll.c
  libc/stdio/strtol.c
  libc/stdio/strtoul.c
  libc/stdio/strtoll.c
  libc/stdio/strtoull.c
  # rand is random, a 64-bit linear congruential generator; rand_r is the
  # 31-bit minimal standard generator.
  libc/stdlib/rand.c
  libc/stdlib/srand.c
  libc/stdlib/random.c
  libc/stdlib/srandom.c
  libc/stdlib/rand_r.c
  # The float engines of the printf family (src/stdio/picolibc_vfprintf.c):
  # the non-exact decimal engine of %e %f %g and the %a engine, which use
  # integer arithmetic only.
  libc/stdio/dtoa_engine.c
  libc/stdio/dtox_engine.c
  # <string.h>
  libc/string/memchr.c
  libc/string/memcmp.c
  libc/string/memcpy.c
  libc/string/memmove.c
  libc/string/memset.c
  libc/string/strcat.c
  libc/string/strchr.c
  libc/string/strcmp.c
  libc/string/strcpy.c
  libc/string/strcspn.c
  libc/string/strlen.c
  libc/string/strncat.c
  libc/string/strncmp.c
  libc/string/strncpy.c
  libc/string/strnlen.c
  libc/string/strpbrk.c
  libc/string/strrchr.c
  libc/string/strspn.c
  libc/string/strstr.c
  libc/string/strtok_r.c)

# UdonLibC's own C sources, relative to libraries/udonlibc: the <math.h>
# functions that have no UnityEngineMathf extern and __fpclassifyf, the
# stage-1 <stdio.h> over the link-time hooks udonlibc_write, udonlibc_read and
# udonlibc_flush (whose weak default is src/stdio/flush.c),
# which a backend or the Host defines, the output primitives of the
# constant-format printf expansion (src/stdio/print.h), qsort, qsort_r and
# __bsd_qsort_r (src/stdlib/qsort.c, Picolibc's quicksort without its
# recursion), and Picolibc's nano-malloc (libc/stdlib/{malloc,free,calloc,realloc}.c), included
# unmodified by src/malloc without LLVM aliases. They are built into
# udonlibc.mlirbc with the Picolibc sources.
set(UDONLIBC_SOURCES
  src/malloc/calloc.c
  src/malloc/free.c
  src/malloc/malloc.c
  src/malloc/realloc.c
  src/math/classify.c
  src/math/exponent.c
  src/math/fmaf.c
  src/math/fmodf.c
  src/math/rounding.c
  src/math/sign.c
  src/stdio/fdevopen.c
  src/stdio/flush.c
  src/stdio/print.c
  src/stdio/print_string.c
  src/stdio/printf.c
  src/stdio/printf_int.c
  src/stdio/read.c
  src/stdio/snprintf.c
  src/stdio/stream.c
  src/stdio/write.c
  src/stdlib/qsort.c)

# UdonLibC sources, relative to libraries/udonlibc, that include Picolibc
# sources and are compiled like them (Picolibc's headers first, and the
# Picolibc include directories): the generic printf engine, Picolibc's
# tinystdio vfprintf.c unmodified, whose output is a direct call of an
# UdonLibC put function, once for every sink (vfprintf) and once for strings
# alone (snprintf, sprintf), each as the default double variant and as the
# integer variant of UdonLibC::printf_int; and Picolibc's bsearch.c
# unmodified, declared UDONCL_NOINLINE. They are built into udonlibc.mlirbc
# too.
set(UDONLIBC_PICOLIBC_WRAPPER_SOURCES
  src/stdio/picolibc_vfprintf.c
  src/stdio/picolibc_vfprintf_string.c
  src/stdio/picolibc_vfiprintf.c
  src/stdio/picolibc_vfiprintf_string.c
  src/stdlib/picolibc_bsearch.c)

# The arena of malloc (UdonLibC::heap), relative to libraries/udonlibc: sbrk
# over a static array of UDONLIBC_HEAP_BYTES bytes. It is Host C, not part
# of a link library, so every Host compiles it with its own
# UDONLIBC_HEAP_BYTES.
set(UDONLIBC_HEAP_SOURCES
  host/heap.c)

# The stdio buffer backend (UdonLibC::stdio_buffer), relative to
# libraries/udonlibc. It is Host C with UdonCL exports, so it is not built
# into a link library: it is installed as source and joins the Host unit of
# each Unity library that links it.
set(UDONLIBC_STDIO_BUFFER_SOURCES
  backends/stdio_buffer.c)

# The stdio Debug.Log backend (UdonLibC::stdio_debuglog), relative to
# libraries/udonlibc. It is Host C like the buffer backend: each Host sets
# its line length (UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES), so it joins the Host
# unit instead of a link library.
set(UDONLIBC_STDIO_DEBUGLOG_SOURCES
  backends/stdio_debuglog.c)

# Udon extern stubs written in MLIR, relative to libraries/udonlibc. Each is
# built into its own Host link library, udonlibc-<name>.mlirbc.
set(UDONLIBC_EXTERN_STUBS
  src/math/mathf.mlir)

# The public headers: the UdonLibC configuration (picolibc.h) and Picolibc's
# headers, relative to the repository root. Consumers that link
# UdonLibC::libc compile their Host C with them.
set(UDONLIBC_INCLUDE_DIRECTORIES
  libraries/udonlibc/include
  third_party/picolibc/libc/include)

# Private headers of the Picolibc sources (locale_private.h, the
# vfprintf.c and local-stdio.h that src/stdio/picolibc_vfprintf.c includes,
# and the bsearch.c of src/stdlib/picolibc_bsearch.c), relative to
# third_party/picolibc. Only the library is compiled with them.
set(UDONLIBC_PICOLIBC_PRIVATE_INCLUDE_DIRECTORIES
  libc/locale
  libc/search
  libc/stdio)

# Compile definitions of the library and its consumers. machine/ieeefp.h
# needs the float byte order before it includes picolibc.h, and the SPIR
# target does not predefine __FLOAT_WORD_ORDER__.
set(UDONLIBC_COMPILE_DEFINITIONS
  __IEEE_LITTLE_ENDIAN)
