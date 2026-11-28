/*
 * Picolibc configuration of UdonLibC.
 *
 * Picolibc generates this header from picolibc.h.in when it is configured
 * (third_party/picolibc/picolibc.h.in, Picolibc 1.8.12). UdonLibC builds the
 * vendored sources without Picolibc's build system, so the configuration is
 * written here by hand for the Udon Host: a 32-bit little-endian SPIR target
 * (spir-unknown-unknown, ILP32) compiled with -nostdlibinc, with a single
 * Udon thread, no thread-local storage, no floating-point environment, the C
 * locale only and no startup code.
 *
 * Every option of picolibc.h.in that is not defined below is off on
 * purpose:
 *
 * - __THREAD_LOCAL_STORAGE, __THREAD_LOCAL_STORAGE_API, the stack guard and
 *   __PICOLIBC_ERRNO_FUNCTION: Udon has one thread, so errno is a plain
 *   global (__GLOBAL_ERRNO).
 * - __MB_CAPABLE and the __MB_EXTENDED_CHARSETS_* options: only the "C"
 *   locale with single-byte ASCII characters.
 * - __HAVE_FCNTL, POSIX_CONSOLE, __SEMIHOST, __PICOCRT_*, __INIT_FINI_*:
 *   there is no operating system and no Picolibc startup code. stdio goes
 *   through the udonlibc_write/udonlibc_read hooks.
 * - __HAVE_COMPLEX: Host C has no _Complex support.
 * - __HAVE_CC_INHIBIT_LOOP_TO_LIBCALL: Clang has no GCC
 *   -fno-tree-loop-distribute-patterns; UdonLibC is compiled with
 *   -ffreestanding -fno-builtin instead, so memcpy and memset loops are not
 *   turned into calls of themselves.
 * - __IEEE_LIBM and __MATH_ERRNO: Picolibc's libm is not used. UdonLibC
 *   has its own float-only math.h (Udon extern stubs and C functions that
 *   do not set errno).
 */
#pragma once

/* One Udon thread: errno is a global variable and stdio needs no locks. */
#define __GLOBAL_ERRNO 1
#define __SINGLE_THREAD 1

/*
 * Udon executes every instruction at the same cost, so the byte loops of the
 * string functions are preferred over word-at-a-time code, which would also
 * reinterpret byte buffers as unsigned long.
 */
#define __PREFER_SIZE_OVER_SPEED 1

/*
 * <ctype.h> classifies ASCII with comparisons instead of the _ctype_ table,
 * as for the C locale without extended character sets.
 */
#define _PICOLIBC_CTYPE_SMALL 1

/* Picolibc's own small stdio (tinystdio). */
#define __TINY_STDIO 1
#define __IO_DEFAULT 'd'
/*
 * The C99 length modifiers (%jd, %zu, %td) also in the integer printf
 * variant (UdonLibC::printf_int), as in Picolibc's default configuration
 * (io-c99-formats); the double variant has them anyway. Its positional
 * arguments (__IO_POS_ARGS) stay off, so it stays small.
 */
#define __IO_C99_FORMATS 1

/* malloc is nano-malloc over a static arena. */
#define __NANO_MALLOC 1

/*
 * long double is double on the SPIR Host. machine/ieeefp.h would derive
 * _LDBL_EQ_DBL from the predefined macros, but UdonLibC predefines
 * __IEEE_LITTLE_ENDIAN, which skips the whole header; the printf engine's
 * math_config.h needs it to name the double functions.
 */
#if __LDBL_MANT_DIG__ == __DBL_MANT_DIG__ &&                                   \
    __LDBL_MIN_EXP__ == __DBL_MIN_EXP__ && __LDBL_MAX_EXP__ == __DBL_MAX_EXP__
#define _LDBL_EQ_DBL
#endif

/* No old (pre-picolibc) float and double math code. */
#define __OBSOLETE_MATH_FLOAT 0
#define __OBSOLETE_MATH_DOUBLE 0

/*
 * The newlib release Picolibc 1.8.12 derives from (NEWLIB_VERSION in its
 * meson.build and CMakeLists.txt). __NEWLIB_VERSION__ is not in
 * picolibc.h.in, but the meson build of the release defines it too.
 */
#define _NEWLIB_VERSION "4.3.0"
#define __NEWLIB_VERSION__ "4.3.0"
#define __NEWLIB__ 4
#define __NEWLIB_MINOR__ 3
#define __NEWLIB_PATCHLEVEL__ 0

/* The vendored Picolibc release (third_party/picolibc/SOURCE.json). */
#define _PICOLIBC__ 1
#define _PICOLIBC_MINOR__ 8
#define _PICOLIBC_VERSION "1.8.12"
#define __PICOLIBC__ 1
#define __PICOLIBC_MINOR__ 8
#define __PICOLIBC_PATCHLEVEL__ 12
#define __PICOLIBC_VERSION__ "1.8.12"
