// The output primitives of the constant-format printf expansion.
//
// udonclc expands a printf, fprintf(stdout), fprintf(stderr), snprintf or
// sprintf call whose format is a constant string at compile time
// (vrc-expand-constant-format-printf) into a sequence of calls of these
// primitives, one per literal text run or conversion, so the call needs
// neither the vfprintf engine nor the va stack. Every other call keeps the
// generic path. The names are reserved and the signatures and flags below
// are the contract with that pass; every primitive produces exactly the
// bytes, the count and the error indicator that Picolibc's vfprintf
// produces for the same conversion.
//
// Each primitive takes `count`, the bytes the call has produced so far, and
// returns it plus the bytes of its own output, so the expansion threads one
// value from the first primitive (0) to the result of the call:
//
// - __udonlibc_print_*: a FILE (stdout or stderr) through __udonlibc_write
//   and the stdio hooks. A failed write sets the error indicator and returns
//   -1, as vfprintf does, and a primitive given a negative count writes
//   nothing and returns it, so the output ends at the first failure.
// - __udonlibc_string_print_*: the buffer `s` of `n` bytes of snprintf (n is
//   SIZE_MAX for sprintf). The output is stateless: byte i of the whole
//   output is stored at s[i] when i + 1 < n, so the first n - 1 bytes are
//   kept and the last byte is left for the terminator, which
//   __udonlibc_string_print_end stores after the last primitive. No stdio
//   hook is referenced.
//
// A width below 0 is the `-` flag with its magnitude and a precision below
// 0 is no precision, as for `*` arguments; a conversion without a width
// passes 0 and one without a precision passes -1.
#ifndef UDONLIBC_PRINT_H
#define UDONLIBC_PRINT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <udoncl/export.h>

// The flags of a conversion: the printf flags, then the conversion itself.
#define UDONLIBC_PRINT_LEFT 0x01  // '-'
#define UDONLIBC_PRINT_PLUS 0x02  // '+'
#define UDONLIBC_PRINT_SPACE 0x04 // ' '
#define UDONLIBC_PRINT_ALT 0x08   // '#'
#define UDONLIBC_PRINT_ZERO 0x10  // '0'
// d and i: the value is signed (otherwise unsigned).
#define UDONLIBC_PRINT_SIGNED 0x20
// X: upper-case hexadecimal digits and prefix.
#define UDONLIBC_PRINT_UPPER 0x40
// The base of an integer conversion (8, 10 or 16) is flags >> 8. The
// primitives drop the flags that Picolibc ignores for a conversion: '#' of
// d, i and u, and '+' and ' ' of o, u, x and X. %p is the unsigned
// UDONLIBC_PRINT_ALT conversion in base 16 of the 32-bit address.
#define UDONLIBC_PRINT_BASE_SHIFT 8

// Literal text: the `length` bytes at `text`.
UDONCL_NOINLINE int __udonlibc_print_text(FILE *stream, int count,
                                          const char *text, int length);
// %c: the byte (unsigned char)c, padded to `width`.
UDONCL_NOINLINE int __udonlibc_print_char(FILE *stream, int count, int c,
                                          int width, int flags);
// %s: at most `precision` bytes of `s` ("(null)" for a null pointer),
// padded to `width`.
UDONCL_NOINLINE int __udonlibc_print_string(FILE *stream, int count,
                                            const char *s, int width,
                                            int precision, int flags);
// %d %i %u %o %x %X %p of a value of at most 32 bits (int32_t when
// UDONLIBC_PRINT_SIGNED).
UDONCL_NOINLINE int __udonlibc_print_int32(FILE *stream, int count,
                                           uint32_t value, int width,
                                           int precision, int flags);
// The same conversions of a 64-bit value (l, ll, j).
UDONCL_NOINLINE int __udonlibc_print_int64(FILE *stream, int count,
                                           uint64_t value, int width,
                                           int precision, int flags);

UDONCL_NOINLINE int __udonlibc_string_print_text(char *s, size_t n, int count,
                                                 const char *text, int length);
UDONCL_NOINLINE int __udonlibc_string_print_char(char *s, size_t n, int count,
                                                 int c, int width, int flags);
UDONCL_NOINLINE int __udonlibc_string_print_string(char *s, size_t n, int count,
                                                   const char *v, int width,
                                                   int precision, int flags);
UDONCL_NOINLINE int __udonlibc_string_print_int32(char *s, size_t n, int count,
                                                  uint32_t value, int width,
                                                  int precision, int flags);
UDONCL_NOINLINE int __udonlibc_string_print_int64(char *s, size_t n, int count,
                                                  uint64_t value, int width,
                                                  int precision, int flags);
// Stores the terminator after the first min(count, n - 1) bytes, unless n is
// 0, and returns count: the result of snprintf and sprintf.
UDONCL_NOINLINE int __udonlibc_string_print_end(char *s, size_t n, int count);

#endif
