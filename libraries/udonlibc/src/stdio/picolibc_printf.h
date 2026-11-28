// Included first by the UdonLibC sources that compile Picolibc's tinystdio
// vfprintf.c (third_party/picolibc/libc/stdio) unmodified, each with its
// own output and name (src/stdio/picolibc_*.c).
//
// - The stream's put function is the only indirect call of vfprintf, made
//   by my_putc unless my_putc is defined. Each source defines my_putc as
//   UDONLIBC_PRINTF_PUTC of a direct call of an UdonLibC put function, so
//   the put pointer of the FILE stays null.
// - When <sys/cdefs.h> defines __strong_reference, vfprintf.c makes the
//   second name of the default variant (__d_vfprintf) an LLVM alias, which
//   LinkHostLibraries does not link. Without the macro it is a function
//   that calls vfprintf.
//
// - Each source declares the engine it defines with UDONLIBC_PRINTF_ENGINE
//   before vfprintf.c, which makes it UDONCL_NOINLINE (<udoncl/export.h>):
//   a Host keeps one Udon body of the engine for all its printf calls
//   instead of inlining one at every call.
//
// These sources see Picolibc's struct __file, which is checked here against
// the layout it shares with the UdonLibC FILE.
#ifndef UDONLIBC_PICOLIBC_PRINTF_H
#define UDONLIBC_PICOLIBC_PRINTF_H

#include "local-stdio.h"

#include <udoncl/export.h>

#include "file_layout.h"

UDONLIBC_CHECK_FILE_LAYOUT(struct __file);
_Static_assert(sizeof(struct __file) == UDONLIBC_FILE_PICOLIBC_BYTES,
               "Picolibc FILE without a lock");
_Static_assert(__SRD == UDONLIBC_FILE_READ && __SWR == UDONLIBC_FILE_WRITE &&
                   __SERR == UDONLIBC_FILE_ERROR && __SEOF == UDONLIBC_FILE_EOF,
               "Picolibc FILE flags");

#undef __strong_reference

// The put functions of src/stdio/write.c.
int __udonlibc_put(char c, FILE *stream);
int __udonlibc_put_string(char c, FILE *stream);

// Declares the engine `name` that the including source defines out of line
// (UDONCL_NOINLINE), which its definition in vfprintf.c inherits.
#define UDONLIBC_PRINTF_ENGINE(name)                                           \
  UDONCL_NOINLINE int name(FILE *stream, const char *fmt, va_list ap)

// The my_putc of vfprintf over the put function `put`: it counts the byte
// and ends the conversion when the put fails.
#define UDONLIBC_PRINTF_PUTC(put, c, stream)                                   \
  do {                                                                         \
    ++stream_len;                                                              \
    if (put(c, stream) < 0)                                                    \
      goto fail;                                                               \
  } while (0)

#endif
