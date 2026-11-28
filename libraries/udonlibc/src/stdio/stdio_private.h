// The UdonLibC FILE and its sinks.
//
// A FILE is layout-compatible with Picolibc's struct __file (file_layout.h),
// so Picolibc's vfprintf reads and sets its flags, and its put, get and
// flush pointers stay null. After them, the sink selects where the bytes
// go:
// - UDONLIBC_SINK_STREAM: stdin, stdout or stderr, whose fd is passed to the
//   link-time hooks udonlibc_write, udonlibc_read and udonlibc_flush;
// - UDONLIBC_SINK_STRING: the buffer of snprintf and sprintf. Every byte is
//   accepted, and pos stores the first `space` of them.
// __udonlibc_write and __udonlibc_put write to either sink; they are the
// output primitives of every stdio and printf function.
#ifndef UDONLIBC_STDIO_PRIVATE_H
#define UDONLIBC_STDIO_PRIVATE_H

#include <stdint.h>
#include <stdio.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

#include "file_layout.h"

enum {
  UDONLIBC_SINK_STREAM = 0,
  UDONLIBC_SINK_STRING = 1,
};

struct __file {
  // Picolibc's struct __file (__ungetc_t is 16 bits). UdonLibC has no
  // ungetc and stores no function address.
  uint16_t unget;
  uint8_t flags; // UDONLIBC_FILE_READ, _WRITE, _ERROR, _EOF
  int (*put)(char, struct __file *);
  int (*get)(struct __file *);
  int (*flush)(struct __file *);
  // UdonLibC.
  int sink;     // UDONLIBC_SINK_STREAM or UDONLIBC_SINK_STRING
  int fd;       // a stream: 0 (stdin), 1 (stdout) or 2 (stderr)
  char *pos;    // a string: where the next byte is stored
  size_t space; // a string: how many more bytes are stored
};

UDONLIBC_CHECK_FILE_LAYOUT(struct __file);
_Static_assert(__builtin_offsetof(struct __file, sink) >=
                   UDONLIBC_FILE_PICOLIBC_BYTES,
               "UdonLibC fields follow the Picolibc FILE");

// Writes n bytes to the stream's sink. A stream calls udonlibc_write again
// for the rest of a partial write; a return of 0 or -1 sets the error
// indicator. A string stores what fits. Returns the bytes written.
size_t __udonlibc_write(FILE *stream, const void *bytes, size_t n);

// Writes one byte (vfprintf's output). Returns the byte as an unsigned char,
// or EOF with the error indicator set. vfprintf puts from many places, and
// each would inline both sinks and the stream hook, so it is UDONCL_NOINLINE.
UDONCL_NOINLINE int __udonlibc_put(char c, FILE *stream);

// __udonlibc_put of a string sink: stores the byte if there is space and
// returns it as an unsigned char. It references no stdio hook.
int __udonlibc_put_string(char c, FILE *stream);

// A FILE that writes to the `n` bytes at `buffer`, as snprintf does: it
// accepts every byte and stores the first n - 1 of them (none when n is 0),
// leaving room for the terminator.
#define UDONLIBC_STRING_FILE(buffer, n)                                        \
  {.flags = UDONLIBC_FILE_WRITE,                                               \
   .sink = UDONLIBC_SINK_STRING,                                               \
   .pos = (buffer),                                                            \
   .space = (n) ? (n) - 1 : 0}

// The copies of Picolibc's vfprintf that write only to a string sink:
// the default double variant (picolibc_vfprintf_string.c) and the integer
// variant of UDONLIBC_PRINTF_INT (picolibc_vfiprintf_string.c).
int __udonlibc_string_vfprintf(FILE *__restrict stream,
                               const char *__restrict format,
                               __gnuc_va_list ap);
int __udonlibc_string_i_vfprintf(FILE *__restrict stream,
                                 const char *__restrict format,
                                 __gnuc_va_list ap);
//
// UDONLIBC_PRINTF_FUNCTION(name) is the name a function of the printf family
// is defined with: __i_<name> in the integer variant, the name <stdio.h>
// gives its declaration. The definition spells it out rather than relying on
// the assembler label of the declaration, which a native test may rename.
#ifdef UDONLIBC_PRINTF_INT
#define UDONLIBC_STRING_VFPRINTF __udonlibc_string_i_vfprintf
#define UDONLIBC_PRINTF_FUNCTION(name) __i_##name
#else
#define UDONLIBC_STRING_VFPRINTF __udonlibc_string_vfprintf
#define UDONLIBC_PRINTF_FUNCTION(name) name
#endif

#endif
