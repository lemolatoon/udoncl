// The stream output primitives of print.h: __udonlibc_print_* write to a
// FILE through __udonlibc_write, so a stream reaches the stdio hooks. Like
// vfprintf, a failed write sets the error indicator and makes the result
// -1, and the primitives after it write nothing.
#include <string.h>

#include "print.h"
#include "stdio_private.h"

// `length` copies of `c`, one byte at a time like vfprintf's padding.
static int fill(FILE *stream, char c, size_t length) {
  for (; length; --length)
    if (__udonlibc_put(c, stream) == EOF)
      return 0;
  return 1;
}

#define PRINT_FUNCTION(name) __udonlibc_print_##name
#define PRINT_SINK FILE *stream
#define PRINT_SINK_ARGUMENTS stream
#define PRINT_FAILED(count) ((count) < 0)
#define PRINT_WRITE(bytes, length)                                             \
  (__udonlibc_write(stream, (bytes), (length)) == (length))
#define PRINT_FILL(c, length) fill(stream, (c), (length))
#define PRINT_FAIL() (stream->flags |= UDONLIBC_FILE_ERROR, -1)

#include "print_fields.h"
