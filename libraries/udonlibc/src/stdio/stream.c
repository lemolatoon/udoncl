// The standard streams and their end-of-file and error indicators.
#include "stdio_private.h"

unsigned char __udonlibc_streams[3];

int feof(FILE *stream) {
  return (UDONLIBC_STREAM_FLAGS(stream) & UDONLIBC_STREAM_EOF) != 0;
}

int ferror(FILE *stream) {
  return (UDONLIBC_STREAM_FLAGS(stream) & UDONLIBC_STREAM_ERROR) != 0;
}

void clearerr(FILE *stream) { UDONLIBC_STREAM_FLAGS(stream) = 0; }

// Output is not buffered: every write reaches udonlibc_write before it
// returns, so there is nothing to flush.
int fflush(FILE *stream) {
  (void)stream;
  return 0;
}
