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

// Flushes one output stream through udonlibc_flush. A failure sets the
// error indicator of the stream.
static int flush_stream(FILE *stream) {
  if (udonlibc_flush(UDONLIBC_STREAM_FD(stream)) < 0) {
    UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_ERROR;
    return EOF;
  }
  return 0;
}

// UdonLibC buffers nothing: every write reaches udonlibc_write before it
// returns. fflush asks the backend to flush what it buffers; a null stream
// flushes stdout and stderr.
int fflush(FILE *stream) {
  if (stream)
    return flush_stream(stream);
  int status = flush_stream(stdout);
  return flush_stream(stderr) < 0 ? EOF : status;
}
