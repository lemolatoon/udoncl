// The standard streams and their end-of-file and error indicators.
#include "stdio_private.h"

// stdin is open for reading, stdout and stderr for writing. The streams are
// reached only through __udonlibc_stream, so a Host never declares this
// array, and the constant-format printf expansion recognizes stdout and
// stderr as its calls.
static FILE streams[3] = {
    {.flags = UDONLIBC_FILE_READ, .__sink = UDONLIBC_SINK_STREAM, .__fd = 0},
    {.flags = UDONLIBC_FILE_WRITE, .__sink = UDONLIBC_SINK_STREAM, .__fd = 1},
    {.flags = UDONLIBC_FILE_WRITE, .__sink = UDONLIBC_SINK_STREAM, .__fd = 2},
};

FILE *__udonlibc_stream(int fd) { return &streams[fd]; }

int feof(FILE *stream) { return (stream->flags & UDONLIBC_FILE_EOF) != 0; }

int ferror(FILE *stream) { return (stream->flags & UDONLIBC_FILE_ERROR) != 0; }

void clearerr(FILE *stream) {
  stream->flags &= (uint8_t)~(UDONLIBC_FILE_ERROR | UDONLIBC_FILE_EOF);
}

// Flushes one output stream through udonlibc_flush. A failure sets the
// error indicator of the stream.
static int flush_stream(FILE *stream) {
  if (udonlibc_flush(stream->__fd) < 0) {
    stream->flags |= UDONLIBC_FILE_ERROR;
    return EOF;
  }
  return 0;
}

// Flushes a user stream through its flush function, if it has one. A
// negative result sets the error indicator. Out of line, so the indirect
// call of flush is in one place.
static UDONCL_NOINLINE int flush_functions(FILE *stream) {
  if (stream->flush && stream->flush(stream) < 0) {
    stream->flags |= UDONLIBC_FILE_ERROR;
    return EOF;
  }
  return 0;
}

// UdonLibC buffers nothing: every write reaches udonlibc_write or the put of
// a user stream before it returns. fflush asks the backend, or the flush of
// a user stream, to flush what it buffers; a null stream flushes stdout and
// stderr.
int fflush(FILE *stream) {
  if (stream)
    return stream->__sink == UDONLIBC_SINK_FUNCTIONS ? flush_functions(stream)
                                                     : flush_stream(stream);
  int status = flush_stream(stdout);
  return flush_stream(stderr) < 0 ? EOF : status;
}
