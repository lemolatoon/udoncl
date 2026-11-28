// The standard streams and their end-of-file and error indicators.
#include "stdio_private.h"

// stdin is open for reading, stdout and stderr for writing. The streams are
// reached only through __udonlibc_stream, so a Host never declares this
// array: udonclc links a Host declaration of a library global only if both
// have the same type, and the Host's FILE is incomplete.
static FILE streams[3] = {
    {.flags = UDONLIBC_FILE_READ, .sink = UDONLIBC_SINK_STREAM, .fd = 0},
    {.flags = UDONLIBC_FILE_WRITE, .sink = UDONLIBC_SINK_STREAM, .fd = 1},
    {.flags = UDONLIBC_FILE_WRITE, .sink = UDONLIBC_SINK_STREAM, .fd = 2},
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
  if (udonlibc_flush(stream->fd) < 0) {
    stream->flags |= UDONLIBC_FILE_ERROR;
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
