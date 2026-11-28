// Output over the sinks of stdio_private.h. Nothing is buffered.
#include <string.h>

#include "stdio_private.h"

// A user stream: put writes each byte, and a failed or null put sets the
// error indicator. A stream not open for writing writes nothing. Out of
// line, so the indirect call of put is in one place.
static UDONCL_NOINLINE size_t write_functions(FILE *stream,
                                              const unsigned char *data,
                                              size_t n) {
  if (!(stream->flags & UDONLIBC_FILE_WRITE))
    return 0;
  size_t done = 0;
  for (; done < n; ++done) {
    if (!stream->put || stream->put((char)data[done], stream) < 0) {
      stream->flags |= UDONLIBC_FILE_ERROR;
      break;
    }
  }
  return done;
}

size_t __udonlibc_write(FILE *stream, const void *bytes, size_t n) {
  const unsigned char *data = bytes;
  if (stream->__sink == UDONLIBC_SINK_STRING) {
    size_t stored = n < stream->__space ? n : stream->__space;
    memcpy(stream->__pos, data, stored);
    stream->__pos += stored;
    stream->__space -= stored;
    return n;
  }
  if (stream->__sink == UDONLIBC_SINK_FUNCTIONS)
    return write_functions(stream, data, n);
  size_t done = 0;
  while (done < n) {
    int count = udonlibc_write(stream->__fd, data + done, n - done);
    if (count <= 0) {
      stream->flags |= UDONLIBC_FILE_ERROR;
      break;
    }
    done += (size_t)count;
  }
  return done;
}

int __udonlibc_put_string(char c, FILE *stream) {
  if (stream->__space) {
    *stream->__pos++ = c;
    --stream->__space;
  }
  return (unsigned char)c;
}

int __udonlibc_put(char c, FILE *stream) {
  if (stream->__sink == UDONLIBC_SINK_STRING)
    return __udonlibc_put_string(c, stream);
  unsigned char byte = (unsigned char)c;
  return __udonlibc_write(stream, &byte, 1) == 1 ? byte : EOF;
}

int fputc(int c, FILE *stream) { return __udonlibc_put((char)c, stream); }

int putc(int c, FILE *stream) { return fputc(c, stream); }

int putchar(int c) { return fputc(c, stdout); }

int fputs(const char *s, FILE *stream) {
  size_t n = strlen(s);
  return __udonlibc_write(stream, s, n) == n ? 0 : EOF;
}

int puts(const char *s) {
  if (fputs(s, stdout) == EOF)
    return EOF;
  return fputc('\n', stdout) == EOF ? EOF : 0;
}

size_t fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream) {
  if (size == 0 || nmemb == 0)
    return 0;
  size_t n = size * nmemb;
  if (n / size != nmemb) {
    stream->flags |= UDONLIBC_FILE_ERROR;
    return 0;
  }
  return __udonlibc_write(stream, ptr, n) / size;
}
