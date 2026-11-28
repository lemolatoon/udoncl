// Output over the sinks of stdio_private.h. Nothing is buffered.
#include <string.h>

#include "stdio_private.h"

size_t __udonlibc_write(FILE *stream, const void *bytes, size_t n) {
  const unsigned char *data = bytes;
  if (stream->sink == UDONLIBC_SINK_STRING) {
    size_t stored = n < stream->space ? n : stream->space;
    memcpy(stream->pos, data, stored);
    stream->pos += stored;
    stream->space -= stored;
    return n;
  }
  size_t done = 0;
  while (done < n) {
    int count = udonlibc_write(stream->fd, data + done, n - done);
    if (count <= 0) {
      stream->flags |= UDONLIBC_FILE_ERROR;
      break;
    }
    done += (size_t)count;
  }
  return done;
}

int __udonlibc_put_string(char c, FILE *stream) {
  if (stream->space) {
    *stream->pos++ = c;
    --stream->space;
  }
  return (unsigned char)c;
}

int __udonlibc_put(char c, FILE *stream) {
  if (stream->sink == UDONLIBC_SINK_STRING)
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
