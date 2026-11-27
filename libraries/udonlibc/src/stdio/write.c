// Output over udonlibc_write. Nothing is buffered.
#include <string.h>

#include "stdio_private.h"

// Writes n bytes, calling udonlibc_write again for the rest of a partial
// write. Returns the bytes written; fewer than n sets the error indicator.
static size_t write_bytes(FILE *stream, const unsigned char *bytes, size_t n) {
  size_t done = 0;
  while (done < n) {
    int count =
        udonlibc_write(UDONLIBC_STREAM_FD(stream), bytes + done, n - done);
    if (count <= 0) {
      UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_ERROR;
      break;
    }
    done += (size_t)count;
  }
  return done;
}

int fputc(int c, FILE *stream) {
  unsigned char byte = (unsigned char)c;
  return write_bytes(stream, &byte, 1) == 1 ? byte : EOF;
}

int putc(int c, FILE *stream) { return fputc(c, stream); }

int putchar(int c) { return fputc(c, stdout); }

int fputs(const char *s, FILE *stream) {
  size_t n = strlen(s);
  return write_bytes(stream, (const unsigned char *)s, n) == n ? 0 : EOF;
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
    UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_ERROR;
    return 0;
  }
  return write_bytes(stream, ptr, n) / size;
}
