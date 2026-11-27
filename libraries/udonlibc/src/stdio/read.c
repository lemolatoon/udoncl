// Input over udonlibc_read. Nothing is buffered: fgetc and fgets read one
// byte per call, so no byte past a newline is consumed. The end-of-file
// indicator is sticky (C11 7.21.7.1): once it is set, no input is read
// until clearerr.
#include "stdio_private.h"

// Reads up to n bytes. Returns the bytes read; fewer than n sets the
// end-of-file indicator (udonlibc_read returned 0) or the error indicator.
static size_t read_bytes(FILE *stream, unsigned char *bytes, size_t n) {
  size_t done = 0;
  while (done < n) {
    if (UDONLIBC_STREAM_FLAGS(stream) & UDONLIBC_STREAM_EOF)
      break;
    int count =
        udonlibc_read(UDONLIBC_STREAM_FD(stream), bytes + done, n - done);
    if (count == 0) {
      UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_EOF;
      break;
    }
    if (count < 0) {
      UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_ERROR;
      break;
    }
    done += (size_t)count;
  }
  return done;
}

int fgetc(FILE *stream) {
  unsigned char byte;
  return read_bytes(stream, &byte, 1) == 1 ? byte : EOF;
}

int getc(FILE *stream) { return fgetc(stream); }

int getchar(void) { return fgetc(stdin); }

char *fgets(char *s, int n, FILE *stream) {
  if (n <= 0)
    return NULL;
  int length = 0;
  while (length < n - 1) {
    unsigned char byte;
    if (read_bytes(stream, &byte, 1) != 1) {
      // Nothing was read before the end of the file, or a read failed.
      if (length == 0 ||
          (UDONLIBC_STREAM_FLAGS(stream) & UDONLIBC_STREAM_ERROR))
        return NULL;
      break;
    }
    s[length++] = (char)byte;
    if (byte == '\n')
      break;
  }
  s[length] = 0;
  return s;
}

size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream) {
  if (size == 0 || nmemb == 0)
    return 0;
  size_t n = size * nmemb;
  if (n / size != nmemb) {
    UDONLIBC_STREAM_FLAGS(stream) |= UDONLIBC_STREAM_ERROR;
    return 0;
  }
  return read_bytes(stream, ptr, n) / size;
}
