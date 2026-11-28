// Input over udonlibc_read, or the get function of a user stream. Nothing is
// buffered: fgetc and fgets read one
// byte per call, so no byte past a newline is consumed. The end-of-file
// indicator is sticky (C11 7.21.7.1): once it is set, no input is read
// until clearerr.
#include "stdio_private.h"

// A user stream: get reads each byte. _FDEV_ERR or a null get sets the
// error indicator, another negative value the end-of-file indicator. A
// stream not open for reading reads nothing and sets the error indicator,
// as in Picolibc. Out of line, so the indirect call of get is in one place.
static UDONCL_NOINLINE size_t read_functions(FILE *stream, unsigned char *bytes,
                                             size_t n) {
  if (!(stream->flags & UDONLIBC_FILE_READ)) {
    stream->flags |= UDONLIBC_FILE_ERROR;
    return 0;
  }
  size_t done = 0;
  for (; done < n; ++done) {
    if (stream->flags & UDONLIBC_FILE_EOF)
      break;
    int c = stream->get ? stream->get(stream) : _FDEV_ERR;
    if (c < 0) {
      stream->flags |= c == _FDEV_ERR ? UDONLIBC_FILE_ERROR : UDONLIBC_FILE_EOF;
      break;
    }
    bytes[done] = (unsigned char)c;
  }
  return done;
}

// Reads up to n bytes. Returns the bytes read; fewer than n sets the
// end-of-file indicator (udonlibc_read returned 0) or the error indicator.
static size_t read_bytes(FILE *stream, unsigned char *bytes, size_t n) {
  if (stream->__sink == UDONLIBC_SINK_FUNCTIONS)
    return read_functions(stream, bytes, n);
  size_t done = 0;
  while (done < n) {
    if (stream->flags & UDONLIBC_FILE_EOF)
      break;
    int count = udonlibc_read(stream->__fd, bytes + done, n - done);
    if (count == 0) {
      stream->flags |= UDONLIBC_FILE_EOF;
      break;
    }
    if (count < 0) {
      stream->flags |= UDONLIBC_FILE_ERROR;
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
      if (length == 0 || (stream->flags & UDONLIBC_FILE_ERROR))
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
    stream->flags |= UDONLIBC_FILE_ERROR;
    return 0;
  }
  return read_bytes(stream, ptr, n) / size;
}
