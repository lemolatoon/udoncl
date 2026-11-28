// The stdio buffer backend of UdonLibC (UdonLibC::stdio_buffer): the hooks
// udonlibc_write and udonlibc_read over ring buffers in Host memory, one for
// each of stdin, stdout and stderr, and the exports U# calls to drain stdout
// and stderr and to feed stdin.
//
// This is Host C that joins the Host unit of the Unity library that links
// it, not a link library: its exports must be part of the program, and a
// link library may use no UdonCL annotation other than UDONCL_NOINLINE. The
// Host's compile definitions therefore apply to it.
//
// Each buffer holds UDONLIBC_STDIO_BUFFER_BYTES bytes (default 4096), which
// must be a power of two: a position masked with the capacity minus one is
// an index the Host memory recovery proves in bounds. U# sees the bytes as
// int[] elements from 0 to 255, in the order they were written; decoding
// UTF-8 into a string is left to U# or to a helper library. A full buffer
// accepts no more bytes: udonlibc_write stores what fits and returns that
// count, so the stdio function sees a short write, returns its failure value
// and sets the stream's error indicator; the bytes already buffered are kept
// and the newest bytes are dropped. An empty stdin reads 0 bytes, which
// stdio reports as the end of the file.
//
// The exports may run while another export is suspended
// (UDONCL_EXPORT_WHILE_BUSY): the hooks never suspend, so a suspended export
// never holds a buffer in the middle of an update.
#include <stddef.h>
#include <udoncl/array.h>
#include <udoncl/export.h>
#include <udonlibc/stdio_hooks.h>

#ifndef UDONLIBC_STDIO_BUFFER_BYTES
#define UDONLIBC_STDIO_BUFFER_BYTES 4096
#endif

_Static_assert(UDONLIBC_STDIO_BUFFER_BYTES > 0 &&
                   (UDONLIBC_STDIO_BUFFER_BYTES &
                    (UDONLIBC_STDIO_BUFFER_BYTES - 1)) == 0,
               "UDONLIBC_STDIO_BUFFER_BYTES must be a power of two");

enum {
  capacity = UDONLIBC_STDIO_BUFFER_BYTES,
  mask = UDONLIBC_STDIO_BUFFER_BYTES - 1,
};

// The buffer of file descriptor fd holds the bytes from position reads[fd]
// to writes[fd], which count every byte ever read and written and wrap
// around at 2^32, at stream(fd)[position & mask]. The three buffers are
// separate one-dimensional arrays because udonclc does not lower the zero
// initializer of an array of arrays into Host memory.
static unsigned char stdin_bytes[capacity];
static unsigned char stdout_bytes[capacity];
static unsigned char stderr_bytes[capacity];
static unsigned reads[3];
static unsigned writes[3];

// The helpers are inlined into callers that pass a constant fd, so every
// buffer is a known array and every index is a constant or masked.
#define UDONLIBC_STDIO_BUFFER_INLINE                                           \
  static inline __attribute__((always_inline))

UDONLIBC_STDIO_BUFFER_INLINE unsigned char *stream(int fd) {
  return fd == 0 ? stdin_bytes : fd == 1 ? stdout_bytes : stderr_bytes;
}

UDONLIBC_STDIO_BUFFER_INLINE int buffered(int fd) {
  return (int)(writes[fd] - reads[fd]);
}

UDONLIBC_STDIO_BUFFER_INLINE int write_stream(int fd, const unsigned char *data,
                                              size_t n) {
  int space = capacity - buffered(fd);
  int count = n < (size_t)space ? (int)n : space;
  for (int index = 0; index < count; ++index)
    stream(fd)[writes[fd]++ & mask] = data[index];
  return count;
}

UDONLIBC_STDIO_BUFFER_INLINE int drain_stream(int fd,
                                              udon_int32_array_t bytes) {
  int length = udonInt32ArrayLength(bytes);
  int count = length < buffered(fd) ? length : buffered(fd);
  for (int index = 0; index < count; ++index)
    udonInt32ArraySet(bytes, index, stream(fd)[reads[fd]++ & mask]);
  return count;
}

int udonlibc_write(int fd, const void *buf, size_t n) {
  switch (fd) {
  case 1:
    return write_stream(1, buf, n);
  case 2:
    return write_stream(2, buf, n);
  default:
    return -1;
  }
}

int udonlibc_read(int fd, void *buf, size_t n) {
  if (fd != 0)
    return -1;
  unsigned char *data = buf;
  int count = n < (size_t)buffered(0) ? (int)n : buffered(0);
  for (int index = 0; index < count; ++index)
    data[index] = stdin_bytes[reads[0]++ & mask];
  return count;
}

// Moves up to udonInt32ArrayLength(bytes) buffered bytes of stdout (fd 1)
// or stderr (fd 2) into bytes, oldest first, and returns how many it moved.
// Returns -1 for another fd.
UDONCL_EXPORT_WHILE_BUSY int udonlibc_stdio_drain(int fd,
                                                  udon_int32_array_t bytes) {
  switch (fd) {
  case 1:
    return drain_stream(1, bytes);
  case 2:
    return drain_stream(2, bytes);
  default:
    return -1;
  }
}

// The bytes buffered for fd: output not yet drained (fd 1 and 2) or input
// not yet read (fd 0). Returns -1 for another fd.
UDONCL_EXPORT_WHILE_BUSY int udonlibc_stdio_pending(int fd) {
  switch (fd) {
  case 0:
    return buffered(0);
  case 1:
    return buffered(1);
  case 2:
    return buffered(2);
  default:
    return -1;
  }
}

// Appends the low 8 bits of the first `count` elements of bytes (at most
// its length) to stdin and returns how many fit.
UDONCL_EXPORT_WHILE_BUSY int udonlibc_stdio_feed(udon_int32_array_t bytes,
                                                 int count) {
  int length = udonInt32ArrayLength(bytes);
  int space = capacity - buffered(0);
  if (count > length)
    count = length;
  if (count > space)
    count = space;
  if (count < 0)
    count = 0;
  for (int index = 0; index < count; ++index)
    stdin_bytes[writes[0]++ & mask] =
        (unsigned char)udonInt32ArrayGet(bytes, index);
  return count;
}
