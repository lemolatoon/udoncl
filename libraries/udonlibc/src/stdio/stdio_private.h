// The streams of the UdonLibC <stdio.h>. A FILE points to one byte of
// __udonlibc_streams: the byte holds the stream's end-of-file and error
// indicators, and its index is the stream's file descriptor.
#ifndef UDONLIBC_STDIO_PRIVATE_H
#define UDONLIBC_STDIO_PRIVATE_H

#include <stdio.h>
#include <udonlibc/stdio_hooks.h>

#define UDONLIBC_STREAM_FLAGS(stream) (*(unsigned char *)(stream))
#define UDONLIBC_STREAM_FD(stream)                                             \
  ((int)((unsigned char *)(stream) - __udonlibc_streams))

enum {
  UDONLIBC_STREAM_EOF = 1,
  UDONLIBC_STREAM_ERROR = 2,
};

#endif
