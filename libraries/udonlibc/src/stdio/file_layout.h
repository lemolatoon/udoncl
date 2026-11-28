// The layout that the UdonLibC FILE shares with Picolibc's tinystdio
// struct __file (third_party/picolibc/libc/include/stdio.h), whose vfprintf
// UdonLibC compiles unmodified. This header defines no FILE: the UdonLibC
// sources and the Picolibc printf wrappers, which see Picolibc's <stdio.h>,
// both check their struct __file against it at compile time.
//
// A Picolibc FILE is a 16-bit ungetc buffer, the flags byte and the put, get
// and flush function pointers. The UdonLibC FILE appends its own fields
// after them; its standard streams and strings leave the pointers null, and
// a user stream sets them.
#ifndef UDONLIBC_FILE_LAYOUT_H
#define UDONLIBC_FILE_LAYOUT_H

// The flags of Picolibc, with their Picolibc values.
#define UDONLIBC_FILE_READ 0x01  // __SRD: open for reading
#define UDONLIBC_FILE_WRITE 0x02 // __SWR: open for writing
#define UDONLIBC_FILE_ERROR 0x04 // __SERR: the error indicator
#define UDONLIBC_FILE_EOF 0x08   // __SEOF: the end-of-file indicator
// __SCLOSE: fdevopen allocated the FILE, and fclose frees it.
#define UDONLIBC_FILE_ALLOCATED 0x10

// The offsets of the flags byte and of the put pointer, and the size of the
// Picolibc structure: put, get and flush are consecutive pointers.
#define UDONLIBC_FILE_FLAGS_OFFSET 2
#define UDONLIBC_FILE_PUT_OFFSET sizeof(void *)
#define UDONLIBC_FILE_PICOLIBC_BYTES (4 * sizeof(void *))

// Checks that `type` (a struct __file) has the shared layout.
#define UDONLIBC_CHECK_FILE_LAYOUT(type)                                       \
  _Static_assert(__builtin_offsetof(type, flags) ==                            \
                     UDONLIBC_FILE_FLAGS_OFFSET,                               \
                 "FILE flags offset");                                         \
  _Static_assert(__builtin_offsetof(type, put) == UDONLIBC_FILE_PUT_OFFSET,    \
                 "FILE put offset");                                           \
  _Static_assert(__builtin_offsetof(type, flush) ==                            \
                     UDONLIBC_FILE_PUT_OFFSET + 2 * sizeof(void *),            \
                 "FILE flush offset")

#endif
