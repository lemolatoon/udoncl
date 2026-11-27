// The Debug.Log backend of UdonLibC (UdonLibC::stdio_debuglog): the stdio
// hooks udonlibc_write, udonlibc_read and udonlibc_flush log each line of
// stdout with UnityEngine.Debug.Log and each line of stderr with
// UnityEngine.Debug.LogError.
//
// This is Host C that joins the Host unit of the Unity library that links
// it, like the buffer backend: each Host sets its line length, and the
// System.String and Debug.Log calls are UdonCL Host intrinsics
// (<udoncl/string.h>, <udoncl/debug.h>). A native build defines them in the
// program that links the backend.
//
// Each output stream collects one line of at most
// UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES bytes (default 256, a power of two of
// at least 4). A newline logs the line without the newline; an empty line is
// an empty message. A byte that does not fit in a full line logs the line
// first, so a longer line is logged in pieces of that many bytes; a piece
// ends before a UTF-8 sequence that it would cut, which starts the next
// piece. fflush logs a partial line. The bytes are UTF-8 and become the
// UTF-16 code units of the string. Invalid UTF-8 becomes U+FFFD, one per
// maximal subpart (The Unicode Standard 3.9), and a sequence that the end
// of the line or fflush cuts off is one U+FFFD.
//
// The backend has its own small UTF-8 decoder instead of UdonHostUtils:
// UdonLibC does not depend on UdonHostUtils, and the decoder must tell a
// sequence cut off by the end of a full line, which the next piece
// completes, from an invalid one.
//
// stdin has no input: udonlibc_read returns 0, the end of the file.
#include <stddef.h>
#include <stdint.h>
#include <udoncl/debug.h>
#include <udoncl/string.h>
#include <udonlibc/stdio_hooks.h>

#ifndef UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES
#define UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES 256
#endif

_Static_assert(UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES >= 4 &&
                   (UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES &
                    (UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES - 1)) == 0,
               "UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES must be a power of two "
               "of at least 4");

enum {
  line_bytes = UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES,
  mask = UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES - 1,
  replacement = 0xfffd,
};

// The lines of stdout and stderr and their lengths. They are separate
// one-dimensional arrays because udonclc does not lower the zero
// initializer of an array of arrays into Host memory, and the lengths are
// separate variables because the Host memory recovery does not index an
// int array by bytes, as Clang does for a constant index. A line never
// holds more than line_bytes bytes, and every index is masked with
// line_bytes - 1.
static unsigned char stdout_line[line_bytes];
static unsigned char stderr_line[line_bytes];
static int stdout_length;
static int stderr_length;
// The UTF-16 code units of the line being logged: one unit per byte at
// most (a four-byte sequence is two units).
static uint16_t units[line_bytes];

// write_line is inlined into callers that pass a constant fd, line and
// length, so every line is a known array.
#define UDONLIBC_STDIO_DEBUGLOG_INLINE                                         \
  static inline __attribute__((always_inline))

// Decodes the UTF-8 sequence at line[start, end), start < end. Returns the
// bytes it consumed and stores the code point, or U+FFFD for an invalid
// sequence, whose maximal subpart was consumed. Returns 0 for a sequence
// that the end cuts off when `final` is 0: more bytes may complete it.
static int decode(const unsigned char *line, int start, int end, int final,
                  int32_t *code_point) {
  int32_t lead = line[start & mask];
  if (lead < 0x80) {
    *code_point = lead;
    return 1;
  }
  // The continuation bytes and the range of the second byte (The Unicode
  // Standard, Table 3-7): the second byte excludes overlong forms (E0, F0),
  // surrogates (ED) and values above U+10FFFF (F4). C0, C1 and F5 to FF
  // never start a sequence.
  int32_t continuations, value, low = 0x80, high = 0xbf;
  *code_point = replacement;
  if (lead < 0xc2 || lead > 0xf4)
    return 1;
  if (lead < 0xe0) {
    continuations = 1;
    value = lead & 0x1f;
  } else if (lead < 0xf0) {
    continuations = 2;
    value = lead & 0x0f;
    if (lead == 0xe0)
      low = 0xa0;
    else if (lead == 0xed)
      high = 0x9f;
  } else {
    continuations = 3;
    value = lead & 0x07;
    if (lead == 0xf0)
      low = 0x90;
    else if (lead == 0xf4)
      high = 0x8f;
  }
  for (int index = 1; index <= continuations; ++index) {
    if (start + index >= end)
      return final ? index : 0;
    int32_t byte = line[(start + index) & mask];
    if (byte < low || byte > high)
      return index;
    value = (value << 6) | (byte & 0x3f);
    low = 0x80;
    high = 0xbf;
  }
  *code_point = value;
  return continuations + 1;
}

// Logs the `length` bytes of the line of fd as UTF-16 and returns the bytes
// that stay in the line: when `final` is 0, a sequence that the end of the
// line cuts off stays for the next piece.
static int log_line(int fd, unsigned char *line, int length, int final) {
  int start = 0, count = 0;
  while (start < length) {
    int32_t code_point;
    int consumed = decode(line, start, length, final, &code_point);
    if (consumed == 0)
      break;
    start += consumed;
    if (code_point >= 0x10000) {
      code_point -= 0x10000;
      units[count++ & mask] = (uint16_t)(0xd800 | (code_point >> 10));
      units[count++ & mask] = (uint16_t)(0xdc00 | (code_point & 0x3ff));
    } else {
      units[count++ & mask] = (uint16_t)code_point;
    }
  }
  udon_string_t message = udonStringFromUtf16(units, count);
  if (fd == 2)
    udonDebugLogError(message);
  else
    udonDebugLog(message);
  // Keep the beginning of a cut sequence.
  int rest = length - start;
  for (int index = 0; index < rest; ++index)
    line[index & mask] = line[(start + index) & mask];
  return rest;
}

// Appends n bytes to the line of fd, which holds *length bytes.
UDONLIBC_STDIO_DEBUGLOG_INLINE int write_line(int fd, unsigned char *line,
                                              int *length,
                                              const unsigned char *bytes,
                                              size_t n) {
  for (size_t index = 0; index < n; ++index) {
    unsigned char byte = bytes[index];
    if (byte == '\n') {
      *length = log_line(fd, line, *length, 1);
      continue;
    }
    if (*length == line_bytes)
      *length = log_line(fd, line, *length, 0);
    line[*length & mask] = byte;
    *length += 1;
  }
  return (int)n;
}

int udonlibc_write(int fd, const void *buf, size_t n) {
  switch (fd) {
  case 1:
    return write_line(1, stdout_line, &stdout_length, buf, n);
  case 2:
    return write_line(2, stderr_line, &stderr_length, buf, n);
  default:
    return -1;
  }
}

int udonlibc_read(int fd, void *buf, size_t n) {
  (void)buf;
  (void)n;
  return fd == 0 ? 0 : -1;
}

int udonlibc_flush(int fd) {
  if (fd == 1 && stdout_length > 0)
    stdout_length = log_line(1, stdout_line, stdout_length, 1);
  else if (fd == 2 && stderr_length > 0)
    stderr_length = log_line(2, stderr_line, stderr_length, 1);
  return 0;
}
