// The string output primitives of print.h: __udonlibc_string_print_* store
// byte i of the output of snprintf(s, n, ...) at s[i] when i + 1 < n, the
// bytes a string FILE of UDONLIBC_STRING_FILE(s, n) would keep. The running
// count is the position, so the output needs no FILE, and no stdio hook is
// referenced. A string never fails.
#include <string.h>

#include "print.h"
#include "stdio_private.h"

// The bytes of the output at `at` and after that fit before the last byte
// of the buffer, which is left for the terminator.
static size_t room(size_t n, int at) {
  size_t limit = n ? n - 1 : 0;
  return (size_t)at < limit ? limit - (size_t)at : 0;
}

// The stores of the primitives are out of line, so each output of a
// conversion is one call.
static UDONCL_NOINLINE int store(char *s, size_t n, int at, const char *bytes,
                                 size_t length) {
  size_t stored = room(n, at);
  if (stored > length)
    stored = length;
  if (stored)
    memcpy(s + at, bytes, stored);
  return 1;
}

static UDONCL_NOINLINE int fill(char *s, size_t n, int at, char c,
                                size_t length) {
  size_t stored = room(n, at);
  if (stored > length)
    stored = length;
  if (stored)
    memset(s + at, c, stored);
  return 1;
}

#define PRINT_FUNCTION(name) __udonlibc_string_print_##name
#define PRINT_SINK char *s, size_t n
#define PRINT_SINK_ARGUMENTS s, n
#define PRINT_FAILED(count) 0
#define PRINT_WRITE(bytes, length) store(s, n, count, (bytes), (length))
#define PRINT_FILL(c, length) fill(s, n, count, (c), (length))
#define PRINT_FAIL() (-1)

#include "print_fields.h"

int __udonlibc_string_print_end(char *s, size_t n, int count) {
  if (n)
    s[(size_t)count < n - 1 ? (size_t)count : n - 1] = 0;
  return count;
}
