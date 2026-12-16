// Behavior of the integer-only printf family (UdonLibC::printf_int), which
// UDONLIBC_PRINTF_INT selects in <stdio.h>: the same functions, named
// __i_<name>, over Picolibc's integer variant. Its conversions match the
// default variant (udonlibc_printf.c), except that a float conversion
// prints "*float*" and positional arguments are not supported.
#define UDONLIBC_PRINTF_INT 1

#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "udonlibc_test.h"

static char buffer[64];

static void check_output(int line, const char *expected, int result) {
  if (result == (int)strlen(expected) && strcmp(buffer, expected) == 0)
    return;
  ++failures;
  report(__FILE_NAME__, line, buffer);
}

#define EXPECT(expected, ...)                                                  \
  check_output(__LINE__, (expected),                                           \
               snprintf(buffer, sizeof buffer, __VA_ARGS__))

static int format_v(char *s, size_t n, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vsnprintf(s, n, format, ap);
  va_end(ap);
  return result;
}

int udonlibc_printf_int_tests(udonlibc_test_failure *failure) {
  report = failure;
  EXPECT("42", "%d", 42);
  EXPECT("-2147483648", "%d", INT_MIN);
  EXPECT("4294967295", "%u", UINT_MAX);
  EXPECT("0xff|0XFF|017", "%#x|%#X|%#o", 255, 255, 15);
  EXPECT("-0042|+42| 42|42   |", "%05d|%+d|% d|%-5d|", -42, 42, 42, 42);
  EXPECT("  007|007", "%5.3d|%.*d", 7, 3, 7);
  EXPECT("   42", "%*d", 5, 42);
  EXPECT("-1|65535|ff", "%hd|%hu|%hhx", 65535, -1, -1);
  EXPECT("123|-3|-5", "%zu|%td|%jd", (size_t)123, (ptrdiff_t)-3, (intmax_t)-5);
  EXPECT("hel|  A|(null)", "%.3s|%3c|%s", "hello", 'A', (char *)NULL);
  EXPECT("0x1234|100%", "%p|%d%%", (void *)0x1234, 100);
  // A float conversion consumes its double and prints a placeholder.
  EXPECT("*float*|7", "%f|%d", 1.5f, 7);
  EXPECT("*float* *float* *float*|9", "%e %g %a|%d", 1.0f, 2.0f, 3.0f, 9);
  CHECK(snprintf(buffer, 4, "%d", 123456) == 6);
  CHECK(strcmp(buffer, "123") == 0);
  CHECK(sprintf(buffer, "%s-%d", "x", -1) == 4);
  CHECK(strcmp(buffer, "x--1") == 0);
  CHECK(format_v(buffer, sizeof buffer, "%x", 0xabcu) == 3);
  CHECK(strcmp(buffer, "abc") == 0);
  return failures;
}
