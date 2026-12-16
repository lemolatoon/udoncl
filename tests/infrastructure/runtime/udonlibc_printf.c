// Behavior of the UdonLibC printf family into strings (snprintf, sprintf,
// vsnprintf and vsprintf): Picolibc's vfprintf, compiled unmodified with the
// UdonLibC string sink. The Host passes a float to a variadic function as a
// double, so the float conversions are checked with float values; the
// digits come from Picolibc's non-exact dtoa engine (17 significant digits).

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "udonlibc_test.h"

static char buffer[128];

// Checks that the formatted `buffer` is `expected` and that `result`, the
// value snprintf returned, is its length. A failure reports the output.
static void check_output(int line, const char *expected, int result) {
  if (result == (int)strlen(expected) && strcmp(buffer, expected) == 0)
    return;
  ++failures;
  report(__FILE_NAME__, line, buffer);
}

#define EXPECT(expected, ...)                                                  \
  check_output(__LINE__, (expected),                                           \
               snprintf(buffer, sizeof buffer, __VA_ARGS__))

static void check_integers(void) {
  EXPECT("0", "%d", 0);
  EXPECT("42", "%d", 42);
  EXPECT("-42", "%i", -42);
  EXPECT("2147483647", "%d", INT_MAX);
  EXPECT("-2147483648", "%d", INT_MIN);
  EXPECT("4294967295", "%u", UINT_MAX);
  EXPECT("4294967295", "%u", -1);
  EXPECT("ff", "%x", 255);
  EXPECT("FF", "%X", 255);
  EXPECT("deadbeef", "%x", 0xdeadbeefu);
  EXPECT("10", "%o", 8);
  EXPECT("37777777777", "%o", UINT_MAX);
  // The alternate form prefixes 0x (0X) or a 0, but not to a zero.
  EXPECT("0xff", "%#x", 255);
  EXPECT("0XFF", "%#X", 255);
  EXPECT("010", "%#o", 8);
  EXPECT("0", "%#x", 0);
  EXPECT("0", "%#o", 0);
  EXPECT("a b", "%c %c", 'a', 'b');
  EXPECT("100%", "%d%%", 100);
  EXPECT("%", "%%");
  EXPECT("", "");
  EXPECT("plain text", "plain text");
}

static void check_flags_and_width(void) {
  EXPECT("   42", "%5d", 42);
  EXPECT("42   |", "%-5d|", 42);
  EXPECT("00042", "%05d", 42);
  EXPECT("-0042", "%05d", -42);
  EXPECT("+42", "%+d", 42);
  EXPECT("-42", "%+d", -42);
  EXPECT(" 42", "% d", 42);
  EXPECT("+0042", "%+05d", 42);
  // + wins over a space, and - over 0.
  EXPECT("+42", "%+ d", 42);
  EXPECT("42   |", "%-05d|", 42);
  EXPECT("  0xf", "%#5x", 15);
  EXPECT("0x00f", "%#05x", 15);
  EXPECT("42", "%1d", 42);
}

static void check_precision(void) {
  EXPECT("007", "%.3d", 7);
  EXPECT("-007", "%.3d", -7);
  EXPECT("  007", "%5.3d", 7);
  EXPECT("007  |", "%-5.3d|", 7);
  // The 0 flag is ignored with a precision.
  EXPECT("  007", "%05.3d", 7);
  EXPECT("00a", "%.3x", 10);
  EXPECT("010", "%#.3o", 8);
  EXPECT("0x00a", "%#.3x", 10);
  // A zero with a zero precision has no digits.
  EXPECT("", "%.0d", 0);
  EXPECT("", "%.d", 0);
  EXPECT("   ", "%3.0x", 0);
  EXPECT("1", "%.0d", 1);
}

static void check_lengths(void) {
  EXPECT("1", "%hd", 65537);
  EXPECT("-1", "%hd", 65535);
  EXPECT("65535", "%hu", -1);
  EXPECT("-1", "%hhd", 255);
  EXPECT("1", "%hhu", 257);
  EXPECT("ff", "%hhx", -1);
  // `long` is 64-bit on the Host and 32-bit on some native targets; these
  // values fit both.
  EXPECT("-123456789", "%ld", -123456789L);
  EXPECT("2147483647", "%lu", 2147483647UL);
  EXPECT("-9223372036854775808", "%lld", LLONG_MIN);
  EXPECT("9223372036854775807", "%lld", LLONG_MAX);
  EXPECT("18446744073709551615", "%llu", ULLONG_MAX);
  EXPECT("123456789abcdef", "%llx", 0x123456789abcdefULL);
  EXPECT("1777777777777777777777", "%llo", ULLONG_MAX);
  EXPECT("-1311768467463790320", "%lld", (long long)0xedcba98765432110ULL);
  EXPECT("-5", "%jd", (intmax_t)-5);
  EXPECT("18446744073709551615", "%ju", UINTMAX_MAX);
  EXPECT("123", "%zu", (size_t)123);
  EXPECT("-3", "%td", (ptrdiff_t)-3);
  // Arguments of every size in one call.
  EXPECT("1 4294967296 -2 x 3", "%d %lld %hd %c %u", 1, 4294967296LL, -2, 'x',
         3u);
}

static void check_star(void) {
  EXPECT("   42", "%*d", 5, 42);
  EXPECT("42   |", "%-*d|", 5, 42);
  // A negative width is the - flag and its magnitude.
  EXPECT("42   |", "%*d|", -5, 42);
  EXPECT("007", "%.*d", 3, 7);
  // A negative precision is as if it were omitted.
  EXPECT("7", "%.*d", -1, 7);
  EXPECT("   007", "%*.*d", 6, 3, 7);
  EXPECT("he", "%.*s", 2, "hello");
  EXPECT("  1.50", "%*.*f", 6, 2, 1.5f);
}

static void check_strings(void) {
  static const char letters[3] = {'a', 'b', 'c'};
  EXPECT("hello", "%s", "hello");
  EXPECT("hel", "%.3s", "hello");
  EXPECT("     hello", "%10s", "hello");
  EXPECT("hello     |", "%-10s|", "hello");
  EXPECT("  hel", "%5.3s", "hello");
  EXPECT("", "%s", "");
  EXPECT("(null)", "%s", (char *)NULL);
  // A precision reads no byte after it (strnlen), so the array needs no
  // terminator.
  EXPECT("abc", "%.3s", letters);
  EXPECT("A", "%c", 'A');
  EXPECT("  A", "%3c", 'A');
  EXPECT("A  |", "%-3c|", 'A');
  // A character is converted to unsigned char.
  EXPECT("\xe9", "%c", 0x1e9);
  // A NUL character is output and counted.
  CHECK(snprintf(buffer, sizeof buffer, "a%cb", 0) == 3);
  CHECK(buffer[0] == 'a' && buffer[1] == 0 && buffer[2] == 'b' &&
        buffer[3] == 0);
}

static void check_pointers(void) {
  EXPECT("0x1234", "%p", (void *)0x1234);
  EXPECT("0xabcdef", "%p", (void *)0xabcdef);
  // Picolibc prints a null pointer as the zero it is.
  EXPECT("0", "%p", (void *)0);
  EXPECT("  0x10", "%6p", (void *)0x10);
}

static void check_positional(void) {
  EXPECT("2 1", "%2$d %1$d", 1, 2);
  EXPECT("5 5", "%1$d %1$d", 5);
  EXPECT("x 3", "%2$s %1$d", 3, "x");
  // Positional widths and precisions.
  EXPECT("    7", "%1$*2$d", 7, 5);
  EXPECT("007|7", "%1$.*2$d|%1$d", 7, 3);
  // Wider arguments before the one that is read: a long long and a double.
  // Every argument is referenced, so the types of those skipped are known.
  EXPECT("9 4294967296 c", "%3$d %2$lld %1$c", 'c', 4294967296LL, 9);
  EXPECT("2.500000 1", "%2$f %1$d", 1, 2.5f);
  EXPECT("1 2.5 x", "%3$d %1$g %2$c", 2.5f, 'x', 1);
}

static void check_fixed(void) {
  EXPECT("0.000000", "%f", 0.0f);
  EXPECT("-0.000000", "%f", -0.0f);
  EXPECT("1.500000", "%f", 1.5f);
  EXPECT("-2.250000", "%f", -2.25f);
  EXPECT("3.141593", "%f", 3.14159265f);
  EXPECT("100.000000", "%f", 100.0f);
  EXPECT("10000000000.000000", "%f", 1e10f);
  EXPECT("16777216.000000", "%f", 16777216.0f);
  EXPECT("0.100000", "%f", 0.1f);
  EXPECT("0.1000000015", "%.10f", 0.1f);
  EXPECT("1.00", "%.2f", 1.005f);
  EXPECT("0.1", "%.1f", 0.05f);
  EXPECT("0.000000", "%f", 1e-7f);
  EXPECT("0.0000001000", "%.10f", 1e-7f);
  EXPECT("2", "%.0f", 1.75f);
  // The non-exact engine scales the value before it rounds, so a halfway
  // case is not rounded to even: 1.5 becomes 1 (glibc prints 2).
  EXPECT("1", "%.0f", 1.5f);
  EXPECT("1", "%.0f", 1.0f);
  EXPECT("1.", "%#.0f", 1.0f);
  EXPECT("+1.50", "%+.2f", 1.5f);
  EXPECT(" 1.50", "% .2f", 1.5f);
  EXPECT("-0001.50", "%08.2f", -1.5f);
  EXPECT("1.50    |", "%-8.2f|", 1.5f);
  EXPECT("    1.50", "%8.2f", 1.5f);
  EXPECT("0.50000000000000000000", "%.20f", 0.5f);
  EXPECT("123456792.000000", "%f", 123456789.0f);
  // FLT_MAX has 39 digits; the non-exact engine produces 17 of them and
  // zeros after them.
  EXPECT("340282346638528860000000000000000000000.000000", "%f",
         3.40282347e38f);
  EXPECT("1.500000", "%F", 1.5f);
}

static void check_exponent(void) {
  EXPECT("0.000000e+00", "%e", 0.0f);
  EXPECT("-0.000000e+00", "%e", -0.0f);
  EXPECT("1.500000e+00", "%e", 1.5f);
  EXPECT("1.234560e+05", "%e", 123456.0f);
  EXPECT("1.000000e-10", "%e", 1e-10f);
  EXPECT("1.175494e-38", "%e", 1.17549435e-38f);
  // The smallest and the largest subnormal.
  EXPECT("1.401298e-45", "%e", 1.40129846e-45f);
  EXPECT("1.175494e-38", "%e", 1.17549421e-38f);
  EXPECT("3.402823e+38", "%e", 3.40282347e38f);
  EXPECT("1.000000e+30", "%e", 1e30f);
  EXPECT("1.500000E+00", "%E", 1.5f);
  EXPECT("1e+04", "%.0e", 12345.0f);
  EXPECT("1.e+04", "%#.0e", 12345.0f);
  EXPECT("1.235e+04", "%.3e", 12346.0f);
  EXPECT(" 1.500e+00", "%10.3e", 1.5f);
  EXPECT("-1.5e+00  |", "%-10.1e|", -1.5f);
  EXPECT("+1.5e+00", "%+.1e", 1.5f);
  EXPECT("-001.5e+00", "%010.1e", -1.5f);
}

static void check_general(void) {
  EXPECT("0", "%g", 0.0f);
  EXPECT("-0", "%g", -0.0f);
  EXPECT("1.5", "%g", 1.5f);
  EXPECT("100000", "%g", 100000.0f);
  EXPECT("1e+06", "%g", 1000000.0f);
  EXPECT("0.0001", "%g", 0.0001f);
  EXPECT("1e-05", "%g", 0.00001f);
  EXPECT("1.23457e+08", "%g", 123456789.0f);
  EXPECT("1E-10", "%G", 1e-10f);
  EXPECT("1.50000", "%#g", 1.5f);
  EXPECT("3.14", "%.3g", 3.14159265f);
  EXPECT("3", "%.0g", 3.14159265f);
  EXPECT("1e+30", "%g", 1e30f);
  EXPECT("1.4013e-45", "%g", 1.40129846e-45f);
  EXPECT("   1.5", "%6g", 1.5f);
  EXPECT("0.1", "%g", 0.1f);
}

static void check_hexadecimal(void) {
  EXPECT("0x1p+0", "%a", 1.0f);
  EXPECT("0x1.8p+0", "%a", 1.5f);
  EXPECT("-0x1p+1", "%a", -2.0f);
  EXPECT("0x0p+0", "%a", 0.0f);
  EXPECT("-0x0p+0", "%a", -0.0f);
  EXPECT("0x1.99999ap-4", "%a", 0.1f);
  EXPECT("0X1.8P+0", "%A", 1.5f);
  // A float subnormal is a normal double.
  EXPECT("0x1p-149", "%a", 1.40129846e-45f);
  EXPECT("0x1.fffffep+127", "%a", 3.40282347e38f);
  EXPECT("0x1.00p+0", "%.2a", 1.0f);
  EXPECT("0x1.8p+0  |", "%-10a|", 1.5f);
}

static void check_special(void) {
  EXPECT("inf", "%f", INFINITY);
  EXPECT("-inf", "%f", -INFINITY);
  EXPECT("INF", "%F", INFINITY);
  EXPECT("inf", "%e", INFINITY);
  EXPECT("-inf", "%g", -INFINITY);
  EXPECT("inf", "%a", INFINITY);
  EXPECT("nan", "%f", NAN);
  EXPECT("-nan", "%f", -NAN);
  EXPECT("NAN", "%E", NAN);
  EXPECT("nan", "%g", NAN);
  EXPECT("  inf", "%5f", INFINITY);
  EXPECT("inf  |", "%-5f|", INFINITY);
  EXPECT("+inf", "%+f", INFINITY);
  EXPECT(" nan", "% f", NAN);
  // The 0 flag does not pad an infinity with zeros.
  EXPECT("  inf", "%05f", INFINITY);
}

static void check_truncation(void) {
  // snprintf returns the length of the whole output and stores the first
  // n - 1 bytes and a terminator.
  CHECK(snprintf(buffer, 5, "%d", 123456) == 6);
  CHECK(strcmp(buffer, "1234") == 0);
  CHECK(snprintf(buffer, 6, "hello") == 5);
  CHECK(strcmp(buffer, "hello") == 0);
  CHECK(snprintf(buffer, 5, "hello") == 5);
  CHECK(strcmp(buffer, "hell") == 0);
  CHECK(snprintf(buffer, 1, "abc") == 3);
  CHECK(buffer[0] == 0);
  CHECK(snprintf(buffer, 5, "%f", 1.5f) == 8);
  CHECK(strcmp(buffer, "1.50") == 0);
  // n == 0 stores nothing, so the buffer may be null.
  memset(buffer, 'x', 4);
  CHECK(snprintf(buffer, 0, "%s", "hello") == 5);
  CHECK(buffer[0] == 'x');
  CHECK(snprintf(NULL, 0, "%s and %d", "hello", 42) == 12);
}

static int format_v(char *s, size_t n, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vsnprintf(s, n, format, ap);
  va_end(ap);
  return result;
}

static int format_unbounded(char *s, const char *format, ...) {
  va_list ap;
  va_start(ap, format);
  int result = vsprintf(s, format, ap);
  va_end(ap);
  return result;
}

static void check_other_functions(void) {
  CHECK(sprintf(buffer, "%d-%s-%.1f", 3, "x", 2.5f) == 7);
  CHECK(strcmp(buffer, "3-x-2.5") == 0);
  CHECK(format_v(buffer, sizeof buffer, "%s=%lld", "big", -4294967296LL) == 15);
  CHECK(strcmp(buffer, "big=-4294967296") == 0);
  CHECK(format_v(buffer, 4, "%x", 0x12345) == 5);
  CHECK(strcmp(buffer, "123") == 0);
  CHECK(format_unbounded(buffer, "%5.2f|%c", -1.25f, 'z') == 7);
  CHECK(strcmp(buffer, "-1.25|z") == 0);
}

int udonlibc_printf_tests(udonlibc_test_failure *failure) {
  report = failure;
  check_integers();
  check_flags_and_width();
  check_precision();
  check_lengths();
  check_star();
  check_strings();
  check_pointers();
  check_positional();
  check_fixed();
  check_exponent();
  check_general();
  check_hexadecimal();
  check_special();
  check_truncation();
  check_other_functions();
  return failures;
}
