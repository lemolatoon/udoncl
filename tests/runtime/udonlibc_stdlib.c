// Behavior of the UdonLibC <stdlib.h> integer functions and errno. `long` is
// 64-bit on the SPIR Host but 32-bit on Windows, so the `long` checks use
// values that fit both or the <limits.h> bounds; the `long long` checks cover
// the 64-bit code.

// rand_r is POSIX.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <limits.h>
#include <stdlib.h>

#include "udonlibc_test.h"

static void absolute_values(void) {
  CHECK(abs(0) == 0);
  CHECK(abs(-5) == 5 && abs(5) == 5);
  CHECK(abs(-INT_MAX) == INT_MAX);
  CHECK(labs(-123456L) == 123456L && labs(LONG_MAX) == LONG_MAX);
  CHECK(labs(-LONG_MAX) == LONG_MAX);
  CHECK(llabs(-1234567890123LL) == 1234567890123LL);
  CHECK(llabs(-LLONG_MAX) == LLONG_MAX && llabs(0) == 0);
}

static void division(void) {
  // The quotient is truncated toward zero.
  div_t d = div(7, 2);
  CHECK(d.quot == 3 && d.rem == 1);
  d = div(-7, 2);
  CHECK(d.quot == -3 && d.rem == -1);
  d = div(7, -2);
  CHECK(d.quot == -3 && d.rem == 1);
  d = div(-7, -2);
  CHECK(d.quot == 3 && d.rem == -1);
  d = div(INT_MIN, 1);
  CHECK(d.quot == INT_MIN && d.rem == 0);

  ldiv_t ld = ldiv(-100000L, 7L);
  CHECK(ld.quot == -14285L && ld.rem == -5L);
  ld = ldiv(LONG_MAX, LONG_MAX);
  CHECK(ld.quot == 1 && ld.rem == 0);

  lldiv_t lld = lldiv(-9000000000000000007LL, 10LL);
  CHECK(lld.quot == -900000000000000000LL && lld.rem == -7LL);
  lld = lldiv(9000000000000000007LL, -1000000000LL);
  CHECK(lld.quot == -9000000000LL && lld.rem == 7LL);
}

static void ascii_to_integer(void) {
  CHECK(atoi("  42xyz") == 42);
  CHECK(atoi("-0012") == -12 && atoi("+7") == 7);
  CHECK(atoi("") == 0 && atoi("x1") == 0);
  CHECK(atol("\t\n-2147483647") == -2147483647L);
  CHECK(atoll("123456789012") == 123456789012LL);
  CHECK(atoll("-9223372036854775807") == -9223372036854775807LL);
}

static void string_to_long(void) {
  const char *text;
  char *end;

  errno = 0;
  text = "  -123abc";
  CHECK(strtol(text, &end, 10) == -123 && end == text + 6);
  text = "0x1F";
  CHECK(strtol(text, &end, 16) == 31 && end == text + 4);
  CHECK(strtol(text, &end, 0) == 31 && end == text + 4);
  text = "017";
  CHECK(strtol(text, &end, 0) == 15 && end == text + 3);
  CHECK(strtol(text, &end, 10) == 17 && end == text + 3);
  // "0x" without hexadecimal digits is the number 0 followed by "x".
  text = "0xg";
  CHECK(strtol(text, &end, 16) == 0 && end == text + 1);
  text = "zZ";
  CHECK(strtol(text, &end, 36) == 35 * 36 + 35 && end == text + 2);
  text = "1010";
  CHECK(strtol(text, NULL, 2) == 10);
  CHECK(errno == 0);

  // Without digits, nothing is converted and the end is the input.
  text = "  +";
  CHECK(strtol(text, &end, 10) == 0 && end == text);
  text = "";
  CHECK(strtol(text, &end, 0) == 0 && end == text);
  CHECK(errno == 0);

  // An invalid base fails with EINVAL.
  text = "12";
  CHECK(strtol(text, &end, 1) == 0 && end == text && errno == EINVAL);
  errno = 0;
  CHECK(strtol(text, &end, 37) == 0 && end == text && errno == EINVAL);

  // Out-of-range values saturate and set ERANGE; every digit is consumed.
  errno = 0;
  text = "99999999999999999999999";
  CHECK(strtol(text, &end, 10) == LONG_MAX && end == text + 23);
  CHECK(errno == ERANGE);
  errno = 0;
  CHECK(strtol("-99999999999999999999999", NULL, 10) == LONG_MIN);
  CHECK(errno == ERANGE);

  // strtoul negates the converted value in unsigned arithmetic.
  errno = 0;
  CHECK(strtoul("-1", NULL, 10) == ULONG_MAX);
  CHECK(strtoul("4294967295", NULL, 10) == 4294967295UL);
  CHECK(strtoul("0xffffffff", NULL, 0) == 0xffffffffUL);
  CHECK(errno == 0);
  CHECK(strtoul("999999999999999999999", NULL, 10) == ULONG_MAX);
  CHECK(errno == ERANGE);
}

static void string_to_long_long(void) {
  char *end;

  errno = 0;
  CHECK(strtoll("9223372036854775807", NULL, 10) == LLONG_MAX);
  CHECK(strtoll("-9223372036854775808", NULL, 10) == LLONG_MIN);
  CHECK(strtoll("-0x7fffffffffffffff", NULL, 16) == -LLONG_MAX);
  CHECK(strtoull("18446744073709551615", NULL, 10) == ULLONG_MAX);
  CHECK(strtoull("01777777777777777777777", NULL, 0) == ULLONG_MAX);
  CHECK(strtoull("-2", NULL, 10) == ULLONG_MAX - 1);
  CHECK(errno == 0);

  const char *text = "9223372036854775808 rest";
  CHECK(strtoll(text, &end, 10) == LLONG_MAX && end == text + 19);
  CHECK(errno == ERANGE);
  errno = 0;
  CHECK(strtoll("-9223372036854775809", NULL, 10) == LLONG_MIN);
  CHECK(errno == ERANGE);
  errno = 0;
  CHECK(strtoull("18446744073709551616", NULL, 10) == ULLONG_MAX);
  CHECK(errno == ERANGE);
}

static void random_numbers(void) {
  // rand is Picolibc's 64-bit linear congruential generator (random): the
  // sequence starts at seed 1, and srand restarts it.
  static const int seed_one[] = {1481765933, 1085377743, 1270216262,
                                 1191391529};
  static const int seed_42[] = {2104627054, 2013331137, 258660947};
  for (int index = 0; index < 4; ++index)
    CHECK(rand() == seed_one[index]);
  srand(42);
  for (int index = 0; index < 3; ++index)
    CHECK(rand() == seed_42[index]);
  srand(1);
  CHECK(rand() == seed_one[0] && rand() == seed_one[1]);
  srand(0);
  CHECK(rand() == 0 && rand() == seed_one[0]);
  CHECK(RAND_MAX == 0x7fffffff);

  // rand_r is the minimal standard generator x' = 16807 x mod (2^31 - 1);
  // the seed 0 is replaced with 0x12345987.
  unsigned seed = 1;
  CHECK(rand_r(&seed) == 16807 && seed == 16807u);
  CHECK(rand_r(&seed) == 282475249 && rand_r(&seed) == 1622650073);
  CHECK(rand_r(&seed) == 984943658);
  seed = 0;
  CHECK(rand_r(&seed) == 719435623 && seed == 719435623u);
  seed = 123;
  CHECK(rand_r(&seed) == 2067261 && rand_r(&seed) == 384717275);
}

int udonlibc_stdlib_tests(udonlibc_test_failure *failure) {
  report = failure;
  failures = 0;
  absolute_values();
  division();
  ascii_to_integer();
  string_to_long();
  string_to_long_long();
  random_numbers();
  return failures;
}
