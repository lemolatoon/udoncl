// The <stdlib.h> integer functions and errno. `long` is 64-bit on the Host:
// ldiv and lldiv divide SystemInt64 values and return their structures
// through a pointer, and the conversions and rand compute in SystemInt64.
// rand_r is POSIX.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdlib.h>
#include <udoncl/export.h>

static char digits[8];

UDONCL_EXPORT int divide(int numerator, int denominator) {
  div_t d = div(numerator, denominator);
  ldiv_t ld = ldiv((long)numerator, (long)denominator);
  lldiv_t lld = lldiv((long long)numerator, (long long)denominator);
  return d.quot * 1000 + d.rem + (int)ld.quot + (int)ld.rem + (int)lld.quot +
         (int)lld.rem;
}

UDONCL_EXPORT int error_number(int value) {
  errno = value;
  return errno == ERANGE ? -1 : errno;
}

// Clang emits the builtin abs, labs and llabs as llvm.abs.
UDONCL_EXPORT int magnitude(int value) {
  return abs(value) + (int)labs((long)value * 3) +
         (int)(llabs((long long)value * 5000000000LL) / 5000000000LL);
}

// Parses "-<digit>7" in `radix`; the unsigned conversions skip the sign.
UDONCL_EXPORT int parse(int digit, int radix) {
  digits[0] = '-';
  digits[1] = (char)('0' + digit);
  digits[2] = '7';
  digits[3] = 0;
  char *end;
  return atoi(digits) + (int)atol(digits) + (int)atoll(digits) +
         (int)strtol(digits, &end, radix) + (int)strtoll(digits, &end, radix) +
         (int)strtoul(digits + 1, &end, radix) +
         (int)strtoull(digits + 1, &end, radix) + (errno == ERANGE);
}

UDONCL_EXPORT int random_number(int seed) {
  srand((unsigned)seed);
  unsigned state = (unsigned)seed;
  int first = rand();
  return first ^ rand() ^ rand_r(&state);
}
