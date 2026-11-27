// The <stdlib.h> integer functions that lower for Udon today, and errno.
// `long` is 64-bit on the Host: ldiv and lldiv divide SystemInt64 values and
// return their structures through a pointer.
#include <errno.h>
#include <stdlib.h>
#include <udoncl/export.h>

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
