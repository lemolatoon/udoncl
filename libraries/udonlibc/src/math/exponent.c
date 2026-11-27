// ldexpf and frexpf.
#include <math.h>

#include "float_bits.h"

// 2^n for -126 <= n <= 127, from its exponent bits.
static float power_of_two(int n) {
  return udonlibc_bits_float((uint32_t)(n + 127) << 23);
}

// x * 2^n, rounded once. Large scales are applied in steps of normal powers
// of two. A step toward the subnormal range scales by 2^-102 (2^-126 * 2^24)
// so that the final multiplication is the only one that can round.
float ldexpf(float x, int n) {
  if (n > 127) {
    x *= power_of_two(127);
    n -= 127;
    if (n > 127) {
      x *= power_of_two(127);
      n -= 127;
      if (n > 127)
        n = 127;
    }
  } else if (n < -126) {
    x *= power_of_two(-102);
    n += 102;
    if (n < -126) {
      x *= power_of_two(-102);
      n += 102;
      if (n < -126)
        n = -126;
    }
  }
  return x * power_of_two(n);
}

// The mantissa in [0.5, 1) and the exponent of x. Zero, infinities and NaN
// are returned with the exponent 0.
float frexpf(float x, int *exponent) {
  uint32_t bits = udonlibc_float_bits(x);
  int biased = (int)((bits & UDONLIBC_EXPONENT_MASK) >> 23);
  int offset = 0;
  if (biased == 0xff || (bits & UDONLIBC_MAGNITUDE_MASK) == 0) {
    *exponent = 0;
    return x;
  }
  if (biased == 0) {
    // Subnormal: scale by 2^25 into the normal range.
    bits = udonlibc_float_bits(x * power_of_two(25));
    biased = (int)((bits & UDONLIBC_EXPONENT_MASK) >> 23);
    offset = 25;
  }
  *exponent = biased - 126 - offset;
  return udonlibc_bits_float((bits & ~UDONLIBC_EXPONENT_MASK) | 0x3f000000u);
}
