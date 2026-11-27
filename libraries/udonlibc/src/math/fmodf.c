// fmodf: the exact remainder x - n*y, with n the quotient x/y truncated
// toward zero, computed with float subtractions only. Doubling the divisor
// is exact until it overflows, and subtracting a multiple t of the divisor
// from a remainder r with t <= r < 2t is exact (Sterbenz), so the result is
// exact for every pair of operands.
//
// Non-negative floats, +inf included, are ordered like their bits, and the
// loops compare the bits: Clang turns float comparisons that select between
// branches into unordered predicates (ult, uge, ...), which the Host does not
// lower.
#include <math.h>

#include "float_bits.h"

float fmodf(float x, float y) {
  float remainder = udonlibc_magnitude(x);
  float divisor = udonlibc_magnitude(y);
  // NaN operands, an infinite dividend and a zero divisor give NaN.
  if (x != x || y != y || remainder == INFINITY || divisor == 0.0f)
    return NAN;
  uint32_t remainder_bits = udonlibc_float_bits(remainder);
  uint32_t divisor_bits = udonlibc_float_bits(divisor);
  if (remainder_bits < divisor_bits)
    return x;
  // The largest divisor * 2^k that does not exceed the remainder.
  float multiple = divisor;
  for (;;) {
    float doubled = multiple + multiple;
    if (udonlibc_float_bits(doubled) > remainder_bits)
      break;
    multiple = doubled;
  }
  // Long division in base 2: remainder < 2 * multiple holds before each step.
  for (;;) {
    uint32_t multiple_bits = udonlibc_float_bits(multiple);
    if (udonlibc_float_bits(remainder) >= multiple_bits)
      remainder -= multiple;
    if (multiple_bits == divisor_bits)
      break;
    multiple *= 0.5f;
  }
  return udonlibc_with_sign(remainder, x);
}
