// copysignf, fmaxf and fminf.
#include <math.h>

#include "float_bits.h"

float copysignf(float x, float y) { return udonlibc_with_sign(x, y); }

// A NaN operand yields the other operand. Mathf.Max and Mathf.Min return
// their second operand whenever the comparison is false, so fmaxf(1, NaN)
// would be NaN; they are not used.
float fmaxf(float x, float y) {
  if (y != y)
    return x;
  return x > y ? x : y;
}

float fminf(float x, float y) {
  if (y != y)
    return x;
  return x < y ? x : y;
}
