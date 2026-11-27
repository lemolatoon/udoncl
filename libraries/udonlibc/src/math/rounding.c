// truncf, roundf and modff. Floats of magnitude 2^23 or more, infinities
// and NaN are integral or unordered and are returned unchanged; smaller
// values convert exactly through int. The result keeps the sign of the
// argument, so values that round to zero give a signed zero.
#include <math.h>

#include "float_bits.h"

float truncf(float x) {
  if (!(udonlibc_magnitude(x) < UDONLIBC_INTEGRAL_BOUND))
    return x;
  return udonlibc_with_sign((float)(int)x, x);
}

// Rounds halfway cases away from zero. Mathf.Round rounds them to even (it
// is (float)System.Math.Round(x)), so roundf does not use it.
float roundf(float x) {
  float magnitude = udonlibc_magnitude(x);
  if (!(magnitude < UDONLIBC_INTEGRAL_BOUND))
    return x;
  float integral = (float)(int)magnitude;
  // The fraction is exact below 2^23, and twice the fraction truncates to 1
  // exactly when the fraction is at least 1/2. (A comparison here would
  // become an unordered float predicate, which the Host does not lower.)
  float fraction = magnitude - integral;
  integral += (float)(int)(fraction + fraction);
  return udonlibc_with_sign(integral, x);
}

// The integral part goes to *integral and the fraction is returned, both
// with the sign of the argument. Below 2^23 the fraction is exact; an
// integral float, including an infinity, has a zero fraction, and NaN gives
// NaN for both.
float modff(float x, float *integral) {
  float whole = truncf(x);
  *integral = whole;
  if (!(udonlibc_magnitude(x) < UDONLIBC_INTEGRAL_BOUND))
    return x != x ? x : udonlibc_with_sign(0.0f, x);
  return udonlibc_with_sign(x - whole, x);
}
