// Behavior of the UdonLibC <math.h> functions implemented in C
// (libraries/udonlibc/src/math), checked against the native C library. The
// functions that call Udon externs (sqrtf, floorf, rintf, ...) have no native
// counterpart and are checked by udonlibc-cmake-package.

#include <float.h>
#include <math.h>

#include "udonlibc_test.h"

// The native C library, named by assembler labels: this file sees only the
// UdonLibC headers, whose functions are renamed to udonlibc_<name>.
float native_truncf(float) __asm__("truncf");
float native_roundf(float) __asm__("roundf");
float native_modff(float, float *) __asm__("modff");
float native_copysignf(float, float) __asm__("copysignf");
float native_fmodf(float, float) __asm__("fmodf");
float native_fmaxf(float, float) __asm__("fmaxf");
float native_fminf(float, float) __asm__("fminf");
double native_ldexp(double, int) __asm__("ldexp");
double native_frexp(double, int *) __asm__("frexp");

static unsigned bits(float value) {
  union {
    float f;
    unsigned u;
  } pun = {value};
  return pun.u;
}

static float from_bits(unsigned value) {
  union {
    unsigned u;
    float f;
  } pun = {value};
  return pun.f;
}

// Equal bit patterns, or both NaN.
static int same(float a, float b) {
  return (a != a && b != b) || bits(a) == bits(b);
}

static const float values[] = {
    0.0f,          -0.0f,       0.25f,        -0.25f,     0.5f,
    -0.5f,         0.49999997f, -0.49999997f, 1.0f,       1.5f,
    -1.5f,         2.5f,        -2.5f,        3.5f,       123.999f,
    -123.999f,     8388607.5f,  -8388607.5f,  8388608.0f, 16777215.0f,
    1e30f,         -1e30f,      FLT_MAX,      -FLT_MAX,   FLT_MIN,
    -FLT_MIN,      1e-40f,      -1e-40f,      1e-45f,     7.0f,
    -7.0f,         0.1f,        3.0f,         1e10f,      -2147483648.0f,
    2147483520.0f,
};
enum { value_count = sizeof values / sizeof values[0] };

static float special(int index) {
  switch (index) {
  case 0:
    return INFINITY;
  case 1:
    return -INFINITY;
  default:
    return NAN;
  }
}

static void rounding(void) {
  for (int index = 0; index < value_count; ++index) {
    float x = values[index];
    CHECK(same(truncf(x), native_truncf(x)));
    CHECK(same(roundf(x), native_roundf(x)));
  }
  for (int index = 0; index < 3; ++index) {
    float x = special(index);
    CHECK(same(truncf(x), native_truncf(x)));
    CHECK(same(roundf(x), native_roundf(x)));
  }
  // roundf rounds halfway cases away from zero.
  CHECK(roundf(0.5f) == 1.0f && roundf(-0.5f) == -1.0f);
  CHECK(roundf(2.5f) == 3.0f && roundf(-2.5f) == -3.0f);
  CHECK(bits(roundf(-0.25f)) == bits(-0.0f));
  CHECK(bits(truncf(-0.75f)) == bits(-0.0f));
}

// modff splits a float into its integral part and its fraction, both with
// the sign of the argument.
static void split(void) {
  for (int index = 0; index < value_count + 3; ++index) {
    float x =
        index < value_count ? values[index] : special(index - value_count);
    float integral = 0.0f;
    float native_integral = 0.0f;
    CHECK(same(modff(x, &integral), native_modff(x, &native_integral)));
    CHECK(same(integral, native_integral));
  }
  float integral = 0.0f;
  CHECK(bits(modff(-3.0f, &integral)) == bits(-0.0f) && integral == -3.0f);
  CHECK(bits(modff(-INFINITY, &integral)) == bits(-0.0f) &&
        integral == -INFINITY);
  CHECK(modff(-2.5f, &integral) == -0.5f && integral == -2.0f);
}

static void sign_and_magnitude(void) {
  for (int a = 0; a < value_count; ++a)
    for (int b = 0; b < value_count; b += 5)
      CHECK(same(copysignf(values[a], values[b]),
                 native_copysignf(values[a], values[b])));
  CHECK(bits(copysignf(NAN, -1.0f)) >> 31 == 1);
  CHECK(bits(copysignf(-NAN, 1.0f)) >> 31 == 0);
  CHECK(copysignf(INFINITY, -0.0f) == -INFINITY);
  CHECK(bits(copysignf(0.0f, -NAN)) == bits(-0.0f));

  // fminf and fmaxf return the other operand when one is NaN.
  for (int a = 0; a < value_count; ++a)
    for (int b = 0; b < value_count; ++b) {
      float x = values[a];
      float y = values[b];
      // The sign of a zero result is unspecified for -0 and +0.
      if (x == 0 && y == 0)
        continue;
      CHECK(same(fmaxf(x, y), native_fmaxf(x, y)));
      CHECK(same(fminf(x, y), native_fminf(x, y)));
    }
  CHECK(fmaxf(NAN, 1.0f) == 1.0f && fmaxf(1.0f, NAN) == 1.0f);
  CHECK(fminf(NAN, -1.0f) == -1.0f && fminf(-1.0f, NAN) == -1.0f);
  CHECK(isnan(fmaxf(NAN, NAN)) && isnan(fminf(NAN, NAN)));
  CHECK(fmaxf(-INFINITY, INFINITY) == INFINITY);
  CHECK(fminf(-INFINITY, INFINITY) == -INFINITY);
}

static void remainder_of_division(void) {
  for (int a = 0; a < value_count; ++a)
    for (int b = 0; b < value_count; ++b) {
      float x = values[a];
      float y = values[b];
      CHECK(same(fmodf(x, y), native_fmodf(x, y)));
    }
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < value_count; ++b) {
      CHECK(same(fmodf(special(a), values[b]),
                 native_fmodf(special(a), values[b])));
      CHECK(same(fmodf(values[b], special(a)),
                 native_fmodf(values[b], special(a))));
    }
  CHECK(fmodf(7.0f, 3.0f) == 1.0f && fmodf(-7.0f, 3.0f) == -1.0f);
  CHECK(fmodf(7.0f, -3.0f) == 1.0f);
  CHECK(bits(fmodf(-6.0f, 3.0f)) == bits(-0.0f));
  CHECK(fmodf(5.5f, INFINITY) == 5.5f);
  CHECK(isnan(fmodf(1.0f, 0.0f)) && isnan(fmodf(INFINITY, 1.0f)));
}

static void multiply_add(void) {
  // fmaf is not fused: a*b is rounded before c is added. The checks use
  // operands whose product is exact.
  CHECK(fmaf(2.0f, 3.0f, 4.0f) == 10.0f);
  CHECK(fmaf(-1.5f, 4.0f, 0.25f) == -5.75f);
  CHECK(fmaf(0.0f, INFINITY, 1.0f) != fmaf(0.0f, INFINITY, 1.0f));
  // The product overflows before the addition; a fused fmaf gives -inf.
  CHECK(isnan(fmaf(1e30f, 1e10f, -INFINITY)));
  CHECK(fmaf(1e30f, 1e10f, 1.0f) == INFINITY);
}

static void exponents(void) {
  static const int scales[] = {0,    1,   -1,   10,   -10,  23,   -23,
                               126,  127, 128,  -126, -127, -149, -150,
                               -160, 200, -200, 254,  -277, 300,  -300};
  for (int a = 0; a < value_count; ++a)
    for (unsigned s = 0; s < sizeof scales / sizeof scales[0]; ++s) {
      float x = values[a];
      int n = scales[s];
      CHECK(same(ldexpf(x, n), (float)native_ldexp(x, n)));
    }
  CHECK(ldexpf(1.0f, -149) == 1e-45f && ldexpf(1.0f, -150) == 0.0f);
  CHECK(ldexpf(1.5f, -149) == 3e-45f && ldexpf(2.5f, -149) == 3e-45f);
  CHECK(ldexpf(1.0f, 128) == INFINITY && isnan(ldexpf(NAN, 1)));
  CHECK(ldexpf(-INFINITY, -1000) == -INFINITY);

  for (int a = 0; a < value_count; ++a) {
    float x = values[a];
    int exponent = 12345;
    int native_exponent = 54321;
    float mantissa = frexpf(x, &exponent);
    double native_mantissa = native_frexp(x, &native_exponent);
    CHECK(same(mantissa, (float)native_mantissa));
    CHECK(exponent == native_exponent);
  }
  int exponent = 1;
  CHECK(frexpf(1e-45f, &exponent) == 0.5f && exponent == -148);
  CHECK(frexpf(-8.0f, &exponent) == -0.5f && exponent == 4);
  CHECK(frexpf(INFINITY, &exponent) == INFINITY);
  CHECK(isnan(frexpf(NAN, &exponent)));
}

static void classification(void) {
  CHECK(isnan(NAN) && !isnan(INFINITY) && !isnan(1.0f));
  CHECK(isinf(INFINITY) && isinf(-INFINITY) && !isinf(NAN));
  CHECK(!isinf(FLT_MAX));
  CHECK(isfinite(FLT_MAX) && isfinite(1e-45f) && !isfinite(INFINITY));
  CHECK(!isfinite(NAN));
  CHECK(isnormal(FLT_MIN) && !isnormal(1e-40f) && !isnormal(0.0f));
  CHECK(!isnormal(INFINITY) && !isnormal(NAN) && isnormal(-1.0f));
  CHECK(signbit(-0.0f) && !signbit(0.0f) && signbit(-NAN));
  CHECK(signbit(-INFINITY) && !signbit(1.0f));
  CHECK(fpclassify(0.0f) == FP_ZERO && fpclassify(-0.0f) == FP_ZERO);
  CHECK(fpclassify(1e-40f) == FP_SUBNORMAL);
  CHECK(fpclassify(1.0f) == FP_NORMAL && fpclassify(-FLT_MAX) == FP_NORMAL);
  CHECK(fpclassify(INFINITY) == FP_INFINITE && fpclassify(NAN) == FP_NAN);
  CHECK(isgreater(2.0f, 1.0f) && !isgreater(NAN, 1.0f));
  CHECK(isless(1.0f, 2.0f) && islessequal(2.0f, 2.0f));
  CHECK(isgreaterequal(2.0f, 2.0f) && islessgreater(1.0f, 2.0f));
  CHECK(islessgreater(2.0f, -INFINITY) && !islessgreater(1.0f, 1.0f));
  CHECK(!islessgreater(NAN, 1.0f) && !islessgreater(1.0f, NAN));
  CHECK(isunordered(NAN, 1.0f) && !isunordered(1.0f, 2.0f));
  CHECK(HUGE_VALF == INFINITY && bits(INFINITY) == 0x7f800000u);
  CHECK(from_bits(0x7f800000u) == INFINITY);
}

int udonlibc_math_tests(udonlibc_test_failure *failure) {
  report = failure;
  failures = 0;
  rounding();
  split();
  sign_and_magnitude();
  remainder_of_division();
  multiply_add();
  exponents();
  classification();
  return failures;
}
