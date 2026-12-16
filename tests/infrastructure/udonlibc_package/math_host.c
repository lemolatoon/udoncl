// The float subset of <math.h>: Udon extern stubs (UnityEngineMathf) and the
// functions UdonLibC implements in C.
#define _DEFAULT_SOURCE
#include <math.h>
#include <udoncl/export.h>

UDONCL_EXPORT float externs(float x, float y) {
  return sqrtf(x) + expf(x) + logf(x) + log10f(x) + powf(x, y) + sinf(x) +
         cosf(x) + tanf(x) + asinf(x) + acosf(x) + atanf(x) + atan2f(x, y) +
         floorf(x) + ceilf(x) + rintf(x) + nearbyintf(x) + exp2f(x) + log2f(x);
}

UDONCL_EXPORT float implemented(float x, float y) {
  int exponent;
  float integral;
  return truncf(x) + roundf(x) + fabsf(x) + fminf(x, y) + fmaxf(x, y) +
         copysignf(x, y) + fmaf(x, y, x) + fmodf(x, y) + ldexpf(x, 3) +
         frexpf(y, &exponent) + (float)exponent + modff(x, &integral) +
         integral;
}

UDONCL_EXPORT int classify_float(float x) {
  return !!isnan(x) | !!isinf(x) << 1 | !!isfinite(x) << 2 |
         !!isnormal(x) << 3 | !!signbit(x) << 4 | fpclassify(x) << 5 |
         !!isgreater(x, 1.0f) << 8 | !!isunordered(x, 0.0f) << 9 |
         !!islessgreater(x, 2.0f) << 10;
}

UDONCL_EXPORT float constants(float x) {
  return x * M_PI + HUGE_VALF + INFINITY + M_SQRT2;
}
