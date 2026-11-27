// __fpclassifyf, the function behind the <math.h> classification macros.
// Clang folds comparisons that classify the same float (x != x,
// fabsf(x) == INFINITY, ...) into llvm.is.fpclass, which the Host does not
// lower. A call of this function keeps the macros opaque to Clang until the
// Host is linked and inlined in MLIR. The class comes from the bits of the
// magnitude: in this function the bits are the result of a call, so they
// are not folded either.
#include <math.h>

#include "float_bits.h"

int __fpclassifyf(float x) {
  uint32_t magnitude = udonlibc_float_bits(x) & UDONLIBC_MAGNITUDE_MASK;
  if (magnitude == 0)
    return FP_ZERO;
  if (magnitude < 0x00800000u)
    return FP_SUBNORMAL;
  if (magnitude < UDONLIBC_EXPONENT_MASK)
    return FP_NORMAL;
  if (magnitude == UDONLIBC_EXPONENT_MASK)
    return FP_INFINITE;
  return FP_NAN;
}
