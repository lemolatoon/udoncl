// Bit-level access to float for the UdonLibC math functions implemented in C.
// The conversions compile to bitcasts, which the Host lowers natively; the
// functions here never call the library functions they implement.
#ifndef UDONLIBC_FLOAT_BITS_H
#define UDONLIBC_FLOAT_BITS_H

#include <stdint.h>

#define UDONLIBC_SIGN_MASK 0x80000000u
#define UDONLIBC_EXPONENT_MASK 0x7f800000u
#define UDONLIBC_MAGNITUDE_MASK 0x7fffffffu
// 2^23: every float of at least this magnitude is an integer.
#define UDONLIBC_INTEGRAL_BOUND 8388608.0f

static inline uint32_t udonlibc_float_bits(float value) {
  union {
    float f;
    uint32_t u;
  } pun = {value};
  return pun.u;
}

static inline float udonlibc_bits_float(uint32_t value) {
  union {
    uint32_t u;
    float f;
  } pun = {value};
  return pun.f;
}

static inline float udonlibc_magnitude(float value) {
  return udonlibc_bits_float(udonlibc_float_bits(value) &
                             UDONLIBC_MAGNITUDE_MASK);
}

// The magnitude of `magnitude` with the sign of `sign`.
static inline float udonlibc_with_sign(float magnitude, float sign) {
  return udonlibc_bits_float(
      (udonlibc_float_bits(magnitude) & UDONLIBC_MAGNITUDE_MASK) |
      (udonlibc_float_bits(sign) & UDONLIBC_SIGN_MASK));
}

#endif
