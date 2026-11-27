/*
 * <math.h> of UdonLibC: the float subset only.
 *
 * Picolibc's math.h is not used. The Host has no 64-bit floating-point
 * storage, so no double (or long double) function, constant or macro whose
 * value is a double is declared here: a call of sqrt instead of sqrtf fails
 * to compile instead of failing in the Udon backend. For the same reason the
 * M_* constants are float literals, unlike POSIX (where they are double), so
 * that `x * M_PI` stays float arithmetic.
 *
 * Most functions call Udon externs (UnityEngineMathf, which computes in
 * System.Math double precision and rounds to float); truncf, roundf,
 * copysignf, fminf, fmaxf, fmaf, fmodf, ldexpf and frexpf are implemented in
 * C. fmaf is not fused: it rounds a*b before adding c. None of the functions
 * sets errno or raises floating-point exceptions (math_errhandling is 0).
 *
 * The classification macros convert their argument to float and evaluate
 * it once.
 */
#ifndef _UDONLIBC_MATH_H_
#define _UDONLIBC_MATH_H_

#include <sys/cdefs.h>

_BEGIN_STD_C

/* FLT_EVAL_METHOD is 0: float expressions are evaluated in float. */
typedef float float_t;

/* INFINITY and NAN are spelled as in Clang's <float.h> (C23). */
#define HUGE_VALF (__builtin_huge_valf())
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))

#define FP_NAN 0
#define FP_INFINITE 1
#define FP_ZERO 2
#define FP_SUBNORMAL 3
#define FP_NORMAL 4

#define MATH_ERRNO 1
#define MATH_ERREXCEPT 2
#define math_errhandling 0

/*
 * Clang folds classifying comparisons of one float (isnan(x) || isinf(x),
 * __builtin_isnormal, ...) into llvm.is.fpclass, which the Host does not
 * lower, so the macros call __fpclassifyf. The FP_* values are ordered so
 * that the finite classes are FP_ZERO and above.
 */
int __fpclassifyf(float);
#define fpclassify(x) __fpclassifyf((float)(x))
#define isnan(x) (fpclassify(x) == FP_NAN)
#define isinf(x) (fpclassify(x) == FP_INFINITE)
#define isfinite(x) (fpclassify(x) >= FP_ZERO)
#define isnormal(x) (fpclassify(x) == FP_NORMAL)
#define signbit(x) __builtin_signbit((float)(x))

#define isgreater(x, y) __builtin_isgreater((float)(x), (float)(y))
#define isgreaterequal(x, y) __builtin_isgreaterequal((float)(x), (float)(y))
#define isless(x, y) __builtin_isless((float)(x), (float)(y))
#define islessequal(x, y) __builtin_islessequal((float)(x), (float)(y))
/*
 * __builtin_islessgreater is fcmp one, which the Host lowers like
 * System.Single inequality, true for NaN operands.
 */
static __inline int __udonlibc_islessgreaterf(float x, float y) {
  return fpclassify(x) != FP_NAN && fpclassify(y) != FP_NAN && x != y;
}
#define islessgreater(x, y) __udonlibc_islessgreaterf((float)(x), (float)(y))
#define isunordered(x, y) __builtin_isunordered((float)(x), (float)(y))

/* UnityEngineMathf externs. */
float acosf(float);
float asinf(float);
float atanf(float);
float atan2f(float, float);
float cosf(float);
float sinf(float);
float tanf(float);
float expf(float);
float exp2f(float); /* Mathf.Pow(2, x) */
float logf(float);
float log10f(float);
float log2f(float); /* Mathf.Log(x, 2) */
float powf(float, float);
float sqrtf(float);
float ceilf(float);
float floorf(float);
float fabsf(float);
/* Mathf.Round rounds halfway cases to even, as rintf and nearbyintf do. */
float rintf(float);
float nearbyintf(float);

/* Implemented in C. */
float truncf(float);
/* Rounds halfway cases away from zero. */
float roundf(float);
/* The fraction; the integral part goes to the pointer. */
float modff(float, float *);
float copysignf(float, float);
float fmaxf(float, float);
float fminf(float, float);
/* Not fused: a*b is rounded before c is added. */
float fmaf(float, float, float);
float fmodf(float, float);
float ldexpf(float, int);
float frexpf(float, int *);

#if __BSD_VISIBLE || __XSI_VISIBLE
#define M_E 2.7182818284590452354f
#define M_LOG2E 1.4426950408889634074f
#define M_LOG10E 0.43429448190325182765f
#define M_LN2 0.69314718055994530942f
#define M_LN10 2.30258509299404568402f
#define M_PI 3.14159265358979323846f
#define M_PI_2 1.57079632679489661923f
#define M_PI_4 0.78539816339744830962f
#define M_1_PI 0.31830988618379067154f
#define M_2_PI 0.63661977236758134308f
#define M_2_SQRTPI 1.12837916709551257390f
#define M_SQRT2 1.41421356237309504880f
#define M_SQRT1_2 0.70710678118654752440f
#endif

_END_STD_C

#endif /* _UDONLIBC_MATH_H_ */
