// fmaf without a fused multiply-add: Udon has none, and the Host is compiled
// with -ffp-contract=off. a*b is rounded to float before c is added, so the
// result can differ from the correctly rounded a*b+c in the last place, and
// a*b can overflow or underflow where the exact sum would not.
#include <math.h>

float fmaf(float a, float b, float c) { return a * b + c; }
