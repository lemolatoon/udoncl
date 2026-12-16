#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_sqrtf");

float sqrtf(float);

UDONCL_EXPORT float root(float value) { return sqrtf(value); }
