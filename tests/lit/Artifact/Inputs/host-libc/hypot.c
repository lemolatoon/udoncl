#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_hypot");

float sqrtf(float);
float floor_down(float);

UDONCL_EXPORT float hypot_floor(float x, float y) {
  return floor_down(sqrtf(x * x + y * y));
}
