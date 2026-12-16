#include <udoncl/export.h>

UDONCL_PROGRAM("host_libc_floorf");

float floorf(float);
float fmaxf(float, float);

UDONCL_EXPORT float floor_at_least(float value, float low) {
  return fmaxf(floorf(value), low);
}
