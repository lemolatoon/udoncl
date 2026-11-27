#include <udoncl/export.h>

UDONCL_PROGRAM("host_link_libraries");

/* Defined by the Host link libraries libm.mlir and round.mlir. */
float sqrtf(float);
float round_down(float);

UDONCL_EXPORT float root(float value) { return round_down(sqrtf(value)); }
