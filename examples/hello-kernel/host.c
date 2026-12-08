// Host-visible scalar exports for the generated Udon binding.
#include "hello_host.h"
#include <udoncl/export.h>
#include <udoncl/string.h>

/* The Unity library of these exports is the program hello_kernel; U# calls
 * them as SquarePlusOne and EchoString. */
UDONCL_PROGRAM("hello_kernel");

UDONCL_EXPORT
float square_plus_one(float value) {
  float square = 1.0f;
  for (int factor = 0; factor < 2; ++factor)
    square *= value;
  return hello_host_identity(square) + 1.0f;
}

UDONCL_EXPORT
udon_string_t echo_string(udon_string_t value) { return value; }
