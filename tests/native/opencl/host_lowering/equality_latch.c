/* Loops whose latch compares the index with `!=`: clang ends each with an
 * `icmp eq` of the incremented index and the bound that exits the loop. No
 * OpenCL. */
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_equality_latch");

#define COUNT 16

static int values[COUNT];
static float result[2];

UDONCL_EXPORT int initialize(void) { return 0; }

/* values[i] = seed + i, then result = {the sum of values, values[15]}. */
UDONCL_EXPORT int run(int seed) {
  int index = 0;
  int sum = 0;
  do {
    values[index] = seed + index;
    ++index;
  } while (index != COUNT);
  for (index = 0; index != COUNT; ++index)
    sum += values[index];
  result[0] = (float)sum;
  result[1] = (float)values[COUNT - 1];
  return 0;
}

UDONCL_EXPORT float read_result(int index) { return result[index & 1]; }

UDONCL_EXPORT int dispose(void) { return 0; }
