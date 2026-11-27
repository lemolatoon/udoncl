/* A two-iteration loop over the rows of a constant table: clang emits its
 * latch as `icmp eq %row, 0`, which continues the loop while the index equals
 * its start. No OpenCL. */
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_two_rows");

static const float table[2][4] = {
    {0.5f, 1.5f, 2.5f, 3.5f},
    {10.5f, 11.5f, 12.5f, 13.5f},
};
static float result[2];

UDONCL_EXPORT int initialize(void) { return 0; }

/* result[row] = table[row][column & 3] * column for both rows. */
UDONCL_EXPORT int run(int column) {
  unsigned row;
  unsigned at = (unsigned)column & 3u;
  for (row = 0; row < 2u; ++row)
    result[row] = table[row][at] * (float)column;
  return 0;
}

UDONCL_EXPORT float read_result(int index) { return result[index & 1]; }

UDONCL_EXPORT int dispose(void) { return 0; }
