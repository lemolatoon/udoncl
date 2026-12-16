/* A constant float table read at a constant offset plus a run-time index:
 * clang adds the constant as an i8 GEP of 16 bytes to the four-byte element
 * GEP of the index. No OpenCL. */
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_constant_table");

/* Two rows of four sites, flat. */
static const float sites[8] = {0.0f,  1.5f,  2.5f,  3.5f,
                               10.0f, 11.5f, 12.5f, 13.5f};
static float result[2];

UDONCL_EXPORT int initialize(void) { return 0; }

/* result = the sites of column `column & 3` of both rows. */
UDONCL_EXPORT int run(int column) {
  result[0] = sites[column & 3];
  result[1] = sites[4 + (column & 3)];
  return 0;
}

UDONCL_EXPORT float read_result(int index) { return result[index & 1]; }

UDONCL_EXPORT int dispose(void) { return 0; }
