/* A two-dimensional constant float table read at a constant row and a
 * run-time column: clang steps the row as an i8 GEP of 16 bytes. No OpenCL. */
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_constant_rows");

/* Two rows of four sites. */
static const float sites[2][4] = {{0.0f, 1.5f, 2.5f, 3.5f},
                                  {10.0f, 11.5f, 12.5f, 13.5f}};
static float result[2];

UDONCL_EXPORT int initialize(void) { return 0; }

/* result = the sites of column `column & 3` of both rows. */
UDONCL_EXPORT int run(int column) {
  result[0] = sites[0][column & 3];
  result[1] = sites[1][column & 3];
  return 0;
}

UDONCL_EXPORT float read_result(int index) { return result[index & 1]; }

UDONCL_EXPORT int dispose(void) { return 0; }
