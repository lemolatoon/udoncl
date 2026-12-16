// The typed sorts of <udonhost/sort.h> on Host memory. SORT_FLOAT selects
// the float sort, which sorts through udonSortInt32.
#include <udoncl/export.h>
#include <udonhost/sort.h>

UDONCL_PROGRAM("udonhostutils_sort");

#ifdef SORT_FLOAT
static float values[8] = {3.5f, -1.0f, 0.0f, -0.0f, 2.0f, -8.0f, 1.0f, 0.5f};

// Sorts the first `count` values and returns the smallest one.
UDONCL_EXPORT float sort_values(int32_t count) {
  udonSortFloat(values, count);
  return values[0];
}
#else
static int32_t values[8] = {3, -1, 4, 1, -5, 9, 2, -6};

// Sorts the first `count` values and returns the smallest one.
UDONCL_EXPORT int32_t sort_values(int32_t count) {
  udonSortInt32(values, count);
  return values[0];
}
#endif
