#include <stdint.h>
#include <stdlib.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_median");

static int compare_int32(const void *left, const void *right) {
  int32_t a = *(const int32_t *)left;
  int32_t b = *(const int32_t *)right;
  return (a > b) - (a < b);
}

UDONCL_EXPORT int32_t median_of_three(int32_t first, int32_t second,
                                      int32_t third) {
  int32_t values[] = {first, second, third};
  qsort(values, sizeof(values) / sizeof(values[0]), sizeof(values[0]),
        compare_int32);
  return values[1];
}
