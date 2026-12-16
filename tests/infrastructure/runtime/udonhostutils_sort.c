// Behavior of the typed sorts of UdonHostUtils (<udonhost/sort.h>). Natively
// udonSortInt32 is a heap sort in C; the Udon build calls System.Array.Sort
// on the raw heap instead. udonSortFloat maps the bits of the floats to
// int32_t values in the same order, sorts them with udonSortInt32 and maps
// them back, so its order and its NaN placement are those of both builds.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <udonhost/sort.h>

#include "udonhostutils_test.h"

enum { max_count = 64 };

// A small linear congruential generator, so the arrays do not depend on the
// C library's rand.
static uint32_t state = 12345;

static uint32_t next(void) {
  state = state * 1664525u + 1013904223u;
  return state;
}

static int compare_int32(const void *a, const void *b) {
  int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
  return (x > y) - (x < y);
}

static int sorted_int32(const int32_t *values, int32_t count) {
  for (int32_t index = 1; index < count; ++index)
    if (values[index - 1] > values[index])
      return 0;
  return 1;
}

// Sorts `count` values with udonSortInt32 and with qsort and compares the
// results. The element after the range stays.
static int sorts_int32(const int32_t *input, int32_t count) {
  int32_t values[max_count + 1], expected[max_count];
  memcpy(values, input, (size_t)count * sizeof(int32_t));
  memcpy(expected, input, (size_t)count * sizeof(int32_t));
  values[count] = 0x5a5a5a5a;
  udonSortInt32(values, count);
  qsort(expected, (size_t)count, sizeof(int32_t), compare_int32);
  return sorted_int32(values, count) &&
         memcmp(values, expected, (size_t)count * sizeof(int32_t)) == 0 &&
         values[count] == 0x5a5a5a5a;
}

static void check_int32(void) {
  // Nothing to sort.
  udonSortInt32(NULL, 0);
  int32_t one[1] = {7};
  udonSortInt32(one, 1);
  CHECK(one[0] == 7);
  int32_t two[2] = {2, 1};
  udonSortInt32(two, -1);
  CHECK(two[0] == 2 && two[1] == 1);
  udonSortInt32(two, 2);
  CHECK(two[0] == 1 && two[1] == 2);

  int32_t fixed[] = {5, -3, INT32_MAX, 0, INT32_MIN, -3, 5, 1, -1, 0};
  CHECK(sorts_int32(fixed, (int32_t)(sizeof fixed / sizeof fixed[0])));
  int32_t values[max_count];
  for (int32_t count = 0; count <= max_count; ++count) {
    for (int32_t index = 0; index < count; ++index)
      // Full-range values, and small ones with duplicates.
      values[index] = count % 2 ? (int32_t)next() : (int32_t)(next() % 7u) - 3;
    CHECK(sorts_int32(values, count));
  }
  // Already sorted and reversed input.
  for (int32_t index = 0; index < max_count; ++index)
    values[index] = index - 20;
  CHECK(sorts_int32(values, max_count));
  for (int32_t index = 0; index < max_count; ++index)
    values[index] = 20 - index;
  CHECK(sorts_int32(values, max_count));
  // A range in the middle of an array.
  int32_t middle[6] = {9, 8, 3, 1, 2, 0};
  udonSortInt32(middle + 2, 3);
  CHECK(middle[0] == 9 && middle[1] == 8 && middle[2] == 1 && middle[3] == 2 &&
        middle[4] == 3 && middle[5] == 0);
}

static uint32_t bits_of(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof bits);
  return bits;
}

static float float_of(uint32_t bits) {
  float value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

static int is_nan(uint32_t bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }

// The total order of floats that are not NaN: -inf < ... < -0.0 < +0.0 <
// ... < +inf.
static int float_before_or_equal(uint32_t a, uint32_t b) {
  int32_t x = (int32_t)a, y = (int32_t)b;
  if (x < 0)
    x ^= 0x7fffffff;
  if (y < 0)
    y ^= 0x7fffffff;
  return x <= y;
}

static int compare_bits(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

// Sorts `count` floats given by their bits and checks the result: the
// values that are not NaN come first in the total order, then the NaNs with
// their bits unchanged; the result is a permutation of the input, and the
// element after the range stays.
static int sorts_float(const uint32_t *input, int32_t count) {
  float values[max_count + 1];
  uint32_t before[max_count], after[max_count];
  int32_t nans = 0;
  for (int32_t index = 0; index < count; ++index) {
    values[index] = float_of(input[index]);
    before[index] = input[index];
    nans += is_nan(input[index]);
  }
  values[count] = 1234.5f;
  udonSortFloat(values, count);
  for (int32_t index = 0; index < count; ++index)
    after[index] = bits_of(values[index]);
  for (int32_t index = 0; index < count; ++index)
    if (is_nan(after[index]) != (index >= count - nans))
      return 0;
  for (int32_t index = 1; index < count - nans; ++index)
    if (!float_before_or_equal(after[index - 1], after[index]))
      return 0;
  qsort(before, (size_t)count, sizeof(uint32_t), compare_bits);
  qsort(after, (size_t)count, sizeof(uint32_t), compare_bits);
  return memcmp(before, after, (size_t)count * sizeof(uint32_t)) == 0 &&
         values[count] == 1234.5f;
}

static void check_float(void) {
  udonSortFloat(NULL, 0);
  float one[1] = {-2.5f};
  udonSortFloat(one, 1);
  CHECK(one[0] == -2.5f);
  float two[2] = {2.0f, 1.0f};
  udonSortFloat(two, -1);
  CHECK(two[0] == 2.0f && two[1] == 1.0f);

  // -0.0 sorts before +0.0.
  float zeros[6] = {0.0f, -0.0f, 1.0f, -1.0f, -0.0f, 0.0f};
  udonSortFloat(zeros, 6);
  CHECK(zeros[0] == -1.0f && bits_of(zeros[1]) == 0x80000000u &&
        bits_of(zeros[2]) == 0x80000000u && bits_of(zeros[3]) == 0 &&
        bits_of(zeros[4]) == 0 && zeros[5] == 1.0f);

  // The infinities are at the ends of the numbers, and NaNs of either sign
  // and any payload come last with their bits kept.
  uint32_t fixed[] = {
      0x7fc00000u, // quiet NaN
      0x3f800000u, // 1.0
      0xff800000u, // -infinity
      0xffc00001u, // negative NaN with a payload
      0x00000001u, // the smallest subnormal
      0x7f800000u, // +infinity
      0x80000001u, // the negative smallest subnormal
      0x7f800001u, // signaling NaN
      0xbf800000u, // -1.0
      0x7f7fffffu, // the largest finite float
      0x80000000u, // -0.0
      0x00000000u, // +0.0
  };
  int32_t count = (int32_t)(sizeof fixed / sizeof fixed[0]);
  CHECK(sorts_float(fixed, count));
  float values[16];
  for (int32_t index = 0; index < count; ++index)
    values[index] = float_of(fixed[index]);
  udonSortFloat(values, count);
  CHECK(bits_of(values[0]) == 0xff800000u &&
        bits_of(values[1]) == 0xbf800000u &&
        bits_of(values[2]) == 0x80000001u &&
        bits_of(values[3]) == 0x80000000u && bits_of(values[4]) == 0 &&
        bits_of(values[5]) == 1 && bits_of(values[6]) == 0x3f800000u &&
        bits_of(values[7]) == 0x7f7fffffu && bits_of(values[8]) == 0x7f800000u);
  CHECK(is_nan(bits_of(values[9])) && is_nan(bits_of(values[10])) &&
        is_nan(bits_of(values[11])));

  // Random bit patterns (with NaNs) and random small values.
  uint32_t bits[max_count];
  for (int32_t size = 0; size <= max_count; ++size) {
    for (int32_t index = 0; index < size; ++index) {
      uint32_t random = next();
      bits[index] = size % 2
                        ? random
                        : bits_of((float)((int32_t)(random % 9u) - 4) / 4.0f);
    }
    CHECK(sorts_float(bits, size));
  }
  // Only NaNs.
  uint32_t nans[3] = {0xffffffffu, 0x7fc00000u, 0x7f800001u};
  CHECK(sorts_float(nans, 3));
}

int udonhostutils_sort_tests(udonhostutils_test_failure *failure) {
  report = failure;
  check_int32();
  check_float();
  return failures;
}
