// Behavior of the UdonLibC qsort, qsort_r, __bsd_qsort_r (the BSD qsort_r)
// and bsearch. Each sort is compared with an insertion sort of the same
// elements under the same comparator: random, sorted, reversed and constant
// arrays and arrays of few distinct values, of every count from 0 to 64 and
// of 1000 and 5000 elements, with element sizes of 1, 2, 3, 4, 8 and 12
// bytes, on an aligned and an unaligned base. The comparator orders the
// whole element, so equal elements have equal bytes and the sorted bytes
// are unique; a key-only comparator checks the order and the elements of an
// array of records.

// The GNU qsort_r.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>

#include "udonlibc_test.h"

void __bsd_qsort_r(void *base, size_t nmemb, size_t size, void *thunk,
                   int (*compar)(void *, const void *, const void *));

enum {
  MAX_COUNT = 5000,
  MAX_SIZE = 12,
};

// The element size of the byte comparators.
static size_t element_size;
static unsigned comparisons;

static uint32_t state;
static uint32_t next_random(void) {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

// Orders elements of element_size bytes as unsigned bytes, the first byte
// most significant.
static int compare_bytes(const void *a, const void *b) {
  ++comparisons;
  const unsigned char *x = a, *y = b;
  for (size_t i = 0; i < element_size; ++i)
    if (x[i] != y[i])
      return (x[i] > y[i]) - (x[i] < y[i]);
  return 0;
}

// compare_bytes in the GNU qsort_r order; a non-null thunk reverses the
// order.
static int compare_bytes_gnu(const void *a, const void *b, void *thunk) {
  int order = compare_bytes(a, b);
  return thunk ? -order : order;
}

// compare_bytes in the BSD qsort_r order.
static int compare_bytes_bsd(void *thunk, const void *a, const void *b) {
  return compare_bytes_gnu(a, b, thunk);
}

static int bytes_equal(const unsigned char *a, const unsigned char *b,
                       size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (a[i] != b[i])
      return 0;
  return 1;
}

// The reference: a stable insertion sort under `order`.
static void insertion_sort(unsigned char *base, size_t n, size_t size,
                           int (*order)(const void *, const void *, void *),
                           void *thunk) {
  unsigned char item[MAX_SIZE];
  for (size_t i = 1; i < n; ++i) {
    for (size_t k = 0; k < size; ++k)
      item[k] = base[i * size + k];
    size_t j = i;
    while (j > 0 && order(base + (j - 1) * size, item, thunk) > 0) {
      for (size_t k = 0; k < size; ++k)
        base[j * size + k] = base[(j - 1) * size + k];
      --j;
    }
    for (size_t k = 0; k < size; ++k)
      base[j * size + k] = item[k];
  }
}

enum pattern { RANDOM, SORTED, REVERSED, CONSTANT, FEW, PATTERNS };

// Fills n elements of `size` bytes with `pattern`.
static void fill(unsigned char *base, size_t n, size_t size,
                 enum pattern pattern) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t key;
    switch (pattern) {
    case RANDOM:
      key = next_random();
      break;
    case SORTED:
      key = (uint32_t)i;
      break;
    case REVERSED:
      key = (uint32_t)(n - i);
      break;
    case CONSTANT:
      key = 7;
      break;
    default:
      key = next_random() % 3;
      break;
    }
    // The key in the leading bytes, most significant first (a 1-byte
    // element keeps its low byte); random bytes after the key.
    for (size_t k = 0; k < size; ++k) {
      size_t shift = size >= 4 ? (k < 4 ? 24 - 8 * k : 0) : 8 * (size - 1 - k);
      base[i * size + k] =
          k < 4 ? (unsigned char)(key >> shift)
                : (pattern == RANDOM ? (unsigned char)next_random() : 0);
    }
  }
}

static unsigned char input[MAX_COUNT * MAX_SIZE + 4];
static unsigned char sorted[MAX_COUNT * MAX_SIZE + 4];
static unsigned char expected[MAX_COUNT * MAX_SIZE];

enum variant { QSORT, GNU, GNU_REVERSED, BSD, VARIANTS };

// Sorts n elements of `size` bytes at `offset` bytes into the arrays with
// `variant` and compares the result with the reference.
static void check_sort(size_t n, size_t size, enum pattern pattern,
                       size_t offset, enum variant variant) {
  element_size = size;
  fill(input, n, size, pattern);
  for (size_t i = 0; i < n * size; ++i) {
    sorted[offset + i] = input[i];
    expected[i] = input[i];
  }
  void *reversed = variant == GNU_REVERSED ? &element_size : NULL;
  insertion_sort(expected, n, size, compare_bytes_gnu, reversed);
  unsigned char *base = sorted + offset;
  comparisons = 0;
  switch (variant) {
  case QSORT:
    qsort(base, n, size, compare_bytes);
    break;
  case GNU:
  case GNU_REVERSED:
    qsort_r(base, n, size, compare_bytes_gnu, reversed);
    break;
  default:
    __bsd_qsort_r(base, n, size, NULL, compare_bytes_bsd);
    break;
  }
  CHECK(bytes_equal(base, expected, n * size));
  // At most a small multiple of n log2 n comparisons, so no pattern takes
  // the quadratic path (a short array is insertion sorted).
  size_t log = 1;
  while ((size_t)1 << log < n)
    ++log;
  CHECK(n < 7 || comparisons <= 4 * n * log + 64);
}

static void sorts(void) {
  static const size_t sizes[] = {1, 2, 3, 4, 8, 12};
  for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; ++s)
    for (int pattern = 0; pattern < PATTERNS; ++pattern)
      for (size_t n = 0; n <= 64; ++n)
        for (int variant = 0; variant < VARIANTS; ++variant)
          check_sort(n, sizes[s], pattern, 0, variant);
  // Large arrays.
  for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; ++s)
    for (int pattern = 0; pattern < PATTERNS; ++pattern) {
      check_sort(1000, sizes[s], pattern, 0, QSORT);
      check_sort(MAX_COUNT, sizes[s], pattern, 0, QSORT);
    }
  check_sort(MAX_COUNT, 4, RANDOM, 0, BSD);
  check_sort(MAX_COUNT, 4, FEW, 0, GNU_REVERSED);
  // An unaligned base swaps bytes even for 4- and 8-byte elements.
  for (size_t offset = 1; offset < 4; ++offset) {
    check_sort(200, 4, RANDOM, offset, QSORT);
    check_sort(200, 8, RANDOM, offset, QSORT);
    check_sort(200, 12, FEW, offset, GNU);
  }
}

struct record {
  int key;
  int index;
};

static int compare_keys(const void *a, const void *b) {
  int x = ((const struct record *)a)->key;
  int y = ((const struct record *)b)->key;
  return (x > y) - (x < y);
}

// A comparator that orders only part of the element: the keys are sorted
// and the records are a permutation of the input.
static void records(void) {
  static struct record items[MAX_COUNT];
  static unsigned char seen[MAX_COUNT];
  for (int round = 0; round < 3; ++round) {
    size_t n = round == 0 ? 50 : round == 1 ? 777 : MAX_COUNT;
    for (size_t i = 0; i < n; ++i) {
      items[i].key = (int)(next_random() % 41) - 20;
      items[i].index = (int)i;
      seen[i] = 0;
    }
    qsort(items, n, sizeof items[0], compare_keys);
    int ordered = 1, permutation = 1;
    for (size_t i = 0; i < n; ++i) {
      if (i > 0 && items[i - 1].key > items[i].key)
        ordered = 0;
      size_t index = (size_t)items[i].index;
      if (index >= n || seen[index])
        permutation = 0;
      else
        seen[index] = 1;
    }
    CHECK(ordered);
    CHECK(permutation);
  }
}

static int compare_ints(const void *a, const void *b) {
  int x = *(const int *)a, y = *(const int *)b;
  return (x > y) - (x < y);
}

// Extreme values, which a comparator that subtracts would overflow.
static void integers(void) {
  int values[] = {0,          -2147483647 - 1, 2147483647, -1, 1,
                  2147483647, -2147483647 - 1, 5,          -5};
  int want[] = {-2147483647 - 1, -2147483647 - 1, -5, -1, 0, 1, 5,
                2147483647,      2147483647};
  qsort(values, 9, sizeof values[0], compare_ints);
  int same = 1;
  for (int i = 0; i < 9; ++i)
    same &= values[i] == want[i];
  CHECK(same);
}

static int compare_key_int(const void *key, const void *element) {
  ++comparisons;
  return compare_ints(key, element);
}

static void searches(void) {
  static int values[1000];
  for (int i = 0; i < 1000; ++i)
    values[i] = 3 * i - 900;
  int found = 1, missing = 1;
  for (int key = -905; key < 2105; ++key) {
    comparisons = 0;
    int *hit = bsearch(&key, values, 1000, sizeof values[0], compare_key_int);
    if ((key + 900) % 3 == 0 && key >= -900 && key <= 2097)
      found &= hit == &values[(key + 900) / 3];
    else
      missing &= hit == NULL;
    // A binary search: at most 10 comparisons for 1000 elements.
    CHECK(comparisons <= 10);
  }
  CHECK(found);
  CHECK(missing);
  int key = 0;
  // No elements, or elements of no size: nothing is compared.
  comparisons = 0;
  CHECK(bsearch(&key, values, 0, sizeof values[0], compare_key_int) == NULL);
  CHECK(bsearch(&key, values, 5, 0, compare_key_int) == NULL);
  CHECK(comparisons == 0);
  key = -900;
  CHECK(bsearch(&key, values, 1, sizeof values[0], compare_key_int) ==
        &values[0]);
  key = 2097;
  CHECK(bsearch(&key, values, 1000, sizeof values[0], compare_key_int) ==
        &values[999]);
}

int udonlibc_sort_tests(udonlibc_test_failure *failure) {
  report = failure;
  failures = 0;
  state = 12345;
  sorts();
  records();
  integers();
  searches();
  return failures;
}
