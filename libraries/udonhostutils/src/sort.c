// Typed sorts of UdonHostUtils (<udonhost/sort.h>).
//
// The Udon (SPIR) build sorts int32_t values with System.Array.Sort on the
// raw heap through the extern stub __udonhost_sort_int32_words
// (src/sort.mlir, the link library udonhostutils-sort.mlirbc). A native
// build has no raw heap (<udoncl/raw_memory.h> exists only for SPIR), so it
// sorts with a heap sort in C; the native tests check it and the float
// sort, which is the same C in both builds.
#include <udonhost/sort.h>

#if defined(__clang__) && defined(__SPIR__)
#include <udoncl/raw_memory.h>

// System.Array.Sort(words, index, count): sorts the elements of words from
// index on (src/sort.mlir).
void __udonhost_sort_int32_words(udon_int32_array_t words, int32_t index,
                                 int32_t count);

void udonSortInt32(int32_t *values, int32_t count) {
  // Array.Sort throws for a negative count.
  if (count > 1)
    __udonhost_sort_int32_words(udonRawMemoryArray(),
                                udonRawMemoryWordIndex(values), count);
}
#else
// Moves values[root] down the max-heap values[0, end).
static void sift_down(int32_t *values, int32_t root, int32_t end) {
  // root < end / 2 keeps 2 * root + 1 from overflowing.
  while (root < end / 2) {
    int32_t child = 2 * root + 1;
    if (child + 1 < end && values[child] < values[child + 1])
      ++child;
    if (values[root] >= values[child])
      return;
    int32_t value = values[root];
    values[root] = values[child];
    values[child] = value;
    root = child;
  }
}

void udonSortInt32(int32_t *values, int32_t count) {
  for (int32_t root = count / 2 - 1; root >= 0; --root)
    sift_down(values, root, count);
  for (int32_t end = count - 1; end > 0; --end) {
    int32_t value = values[0];
    values[0] = values[end];
    values[end] = value;
    sift_down(values, 0, end);
  }
}
#endif

// The bits of a float, which may alias it.
typedef int32_t __attribute__((may_alias)) float_bits;

// Maps the bits of a float that is not NaN to an int32_t in the same order,
// and back: a negative pattern (sign bit set) has its other bits inverted,
// so larger magnitudes become smaller values and -0.0 becomes -1, just
// below +0.0.
static int32_t order_bits(int32_t bits) {
  return bits < 0 ? bits ^ 0x7fffffff : bits;
}

void udonSortFloat(float *values, int32_t count) {
  float_bits *bits = (float_bits *)(void *)values;
  // Move the numbers to the front, mapped; the NaNs, whose magnitude bits
  // are above those of infinity, end up behind them with their bits kept.
  int32_t numbers = 0;
  for (int32_t index = 0; index < count; ++index) {
    int32_t value = bits[index];
    if ((value & 0x7fffffff) > 0x7f800000)
      continue;
    bits[index] = bits[numbers];
    bits[numbers++] = order_bits(value);
  }
  udonSortInt32((int32_t *)bits, numbers);
  for (int32_t index = 0; index < numbers; ++index)
    bits[index] = order_bits(bits[index]);
}
