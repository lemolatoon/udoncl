// malloc, free, calloc and realloc over the static arena of UdonLibC::heap,
// whose size the Host sets with UDONLIBC_HEAP_BYTES. The block outlives each
// export, so Clang cannot elide an allocation.
#include <errno.h>
#include <stdlib.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("udonlibc_malloc");

static int *block;
static int block_count;

// Replaces the block with `count` ints 0 .. count - 1. Returns count, or
// -errno when the arena is exhausted.
UDONCL_EXPORT int allocate(int count) {
  free(block);
  block_count = 0;
  block = malloc((size_t)count * sizeof(int));
  if (!block)
    return -errno;
  for (int index = 0; index < count; ++index)
    block[index] = index;
  block_count = count;
  return count;
}

// Replaces the block with `count` zeroed ints. Returns how many are zero, or
// -errno.
UDONCL_EXPORT int zeroed(int count) {
  free(block);
  block_count = 0;
  block = calloc((size_t)count, sizeof(int));
  if (!block)
    return -errno;
  block_count = count;
  int zeros = 0;
  for (int index = 0; index < count; ++index)
    zeros += block[index] == 0;
  return zeros;
}

// Resizes the block to `count` ints, keeping its first ints. Returns count,
// or -errno and keeps the block.
UDONCL_EXPORT int grow(int count) {
  int *grown = realloc(block, (size_t)count * sizeof(int));
  if (!grown)
    return -errno;
  block = grown;
  block_count = count;
  return count;
}

// Returns the sum of the ints of the block.
UDONCL_EXPORT int sum(void) {
  int total = 0;
  for (int index = 0; index < block_count; ++index)
    total += block[index];
  return total;
}
