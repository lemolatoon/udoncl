// Behavior of the UdonLibC malloc, free, calloc and realloc: Picolibc's
// nano-malloc over the static arena of the Host source heap.c, which
// tests/infrastructure/udonlibc_native.py compiles with
// UDONLIBC_HEAP_BYTES=4096. The chunk header is a size_t and chunks are aligned
// to max_align_t, so the sizes differ between the native build and the SPIR
// Host; the checks depend only on the arena size.
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "udonlibc_test.h"

#if UDONLIBC_HEAP_BYTES != 4096
#error "the malloc test expects UDONLIBC_HEAP_BYTES=4096"
#endif

static int filled(const unsigned char *bytes, size_t count,
                  unsigned char value) {
  for (size_t index = 0; index < count; ++index)
    if (bytes[index] != value)
      return 0;
  return 1;
}

static int aligned(const void *pointer) {
  return (uintptr_t)pointer % _Alignof(max_align_t) == 0;
}

static void allocation(void) {
  unsigned char *first = malloc(32);
  unsigned char *second = malloc(32);
  CHECK(first && second && first != second);
  CHECK(aligned(first) && aligned(second));
  // The blocks do not overlap.
  memset(first, 0x11, 32);
  memset(second, 0x22, 32);
  CHECK(filled(first, 32, 0x11) && filled(second, 32, 0x22));
  // A freed block is reused for a request of the same size.
  free(first);
  unsigned char *again = malloc(32);
  CHECK(again == first);
  CHECK(filled(second, 32, 0x22));
  free(again);
  free(second);
  // free(NULL) does nothing; malloc(0) returns a block that can be freed.
  free(NULL);
  void *empty = malloc(0);
  CHECK(empty != NULL);
  free(empty);
}

static void zeroed_allocation(void) {
  unsigned char *dirty = malloc(64);
  CHECK(dirty != NULL);
  memset(dirty, 0xaa, 64);
  free(dirty);
  // calloc returns zeroed memory, also where a freed block is reused.
  unsigned char *zeroed = calloc(8, 8);
  CHECK(zeroed == dirty);
  CHECK(zeroed && filled(zeroed, 64, 0));
  free(zeroed);
  // n * size overflows size_t.
  errno = 0;
  CHECK(calloc(SIZE_MAX / 2 + 1, 2) == NULL && errno == ENOMEM);
  errno = 0;
  CHECK(calloc(2, SIZE_MAX / 2 + 1) == NULL && errno == ENOMEM);
  void *none = calloc(0, 16);
  CHECK(none != NULL);
  free(none);
}

static void reallocation(void) {
  // realloc(NULL, n) is malloc(n).
  unsigned char *block = realloc(NULL, 16);
  CHECK(block != NULL);
  for (int index = 0; index < 16; ++index)
    block[index] = (unsigned char)index;
  // An allocation after the block keeps it from growing in place.
  void *fence = malloc(16);
  CHECK(fence != NULL);
  unsigned char *grown = realloc(block, 256);
  CHECK(grown != NULL);
  int kept = 1;
  for (int index = 0; index < 16; ++index)
    kept &= grown[index] == (unsigned char)index;
  CHECK(kept);
  // Shrinking keeps the block and its first bytes.
  unsigned char *shrunk = realloc(grown, 8);
  CHECK(shrunk == grown);
  kept = 1;
  for (int index = 0; index < 8; ++index)
    kept &= shrunk[index] == (unsigned char)index;
  CHECK(kept);
  // A request larger than the arena fails and keeps the block.
  errno = 0;
  CHECK(realloc(shrunk, UDONLIBC_HEAP_BYTES) == NULL && errno == ENOMEM);
  CHECK(shrunk[7] == 7);
  errno = 0;
  CHECK(realloc(shrunk, SIZE_MAX) == NULL && errno == ENOMEM);
  // realloc(p, 0) frees p and returns NULL.
  CHECK(realloc(shrunk, 0) == NULL);
  free(fence);
}

static void exhaustion(void) {
  errno = 0;
  CHECK(malloc(UDONLIBC_HEAP_BYTES) == NULL && errno == ENOMEM);
  errno = 0;
  CHECK(malloc(SIZE_MAX) == NULL && errno == ENOMEM);
  // Small blocks fill the arena until malloc returns NULL.
  enum { block_bytes = 64, capacity = UDONLIBC_HEAP_BYTES / block_bytes };
  static unsigned char *blocks[capacity + 1];
  int count = 0;
  errno = 0;
  while (count <= capacity && (blocks[count] = malloc(block_bytes)) != NULL) {
    memset(blocks[count], (count + 1) & 0xff, block_bytes);
    ++count;
  }
  CHECK(count > capacity / 2 && count < capacity);
  CHECK(errno == ENOMEM);
  int intact = 1;
  for (int index = 0; index < count; ++index)
    intact &= filled(blocks[index], block_bytes, (index + 1) & 0xff);
  CHECK(intact);
  // Freed blocks merge again: half of the arena fits in one block.
  for (int index = 0; index < count; ++index)
    free(blocks[index]);
  void *half = malloc(UDONLIBC_HEAP_BYTES / 2);
  CHECK(half != NULL);
  free(half);
}

int udonlibc_malloc_tests(udonlibc_test_failure *failure) {
  report = failure;
  allocation();
  zeroed_allocation();
  reallocation();
  exhaustion();
  return failures;
}
