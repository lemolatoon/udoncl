#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/export.h>
#include <udoncl/raw_memory.h>

UDONCL_PROGRAM("host_libc_raw_sort");

void sortInt32Range(udon_int32_array_t array, int32_t index, int32_t length);

static int32_t values[4] = {3, 1, 4, 2};

UDONCL_EXPORT int32_t heap_words(void) {
  return udonInt32ArrayLength(udonRawMemoryArray());
}

UDONCL_EXPORT int32_t sort_values(int32_t count) {
  sortInt32Range(udonRawMemoryArray(), udonRawMemoryWordIndex(values), count);
  return values[0] + values[3];
}
