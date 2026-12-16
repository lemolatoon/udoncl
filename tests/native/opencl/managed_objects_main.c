#include "Device.h"
#include "Objects.h"

#include <stddef.h>
#include <stdio.h>

int32_t __vrc_native_host_initialize(void);
int32_t begin_text(uint32_t text);
int32_t update_array(uint32_t destination, uint32_t text);

static int exercise(void) {
  if (__vrc_native_host_initialize() != 0)
    return 1;
  uint16_t source[] = {0x5341, 0xd800, 0};
  const uint32_t input = __vrc_native_string_import(source, 3);
  const uint32_t other = __vrc_native_string_import(source, 3);
  if (!input || !other || input == other || begin_text(0) != 1 ||
      begin_text(input) != 0)
    return 2;
  source[0] = 0;
  int32_t destination[] = {INT32_MIN, -1, -1, -1, -1, -1, -1, -1};
  const uint32_t array = __vrc_native_i32_array_borrow(destination, 8);
  if (!array || update_array(array, other) != 3 ||
      update_array(0, input) != 3 || update_array(array, input) != 0)
    return 3;
  const int32_t expected[] = {INT32_MIN, 0x5341, 0xd800, 0,
                              0x4a,      0xdc00, 0,      -15};
  for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
    if (destination[i] != expected[i]) {
      fprintf(stderr, "word %zu: expected %d, received %d\n", i, expected[i],
              destination[i]);
      return 4;
    }
  }
  if (__vrc_native_i32_array_unborrow(array) != 0 ||
      __vrc_native_i32_array_unborrow(array) != -1)
    return 5;
  if (__vrc_native_host_initialize() != 0 || update_array(0, input) != 2)
    return 6;
  const uint32_t later = __vrc_native_string_import(source, 3);
  return later && later != input && later != other ? 0 : 7;
}

int main(int argc, char **argv) {
  if (argc != 2 || udonclNativeDeviceOpen(argv[1]) != 0)
    return 8;
  const int status = exercise();
  udonclNativeDeviceClose();
  return status;
}
