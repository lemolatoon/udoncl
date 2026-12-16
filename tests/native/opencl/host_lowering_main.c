#include "Device.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int32_t __vrc_native_host_initialize(void);
int32_t initialize(void);
int32_t run(int32_t input);
float read_result(int32_t index);
int32_t dispose(void);

int main(int argc, char **argv) {
  if (argc < 5 || udonclNativeDeviceOpen(argv[1]) != 0)
    return 1;
  if (__vrc_native_host_initialize() != 0) {
    udonclNativeDeviceClose();
    return 2;
  }
  FILE *output = fopen(argv[2], "wb");
  if (!output) {
    udonclNativeDeviceClose();
    return 3;
  }
  const int32_t words = (int32_t)strtol(argv[3], NULL, 10);
  int success = 1;
  for (int command = 4; command < argc && success; ++command) {
    int32_t status;
    int reads = 0;
    if (strcmp(argv[command], "initialize") == 0) {
      status = initialize();
    } else if (strcmp(argv[command], "dispose") == 0) {
      status = dispose();
    } else {
      char *end;
      long input = strtol(argv[command], &end, 10);
      if (*end != '\0') {
        success = 0;
        break;
      }
      status = run((int32_t)input);
      reads = status == 0;
    }
    success = fwrite(&status, sizeof(status), 1, output) == 1;
    for (int32_t index = 0; reads && index < words && success; ++index) {
      float value = read_result(index);
      success = fwrite(&value, sizeof(value), 1, output) == 1;
    }
  }
  int closed = fclose(output);
  udonclNativeDeviceClose();
  return success && closed == 0 ? 0 : 4;
}
