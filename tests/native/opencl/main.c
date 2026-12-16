#include "Device.h"

#include <stdint.h>
#include <stdio.h>

int32_t __vrc_native_host_initialize(void);
int32_t run_user_kernels(int32_t count, float alpha, float factor);
float user_kernel_result(int32_t index);

int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  FILE *input = fopen(argv[2], "rb");
  if (input == NULL)
    return 2;
  float arguments[3];
  size_t read = fread(arguments, sizeof(arguments[0]), 3, input);
  fclose(input);
  if (read != 3 || udonclNativeDeviceOpen(argv[1]) != 0)
    return 3;
  if (__vrc_native_host_initialize() != 0 ||
      run_user_kernels((int32_t)arguments[0], arguments[1], arguments[2]) !=
          0) {
    udonclNativeDeviceClose();
    return 4;
  }
  float output[32];
  for (int32_t index = 0; index < 32; ++index)
    output[index] = user_kernel_result(index);
  printf("virtual_frames=%u\n", udonclNativeDeviceVirtualFrames());
  udonclNativeDeviceClose();

  FILE *file = fopen(argv[3], "wb");
  if (file == NULL)
    return 5;
  size_t written = fwrite(output, sizeof(output[0]), 32, file);
  int closed = fclose(file);
  return written == 32 && closed == 0 ? 0 : 6;
}
