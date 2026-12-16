#include "Device.h"
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int32_t __vrc_native_host_initialize(void);
int32_t initialize(void);
int32_t run(void);
int32_t dispose(void);
int32_t fixture_read_image(void);
uint32_t fixture_get_output(int32_t index);

static int succeeded(int32_t status, const char *step) {
  if (status != 0)
    fprintf(stderr, "%s failed (%d)\n", step, status);
  return status == 0;
}

static int write_image(const char *path, int32_t count) {
  FILE *file = fopen(path, "wb");
  if (!file) {
    perror(path);
    return 0;
  }
  int success = 1;
  for (int32_t index = 0; index < count; ++index) {
    const uint32_t word = fixture_get_output(index);
    if (fwrite(&word, sizeof(word), 1, file) != 1) {
      success = 0;
      break;
    }
  }
  return fclose(file) == 0 && success;
}

int main(int argc, char **argv) {
  if (argc != 5 || argv[2][0] != '1' || argv[2][1] != '\0')
    return 2;
  char *end = NULL;
  errno = 0;
  const long words = strtol(argv[4], &end, 10);
  if (errno || end == argv[4] || *end || words <= 0 || words > INT32_MAX)
    return 2;
  if (!succeeded(udonclNativeDeviceOpen(argv[1]), "open Native artifact"))
    return 1;
  int success =
      succeeded(__vrc_native_host_initialize(), "initialize Native Host") &&
      succeeded(initialize(), "initialize VAE");
  if (success) {
    success = succeeded(run(), "run VAE") &&
              succeeded(fixture_read_image(), "read VAE output");
    success = succeeded(dispose(), "dispose VAE") && success;
  }
  if (success)
    success = write_image(argv[3], (int32_t)words);
  udonclNativeDeviceClose();
  return success ? 0 : 1;
}
