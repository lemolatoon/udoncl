#include "FixtureABI.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

int32_t udonclNativeDeviceOpen(const char *artifact_directory);
void udonclNativeDeviceClose(void);
int32_t __vrc_native_host_initialize(void);
static int nonnegative_integer(const char *text, int32_t *value) {
  char *end;
  errno = 0;
  const long parsed = strtol(text, &end, 10);
  if (errno || end == text || *end || parsed < 0 || parsed > INT32_MAX)
    return 0;
  *value = (int32_t)parsed;
  return 1;
}

static int load_input(const char *path, int32_t port) {
  FILE *input = fopen(path, "rb");
  if (!input) {
    perror(path);
    return 0;
  }
  int success = 0;
  for (int32_t index = 0; index < INT32_MAX; ++index) {
    uint32_t value;
    const size_t bytes = fread(&value, 1, sizeof(value), input);
    if (bytes == 0 && feof(input)) {
      success = index != 0;
      break;
    }
    if (bytes != sizeof(value) || fixture_set_input(port, index, value) != 0)
      break;
  }
  if (fclose(input) != 0)
    success = 0;
  if (!success)
    fprintf(stderr, "Cannot load fixture input %s at port %d\n", path, port);
  return success;
}

static int store_output(const char *path, int32_t count) {
  FILE *output = fopen(path, "wb");
  if (!output) {
    perror(path);
    return 0;
  }
  int success = 1;
  for (int32_t index = 0; index < count; ++index) {
    const uint32_t value = fixture_get_output(index);
    if (fwrite(&value, sizeof(value), 1, output) != 1) {
      success = 0;
      break;
    }
  }
  if (fclose(output) != 0)
    success = 0;
  if (!success)
    fprintf(stderr, "Cannot write fixture output %s\n", path);
  return success;
}

int main(int argc, char **argv) {
  int32_t count, output_count;
  if (argc < 6 || !nonnegative_integer(argv[2], &count) ||
      !nonnegative_integer(argv[4], &output_count) || output_count == 0) {
    fputs("Usage: fixture artifact-directory count output-file output-count "
          "input-file [input-file ...]\n",
          stderr);
    return 2;
  }
  int32_t status = udonclNativeDeviceOpen(argv[1]);
  if (status != 0) {
    fprintf(stderr, "Opening Native Device artifact failed (%d)\n", status);
    return 1;
  }
  status = __vrc_native_host_initialize();
  if (status == 0) {
    for (int i = 5; i < argc; ++i) {
      if (!load_input(argv[i], i - 5)) {
        udonclNativeDeviceClose();
        return 1;
      }
    }
    status = fixture_run(count);
    if (status != 0)
      fprintf(stderr, "Fixture execution failed (%d)\n", status);
  } else {
    fprintf(stderr, "Native Host initialization failed (%d)\n", status);
  }
  const int success = status == 0 && store_output(argv[3], output_count);
  udonclNativeDeviceClose();
  return success ? 0 : 1;
}
