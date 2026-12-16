#include "Arena.h"
#include "Device.h"
#include <stdio.h>
#include <stdlib.h>

int32_t __vrc_native_host_initialize(void);
int32_t fixture_run(int32_t count);
uint32_t native_onnx_input_bytes(uint32_t ordinal);
uint32_t native_onnx_input_offset(uint32_t ordinal);
uint32_t native_onnx_output_bytes(uint32_t ordinal);
uint32_t native_onnx_output_offset(uint32_t ordinal);

static int read_input(uint32_t index, const char *path) {
  uint32_t bytes = native_onnx_input_bytes(index);
  if (!bytes)
    return 0;
  void *data = malloc(bytes);
  if (!data)
    return 0;
  FILE *stream = fopen(path, "rb");
  int ok = stream && fread(data, 1, bytes, stream) == bytes &&
           fgetc(stream) == EOF && !ferror(stream) &&
           __vrc_native_host_write_bytes(native_onnx_input_offset(index), data,
                                         bytes) == 0;
  if (stream)
    fclose(stream);
  free(data);
  return ok;
}

static int write_output(const char *path) {
  uint32_t bytes = native_onnx_output_bytes(0);
  if (!bytes)
    return 0;
  void *data = malloc(bytes);
  if (!data)
    return 0;
  int ok = __vrc_native_host_read_bytes(native_onnx_output_offset(0), data,
                                        bytes) == 0;
  FILE *stream = ok ? fopen(path, "wb") : NULL;
  ok = stream && fwrite(data, 1, bytes, stream) == bytes;
  if (stream && fclose(stream))
    ok = 0;
  free(data);
  return ok;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: udoncl-native-onnx ARTIFACT OUTPUT INPUT...\n");
    return 2;
  }
  if (udonclNativeDeviceOpen(argv[1]))
    return 3;
  int32_t status = __vrc_native_host_initialize();
  if (!status) {
    for (int i = 3; i < argc; ++i)
      if (!read_input((uint32_t)(i - 3), argv[i])) {
        fprintf(stderr, "invalid ONNX input file %s\n", argv[i]);
        status = -1;
        break;
      }
  }
  if (!status && native_onnx_input_bytes((uint32_t)(argc - 3))) {
    fprintf(stderr, "missing ONNX input files\n");
    status = -1;
  }
  if (!status)
    status = fixture_run(1);
  if (status)
    fprintf(stderr, "Native ONNX Host failed with status %d\n", status);
  else if (!write_output(argv[2])) {
    fprintf(stderr, "cannot write ONNX output %s\n", argv[2]);
    status = -1;
  }
  udonclNativeDeviceClose();
  return status ? 1 : 0;
}
