/* Native file I/O. The compiled chat Host owns every model operation. */
#include "Arena.h"
#include "Device.h"

#include <stdint.h>
#include <stdio.h>

int32_t __vrc_native_host_initialize(void);
int32_t initialize(void);
int32_t dispose(void);
int32_t capture_logit_row(int32_t token_id, int32_t greedy,
                          int32_t select_next);
uint32_t logit_row_offset(void);

static float row[65536];

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: lfm2-logits ARTIFACT TOKENS LOGITS\n");
    return 2;
  }
  FILE *inputs = fopen(argv[2], "rb");
  FILE *outputs = fopen(argv[3], "wb");
  if (!inputs || !outputs) {
    if (inputs)
      fclose(inputs);
    if (outputs)
      fclose(outputs);
    return 3;
  }
  int32_t status = udonclNativeDeviceOpen(argv[1]);
  if (status != 0) {
    fprintf(stderr, "open Device failed (%d)\n", status);
    fclose(inputs);
    fclose(outputs);
    return 4;
  }
  status = __vrc_native_host_initialize();
  if (status == 0)
    status = initialize();
  int started = status == 0;
  unsigned position = 0;
  int32_t token_triplet[3];
  while (status == 0 && fread(token_triplet, sizeof(int32_t), 3, inputs) == 3) {
    int32_t chosen = capture_logit_row(token_triplet[0], token_triplet[1],
                                       token_triplet[2] >= 0);
    if (chosen < 0 || (token_triplet[2] >= 0 && chosen != token_triplet[2])) {
      fprintf(stderr, "position %u selected %d, expected %d\n", position,
              chosen, token_triplet[2]);
      status = 5;
      break;
    }
    if (__vrc_native_host_read_bytes(logit_row_offset(), row, sizeof(row)) ||
        fwrite(row, 1, sizeof(row), outputs) != sizeof(row)) {
      status = 6;
      break;
    }
    printf("position=%u selected=%d\n", position++, chosen);
    fflush(stdout);
  }
  if (ferror(inputs) || position != 28)
    status = 7;
  if (started) {
    int32_t release = dispose();
    if (status == 0)
      status = release;
  }
  udonclNativeDeviceClose();
  fclose(inputs);
  if (fclose(outputs) && status == 0)
    status = 8;
  if (status != 0)
    fprintf(stderr, "LFM2 failed after %u rows (%d)\n", position, status);
  return status != 0;
}
