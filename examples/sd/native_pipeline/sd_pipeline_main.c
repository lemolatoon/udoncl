/* Native file I/O for the AOT-compiled SD pipeline. */
#include "Arena.h"
#include "Device.h"
#include "Objects.h"
#include "sd_native_data.h"
#include "sd_pipeline.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int32_t __vrc_native_host_initialize(void);
int32_t native_sd_initialize(int32_t steps);
int32_t native_sd_tokenize(uint32_t prompt);
int32_t native_sd_encode(void);
int32_t native_sd_prepare_latents(uint32_t seed_low, uint32_t seed_high);
int32_t native_sd_begin_denoising(void);
int32_t native_sd_denoise(int32_t step);
int32_t native_sd_end_denoising(void);
int32_t native_sd_decode(void);
int32_t native_sd_dispose(void);
float native_sd_init_noise_sigma(void);
uint32_t native_sd_data_offset(int32_t kind);

static const char *directory;

static FILE *open_output(const char *name, const char *mode) {
  char path[1200];
  int count = snprintf(path, sizeof(path), "%s/%s", directory, name);
  if (count < 0 || (size_t)count >= sizeof(path))
    return NULL;
  return fopen(path, mode);
}

static int save(const char *name, int32_t data, uint32_t bytes) {
  void *buffer = malloc(bytes);
  if (!buffer)
    return 0;
  int ok = __vrc_native_host_read_bytes(native_sd_data_offset(data), buffer,
                                        bytes) == 0;
  FILE *file = ok ? open_output(name, "wb") : NULL;
  ok = file && fwrite(buffer, 1, bytes, file) == bytes;
  if (file && fclose(file))
    ok = 0;
  if (!ok)
    fprintf(stderr, "cannot write %s\n", name);
  free(buffer);
  return ok;
}

static int save_schedule(int32_t steps) {
  float timesteps[SD_MAX_STEPS];
  float sigmas[SD_MAX_STEPS + 1];
  if (__vrc_native_host_read_bytes(native_sd_data_offset(SD_NATIVE_TIMESTEPS),
                                   timesteps, sizeof(timesteps)) ||
      __vrc_native_host_read_bytes(native_sd_data_offset(SD_NATIVE_SIGMAS),
                                   sigmas, sizeof(sigmas)))
    return 0;
  FILE *schedule = open_output("schedule.txt", "w");
  if (!schedule)
    return 0;
  for (int32_t index = 0; index < steps; ++index)
    fprintf(schedule, "%d %a %.9g\n", (int)timesteps[index], sigmas[index],
            sigmas[index]);
  float initial = native_sd_init_noise_sigma();
  fprintf(schedule, "init_noise_sigma %a %.9g\n", initial, initial);
  int ok = !ferror(schedule);
  return fclose(schedule) == 0 && ok;
}

static double seconds(clock_t start) {
  return (double)(clock() - start) / CLOCKS_PER_SEC;
}

#define STEP(call, what)                                                       \
  do {                                                                         \
    int32_t status_ = (call);                                                  \
    if (status_) {                                                             \
      fprintf(stderr, "%s failed with status %d\n", what, status_);            \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static int run_pipeline(uint32_t prompt, uint64_t seed, int32_t steps) {
  char name[64];
  clock_t start = clock();

  STEP(native_sd_tokenize(prompt), "tokenize");
  if (!save("token_ids.bin", SD_NATIVE_TOKEN_IDS,
            SD_BATCH * SD_TOKENS * sizeof(int64_t)))
    return 1;
  STEP(native_sd_encode(), "text encoder");
  if (!save("hidden_states.bin", SD_NATIVE_CONTEXT,
            SD_CONTEXT_WORDS * sizeof(float)))
    return 1;
  printf("text encoder done at %.1f s\n", seconds(start));
  fflush(stdout);

  STEP(native_sd_prepare_latents((uint32_t)seed, (uint32_t)(seed >> 32)),
       "prepare latents");
  if (!save("noise.bin", SD_NATIVE_INITIAL_NOISE,
            SD_LATENT_WORDS * sizeof(float)) ||
      !save("latent_00.bin", SD_NATIVE_LATENTS,
            SD_LATENT_WORDS * sizeof(float)) ||
      !save_schedule(steps))
    return 1;

  STEP(native_sd_begin_denoising(), "unet session");
  for (int32_t step = 0; step < steps; ++step) {
    STEP(native_sd_denoise(step), "denoising step");
    snprintf(name, sizeof(name), "noise_pred_%02d.bin", step);
    if (!save(name, SD_NATIVE_NOISE_PREDICTION,
              SD_BATCH * SD_LATENT_WORDS * sizeof(float)))
      return 1;
    snprintf(name, sizeof(name), "latent_%02d.bin", step + 1);
    if (!save(name, SD_NATIVE_LATENTS, SD_LATENT_WORDS * sizeof(float)))
      return 1;
    printf("step %d/%d done at %.1f s\n", step + 1, steps, seconds(start));
    fflush(stdout);
  }
  STEP(native_sd_end_denoising(), "release unet");

  STEP(native_sd_decode(), "vae");
  if (!save("image.bin", SD_NATIVE_IMAGE, SD_IMAGE_WORDS * sizeof(float)))
    return 1;
  printf("ok seconds=%.1f\n", seconds(start));
  return 0;
}

int main(int argc, char **argv) {
  uint16_t units[1024];
  if (argc != 6) {
    fprintf(stderr,
            "usage: sd-pipeline-native ARTIFACT OUTPUT SEED STEPS PROMPT\n");
    return 2;
  }
  directory = argv[2];
  uint64_t seed = strtoull(argv[3], NULL, 10);
  int32_t steps = (int32_t)strtol(argv[4], NULL, 10);
  size_t length = strlen(argv[5]);
  if (steps < 1 || steps > SD_MAX_STEPS ||
      length > sizeof(units) / sizeof(units[0]))
    return 2;
  for (size_t index = 0; index < length; ++index)
    units[index] = (uint16_t)(unsigned char)argv[5][index];
  if (udonclNativeDeviceOpen(argv[1]))
    return 1;
  int32_t status = __vrc_native_host_initialize();
  uint32_t prompt =
      status ? 0 : __vrc_native_string_import(units, (int32_t)length);
  if (!prompt || (status = native_sd_initialize(steps))) {
    fprintf(stderr, "initialize failed with status %d\n", status);
    udonclNativeDeviceClose();
    return 1;
  }
  int result = run_pipeline(prompt, seed, steps);
  status = native_sd_dispose();
  if (status) {
    fprintf(stderr, "dispose failed with status %d\n", status);
    result = 1;
  }
  udonclNativeDeviceClose();
  return result;
}
