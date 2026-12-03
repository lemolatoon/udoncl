/* Runs the SD 1.5 pipeline of sd_pipeline.c natively
 * (tests/boundary/onnx_native_host.h) and writes what it computed.
 *
 * usage: sd-pipeline-native TEXT_ENCODER UNET VAE OUTPUT SEED STEPS PROMPT
 *
 * TEXT_ENCODER, UNET and VAE are the model files of the three models of the
 * ONNX Host library (examples/sd/native_pipeline/run_pipeline.py writes
 * them); PROMPT is ASCII. OUTPUT receives, as little-endian words:
 * token_ids.bin (int64 2 x 77), hidden_states.bin (2 x 77 x 768),
 * noise.bin (the unscaled initial noise), latent_00.bin (the initial
 * latent) and latent_NN.bin after step NN, noise_pred_NN.bin (the UNet's
 * 2 x 4 x 64 x 64 output of step NN), image.bin (1 x 3 x 512 x 512 in
 * [-1, 1]) and schedule.txt (the timesteps, sigmas and init_noise_sigma).
 * Progress goes to stdout. */
#include "onnx_native_host.h"
#include "sd_pipeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The native udon_string_t of udoncl/string.h. */
static udon_string_native_t strings[4];
static int32_t string_count;

udon_string_t udonStringFromUtf16(const uint16_t *units, int32_t count) {
  udon_string_native_t *value = &strings[string_count++ % 4];
  value->data = units;
  value->length = count;
  return value;
}

static char directory[1024];
static float image[SD_IMAGE_WORDS];
static float context_words[SD_CONTEXT_WORDS];
static uint16_t prompt_units[1024];

static int save(const char *name, const void *data, size_t bytes) {
  char path[1200];
  FILE *file;
  snprintf(path, sizeof(path), "%s/%s", directory, name);
  file = fopen(path, "wb");
  if (!file || fwrite(data, 1, bytes, file) != bytes) {
    fprintf(stderr, "cannot write %s\n", path);
    if (file)
      fclose(file);
    return 0;
  }
  return fclose(file) == 0;
}

static double seconds(clock_t start) {
  return (double)(clock() - start) / CLOCKS_PER_SEC;
}

#define STEP(call, what)                                                       \
  do {                                                                         \
    udononnxStatus_t status_ = (call);                                         \
    if (status_ != UDONONNX_STATUS_SUCCESS) {                                  \
      fprintf(stderr, "%s failed with status %d\n", what, (int)status_);       \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main(int argc, char **argv) {
  const char *models[3];
  char name[64];
  uint64_t seed;
  int32_t steps, step, index, length;
  clock_t start = clock();
  FILE *schedule;
  if (argc != 8) {
    fprintf(stderr, "usage: sd-pipeline-native TEXT_ENCODER UNET VAE OUTPUT "
                    "SEED STEPS PROMPT\n");
    return 2;
  }
  models[0] = argv[1];
  models[1] = argv[2];
  models[2] = argv[3];
  snprintf(directory, sizeof(directory), "%s", argv[4]);
  seed = strtoull(argv[5], 0, 10);
  steps = (int32_t)strtol(argv[6], 0, 10);
  length = (int32_t)strlen(argv[7]);
  if (length > (int32_t)(sizeof(prompt_units) / sizeof(prompt_units[0]))) {
    fprintf(stderr, "prompt too long\n");
    return 2;
  }
  for (index = 0; index < length; ++index)
    prompt_units[index] = (uint16_t)(unsigned char)argv[7][index];
  if (onnxNativeHostLoadModels(models, 3) != 0)
    return 1;

  STEP(sd_initialize(steps), "initialize");
  STEP(sd_tokenize(udonStringFromUtf16(prompt_units, length)), "tokenize");
  if (!save("token_ids.bin", sd_token_ids(),
            SD_BATCH * SD_TOKENS * sizeof(int64_t)))
    return 1;
  STEP(sd_encode(), "text encoder");
  STEP(sd_read_context(context_words), "read hidden states");
  if (!save("hidden_states.bin", context_words, sizeof(context_words)))
    return 1;
  printf("text encoder done at %.1f s\n", seconds(start));
  fflush(stdout);

  STEP(sd_prepare_latents(seed), "prepare latents");
  if (!save("noise.bin", sd_initial_noise(), SD_LATENT_WORDS * sizeof(float)) ||
      !save("latent_00.bin", sd_latents(), SD_LATENT_WORDS * sizeof(float)))
    return 1;
  {
    char path[1200];
    snprintf(path, sizeof(path), "%s/schedule.txt", directory);
    schedule = fopen(path, "w");
    if (!schedule)
      return 1;
    for (index = 0; index < steps; ++index)
      fprintf(schedule, "%d %a %.9g\n", (int)sd_timesteps()[index],
              sd_sigmas()[index], sd_sigmas()[index]);
    fprintf(schedule, "init_noise_sigma %a %.9g\n", sd_init_noise_sigma(),
            sd_init_noise_sigma());
    fclose(schedule);
  }

  STEP(sd_begin_denoising(), "unet session");
  for (step = 0; step < steps; ++step) {
    STEP(sd_denoise(step), "denoising step");
    snprintf(name, sizeof(name), "noise_pred_%02d.bin", step);
    if (!save(name, sd_noise_prediction(),
              SD_BATCH * SD_LATENT_WORDS * sizeof(float)))
      return 1;
    snprintf(name, sizeof(name), "latent_%02d.bin", step + 1);
    if (!save(name, sd_latents(), SD_LATENT_WORDS * sizeof(float)))
      return 1;
    printf("step %d/%d done at %.1f s\n", step + 1, steps, seconds(start));
    fflush(stdout);
  }
  STEP(sd_end_denoising(), "release unet");

  STEP(sd_decode(), "vae");
  STEP(sd_read_image(image), "read image");
  if (!save("image.bin", image, sizeof(image)))
    return 1;
  STEP(sd_dispose(), "dispose");
  printf("ok dispatches=%u draws=%u device=\"%s\" seconds=%.1f\n",
         onnxNativeHostDispatches(), onnxNativeHostDraws(),
         onnxNativeHostDeviceName(), seconds(start));
  return 0;
}
