#include "sd_native_data.h"
#include "sd_pipeline.h"
#include <udoncl/export.h>

UDONCL_PROGRAM("sd_native_pipeline");

static float context_words[SD_CONTEXT_WORDS];
static float image[SD_IMAGE_WORDS];

UDONCL_EXPORT int32_t native_sd_initialize(int32_t steps) {
  return sd_initialize(steps);
}

UDONCL_EXPORT int32_t native_sd_tokenize(udon_string_t prompt) {
  return sd_tokenize(prompt);
}

UDONCL_EXPORT int32_t native_sd_encode(void) {
  udononnxStatus_t status = sd_encode();
  return status ? status : sd_read_context(context_words);
}

UDONCL_EXPORT int32_t native_sd_prepare_latents(uint32_t seed_low,
                                                uint32_t seed_high) {
  return sd_prepare_latents((uint64_t)seed_high << 32 | seed_low);
}

UDONCL_EXPORT int32_t native_sd_begin_denoising(void) {
  return sd_begin_denoising();
}

UDONCL_EXPORT int32_t native_sd_denoise(int32_t step) {
  return sd_denoise(step);
}

UDONCL_EXPORT int32_t native_sd_end_denoising(void) {
  return sd_end_denoising();
}

UDONCL_EXPORT int32_t native_sd_decode(void) {
  udononnxStatus_t status = sd_decode();
  return status ? status : sd_read_image(image);
}

UDONCL_EXPORT int32_t native_sd_dispose(void) { return sd_dispose(); }

UDONCL_EXPORT float native_sd_init_noise_sigma(void) {
  return sd_init_noise_sigma();
}

/* The native main reads these offsets through the checked Host arena ABI. */
UDONCL_EXPORT uint32_t native_sd_data_offset(int32_t kind) {
  switch (kind) {
  case SD_NATIVE_TOKEN_IDS:
    return (uint32_t)(uintptr_t)sd_token_ids();
  case SD_NATIVE_CONTEXT:
    return (uint32_t)(uintptr_t)context_words;
  case SD_NATIVE_INITIAL_NOISE:
    return (uint32_t)(uintptr_t)sd_initial_noise();
  case SD_NATIVE_LATENTS:
    return (uint32_t)(uintptr_t)sd_latents();
  case SD_NATIVE_NOISE_PREDICTION:
    return (uint32_t)(uintptr_t)sd_noise_prediction();
  case SD_NATIVE_IMAGE:
    return (uint32_t)(uintptr_t)image;
  case SD_NATIVE_TIMESTEPS:
    return (uint32_t)(uintptr_t)sd_timesteps();
  case SD_NATIVE_SIGMAS:
    return (uint32_t)(uintptr_t)sd_sigmas();
  default:
    return 0;
  }
}
