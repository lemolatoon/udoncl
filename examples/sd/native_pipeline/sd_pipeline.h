/* The SD 1.5 pipeline of sd_pipeline.c: diffusers'
 * StableDiffusionPipeline with an EulerDiscreteScheduler at 512 x 512, as
 * a Host C program with three UdonONNX models (text_encoder, unet, vae) of
 * one ONNX Host library. */
#ifndef SD_PIPELINE_H
#define SD_PIPELINE_H

#include <stdint.h>
#include <udoncl/string.h>
#include <udononnxruntime.h>

#define SD_BATCH 2
#define SD_TOKENS 77
#define SD_WIDTH 768
#define SD_LATENT_SIDE 64
#define SD_LATENT_WORDS (4 * SD_LATENT_SIDE * SD_LATENT_SIDE)
#define SD_IMAGE_SIDE (8 * SD_LATENT_SIDE)
#define SD_IMAGE_WORDS (3 * SD_IMAGE_SIDE * SD_IMAGE_SIDE)
#define SD_CONTEXT_WORDS (SD_BATCH * SD_TOKENS * SD_WIDTH)
#define SD_MAX_STEPS 50

#ifdef __cplusplus
extern "C" {
#endif

/* Creates the context, the queue, the Device buffers and the UdonDNN
 * handle of UdonATen, and computes the schedule of `steps` steps
 * (1..SD_MAX_STEPS). */
udononnxStatus_t sd_initialize(int32_t steps);
/* Tokenizes the empty prompt (row 0) and `prompt` (row 1) with the CLIP
 * tokenizer as diffusers does: BOS, the text, EOS, truncated and padded to
 * 77 tokens. */
udononnxStatus_t sd_tokenize(udon_string_t prompt);
/* Encodes the token IDs with a text_encoder session, released afterwards. */
udononnxStatus_t sd_encode(void);
/* The initial latent: torch.randn((1, 4, 64, 64)) of the CUDA generator
 * seeded with `seed` (udonatenNormal_), scaled by init_noise_sigma. */
udononnxStatus_t sd_prepare_latents(uint64_t seed);
/* Creates the unet session and binds its buffers. */
udononnxStatus_t sd_begin_denoising(void);
/* Denoising step `step`: scale_model_input, the UNet on the latent twice
 * (unconditional, then conditional), classifier-free guidance at 7.5 and
 * the Euler step. */
udononnxStatus_t sd_denoise(int32_t step);
/* Releases the unet session. */
udononnxStatus_t sd_end_denoising(void);
/* Decodes latent / 0.18215 with a vae session, released afterwards. */
udononnxStatus_t sd_decode(void);
/* Releases everything. */
udononnxStatus_t sd_dispose(void);

/* The state, read by the caller. */
const int64_t *sd_token_ids(void);      /* SD_BATCH x SD_TOKENS */
const float *sd_latents(void);          /* SD_LATENT_WORDS */
const float *sd_initial_noise(void);    /* SD_LATENT_WORDS, before scaling */
const float *sd_noise_prediction(void); /* SD_BATCH x SD_LATENT_WORDS */
const float *sd_sigmas(void);           /* steps + 1 */
const float *sd_timesteps(void);        /* steps */
float sd_init_noise_sigma(void);
/* Reads the encoder hidden states (SD_CONTEXT_WORDS) and the decoded image
 * (SD_IMAGE_WORDS, NCHW in [-1, 1]) back from the Device. */
udononnxStatus_t sd_read_context(float *destination);
udononnxStatus_t sd_read_image(float *destination);

#ifdef __cplusplus
}
#endif

#endif
