/* The SD 1.5 pipeline (sd_pipeline.h): diffusers' StableDiffusionPipeline
 * with EulerDiscreteScheduler (scaled_linear betas 0.00085 to 0.012, 1000
 * training steps, "leading" timestep spacing with steps_offset 1,
 * epsilon prediction) and classifier-free guidance at 7.5, on three
 * UdonONNX models of one ONNX Host library. The text encoder, the UNet and
 * the VAE decoder run on the Device; the scheduler and the guidance are
 * float arithmetic on the Host, in the order diffusers computes them. */
#define CL_TARGET_OPENCL_VERSION 120
#include "sd_pipeline.h"

#include <CL/cl.h>
#include <math.h>
#include <udonaten.h>
#include <udontokenizers.h>

#include <clip_tokenizer.h>

#define TRAIN_STEPS 1000
#define GUIDANCE_SCALE 7.5f
#define VAE_SCALING_FACTOR 0.18215f
#define ENCODER_WORDS CLIP_TOKENIZER_ENCODER_WORKSPACE_WORDS

static const int64_t input_ids_dims[2] = {SD_BATCH, SD_TOKENS};
static const int64_t context_dims[3] = {SD_BATCH, SD_TOKENS, SD_WIDTH};
static const int64_t sample_dims[4] = {SD_BATCH, 4, SD_LATENT_SIDE,
                                       SD_LATENT_SIDE};
static const int64_t timestep_dims[1] = {1};
static const int64_t latent_dims[4] = {1, 4, SD_LATENT_SIDE, SD_LATENT_SIDE};
static const int64_t image_dims[4] = {1, 3, SD_IMAGE_SIDE, SD_IMAGE_SIDE};
static const uint16_t no_units[1] = {0};

static cl_context context;
static cl_command_queue queue;
static cl_mem input_ids, hidden_states, sample, timestep, noise, latent, image;
static udondnnHandle_t dnn;
static udononnxSession_t *unet;

static int32_t steps;
static float sigmas[SD_MAX_STEPS + 1];
static float timesteps[SD_MAX_STEPS];
static float init_noise_sigma;
static int64_t token_ids[SD_BATCH * SD_TOKENS];
static int32_t encoder_words[ENCODER_WORDS];
static float initial_noise[SD_LATENT_WORDS];
static float latents[SD_LATENT_WORDS];
static float model_input[SD_BATCH * SD_LATENT_WORDS];
static float prediction[SD_BATCH * SD_LATENT_WORDS];

static __attribute__((always_inline)) inline cl_mem create(size_t bytes,
                                                           cl_int *error) {
  return clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, 0, error);
}

static int release(cl_mem *memory) {
  int failed = *memory && clReleaseMemObject(*memory) != CL_SUCCESS;
  *memory = 0;
  return failed;
}

/* sqrt((1 - alpha_cumprod) / alpha_cumprod) at every training step, from
 * torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2 in float32 (the
 * halves of linspace step from each end, as ATen's kernel does) and the
 * float32 cumulative product of 1 - beta. */
static void training_sigmas(float *all) {
  float start = sqrtf(0.00085f);
  float end = sqrtf(0.012f);
  float step = (end - start) / (float)(TRAIN_STEPS - 1);
  float cumulative = 1.0f;
  int32_t index;
  for (index = 0; index < TRAIN_STEPS; ++index) {
    float root = index < TRAIN_STEPS / 2
                     ? start + step * (float)index
                     : end - step * (float)(TRAIN_STEPS - 1 - index);
    cumulative *= 1.0f - root * root;
    all[index] = sqrtf((1.0f - cumulative) / cumulative);
  }
}

udononnxStatus_t sd_initialize(int32_t step_count) {
  static float all[TRAIN_STEPS];
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  int32_t index;
  if (context)
    return UDONONNX_STATUS_BUSY;
  if (step_count < 1 || step_count > SD_MAX_STEPS)
    return UDONONNX_STATUS_INVALID_VALUE;
  /* "leading" spacing: (arange(steps) * (1000 // steps))[::-1] + 1. */
  steps = step_count;
  training_sigmas(all);
  for (index = 0; index < SD_MAX_STEPS; ++index) {
    if (index == steps)
      break;
    int32_t t = (steps - 1 - index) * (TRAIN_STEPS / steps) + 1;
    if ((uint32_t)t >= TRAIN_STEPS)
      return UDONONNX_STATUS_INVALID_VALUE;
    timesteps[index] = (float)t;
    sigmas[index] = all[t];
  }
  sigmas[index] = 0.0f;
  init_noise_sigma = sqrtf(sigmas[0] * sigmas[0] + 1.0f);

  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (!context || error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  queue = clCreateCommandQueue(context, device, 0, &error);
  if (!queue || error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  input_ids = create(sizeof(token_ids), &error);
  if (error == CL_SUCCESS)
    hidden_states = create(SD_CONTEXT_WORDS * sizeof(float), &error);
  if (error == CL_SUCCESS)
    sample = create(sizeof(model_input), &error);
  if (error == CL_SUCCESS)
    timestep = create(sizeof(float), &error);
  if (error == CL_SUCCESS)
    noise = create(sizeof(prediction), &error);
  if (error == CL_SUCCESS)
    latent = create(sizeof(latents), &error);
  if (error == CL_SUCCESS)
    image = create(SD_IMAGE_WORDS * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  if (udondnnCreate(&dnn) != UDONDNN_STATUS_SUCCESS ||
      udondnnSetStream(dnn, queue) != UDONDNN_STATUS_SUCCESS)
    return UDONONNX_STATUS_EXECUTION_FAILURE;
  return UDONONNX_STATUS_SUCCESS;
}

static udononnxStatus_t tokenize_row(const udontokenizers_model_t *model,
                                     udon_string_t text, int32_t row) {
  udontokenizers_encoder_t encoder;
  int32_t finished = 0;
  int32_t count = 0;
  int32_t index;
  if (udontokenizersEncoderBeginRaw(model, &encoder, encoder_words,
                                    ENCODER_WORDS,
                                    1) != UDONTOKENIZERS_STATUS_SUCCESS ||
      udontokenizersEncoderAppendRaw(model, &encoder, text, encoder_words) !=
          UDONTOKENIZERS_STATUS_SUCCESS)
    return UDONONNX_STATUS_INVALID_VALUE;
  while (!finished)
    if (udontokenizersEncoderStepRaw(model, &encoder, encoder_words, 1 << 20,
                                     &finished) !=
        UDONTOKENIZERS_STATUS_SUCCESS)
      return UDONONNX_STATUS_EXECUTION_FAILURE;
  if (udontokenizersEncoderFinishPaddedRaw(
          model, &encoder, encoder_words, SD_TOKENS,
          CLIP_TOKENIZER_PAD_TOKEN_ID, &count) != UDONTOKENIZERS_STATUS_SUCCESS)
    return UDONONNX_STATUS_EXECUTION_FAILURE;
  for (index = 0; index < SD_TOKENS; ++index)
    token_ids[row * SD_TOKENS + index] = encoder_words[index];
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t sd_tokenize(udon_string_t prompt) {
  udontokenizers_model_t model;
  udononnxStatus_t status;
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  clip_tokenizerInitializeModel(&model);
  status = tokenize_row(&model, udonStringFromUtf16(no_units, 0), 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = tokenize_row(&model, prompt, 1);
  return status;
}

udononnxStatus_t sd_encode(void) {
  udononnxSession_t *session = 0;
  udononnxStatus_t status, released;
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (clEnqueueWriteBuffer(queue, input_ids, CL_TRUE, 0, sizeof(token_ids),
                           token_ids, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = udononnxCreateSession(context, queue, "text_encoder", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status =
      udononnxBindInput(session, "input_ids", input_ids, 2, input_ids_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindOutput(session, "last_hidden_state", hidden_states, 3,
                                context_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxRun(session);
  released = udononnxReleaseSession(session);
  return status != UDONONNX_STATUS_SUCCESS ? status : released;
}

udononnxStatus_t sd_prepare_latents(uint64_t seed) {
  udonatenGenerator_t generator;
  udondnnTensorDescriptor_t descriptor = 0;
  udondnnStatus_t drawn;
  int32_t index;
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  generator.seed = seed;
  generator.philox_offset_per_thread = 0;
  if (udondnnCreateTensorDescriptor(&descriptor) != UDONDNN_STATUS_SUCCESS)
    return UDONONNX_STATUS_EXECUTION_FAILURE;
  drawn = udondnnSetTensor4dDescriptor(descriptor, UDONDNN_TENSOR_NCHW,
                                       UDONDNN_DATA_FLOAT, 1, 4, SD_LATENT_SIDE,
                                       SD_LATENT_SIDE);
  if (drawn == UDONDNN_STATUS_SUCCESS)
    drawn = udonatenNormal_(dnn, descriptor, (float *)latent, 0.0f, 1.0f,
                            &generator);
  if (udondnnDestroyTensorDescriptor(descriptor) != UDONDNN_STATUS_SUCCESS ||
      drawn != UDONDNN_STATUS_SUCCESS)
    return UDONONNX_STATUS_EXECUTION_FAILURE;
  if (clEnqueueReadBuffer(queue, latent, CL_TRUE, 0, sizeof(initial_noise),
                          initial_noise, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  for (index = 0; index < SD_LATENT_WORDS; ++index)
    latents[index] = initial_noise[index] * init_noise_sigma;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t sd_begin_denoising(void) {
  udononnxStatus_t status;
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (unet)
    return UDONONNX_STATUS_BUSY;
  status = udononnxCreateSession(context, queue, "unet", &unet);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(unet, "sample", sample, 4, sample_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindInput(unet, "timestep", timestep, 1, timestep_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindInput(unet, "encoder_hidden_states", hidden_states, 3,
                               context_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindOutput(unet, "out", noise, 4, sample_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    sd_end_denoising();
  return status;
}

udononnxStatus_t sd_denoise(int32_t step) {
  float sigma, scale, dt;
  int32_t index;
  udononnxStatus_t status;
  if (!unet)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  if (step < 0 || step >= steps)
    return UDONONNX_STATUS_INVALID_VALUE;
  sigma = sigmas[step];
  /* scale_model_input: sample / (sigma ** 2 + 1) ** 0.5, for both halves
   * of the batch. */
  scale = sqrtf(sigma * sigma + 1.0f);
  for (index = 0; index < SD_LATENT_WORDS; ++index) {
    model_input[index] = latents[index] / scale;
    model_input[SD_LATENT_WORDS + index] = model_input[index];
  }
  if (clEnqueueWriteBuffer(queue, sample, CL_TRUE, 0, sizeof(model_input),
                           model_input, 0, 0, 0) != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, timestep, CL_TRUE, 0, sizeof(float),
                           &timesteps[step], 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = udononnxRun(unet);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  if (clEnqueueReadBuffer(queue, noise, CL_TRUE, 0, sizeof(prediction),
                          prediction, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  /* Guidance, then the Euler step with s_churn 0 (sigma_hat = sigma):
   * pred_original_sample = sample - sigma * eps, derivative = (sample -
   * pred_original_sample) / sigma, prev = sample + derivative * dt. */
  dt = sigmas[step + 1] - sigma;
  for (index = 0; index < SD_LATENT_WORDS; ++index) {
    float unconditional = prediction[index];
    float conditional = prediction[SD_LATENT_WORDS + index];
    float eps = unconditional + GUIDANCE_SCALE * (conditional - unconditional);
    float original = latents[index] - sigma * eps;
    float derivative = (latents[index] - original) / sigma;
    latents[index] = latents[index] + derivative * dt;
  }
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t sd_end_denoising(void) {
  udononnxStatus_t status;
  if (!unet)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  status = udononnxReleaseSession(unet);
  unet = 0;
  return status;
}

udononnxStatus_t sd_decode(void) {
  udononnxSession_t *session = 0;
  udononnxStatus_t status, released;
  int32_t index;
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  for (index = 0; index < SD_LATENT_WORDS; ++index)
    model_input[index] = latents[index] / VAE_SCALING_FACTOR;
  if (clEnqueueWriteBuffer(queue, latent, CL_TRUE, 0, sizeof(latents),
                           model_input, 0, 0, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = udononnxCreateSession(context, queue, "vae", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(session, "latent", latent, 4, latent_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindOutput(session, "sample", image, 4, image_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxRun(session);
  released = udononnxReleaseSession(session);
  return status != UDONONNX_STATUS_SUCCESS ? status : released;
}

udononnxStatus_t sd_read_context(float *destination) {
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  return clEnqueueReadBuffer(queue, hidden_states, CL_TRUE, 0,
                             SD_CONTEXT_WORDS * sizeof(float), destination, 0,
                             0, 0) == CL_SUCCESS
             ? UDONONNX_STATUS_SUCCESS
             : UDONONNX_STATUS_OPENCL_ERROR;
}

udononnxStatus_t sd_read_image(float *destination) {
  if (!context)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  return clEnqueueReadBuffer(queue, image, CL_TRUE, 0,
                             SD_IMAGE_WORDS * sizeof(float), destination, 0, 0,
                             0) == CL_SUCCESS
             ? UDONONNX_STATUS_SUCCESS
             : UDONONNX_STATUS_OPENCL_ERROR;
}

udononnxStatus_t sd_dispose(void) {
  int failed = 0;
  if (unet)
    sd_end_denoising();
  if (dnn) {
    failed |= udondnnDestroy(dnn) != UDONDNN_STATUS_SUCCESS;
    dnn = 0;
  }
  failed |= release(&image);
  failed |= release(&latent);
  failed |= release(&noise);
  failed |= release(&timestep);
  failed |= release(&sample);
  failed |= release(&hidden_states);
  failed |= release(&input_ids);
  if (queue) {
    failed |= clReleaseCommandQueue(queue) != CL_SUCCESS;
    queue = 0;
  }
  if (context) {
    failed |= clReleaseContext(context) != CL_SUCCESS;
    context = 0;
  }
  return failed ? UDONONNX_STATUS_OPENCL_ERROR : UDONONNX_STATUS_SUCCESS;
}

const int64_t *sd_token_ids(void) { return token_ids; }
const float *sd_latents(void) { return latents; }
const float *sd_initial_noise(void) { return initial_noise; }
const float *sd_noise_prediction(void) { return prediction; }
const float *sd_sigmas(void) { return sigmas; }
const float *sd_timesteps(void) { return timesteps; }
float sd_init_noise_sigma(void) { return init_noise_sigma; }
