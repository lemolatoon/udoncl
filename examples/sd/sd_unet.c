#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

#include "sd_unet_inputs.h"

/* Unity imports the library under Assets/udoncl-generated/sd_unet and names
 * its U# binding UdonclSdUnetBinding. */
UDONCL_PROGRAM("sd_unet");

/* One denoising step of the UNet: the noise it predicts for `sample`
 * (batch x 4 x side x side) at `timestep` (one word) under the text
 * conditioning `context` (batch x 77 x 768). The inputs hold the fixed
 * example inputs after initialize; U# may overwrite them with TryWrite*
 * before Run. `noise` has the shape of `sample`. */
UDONCL_PUBLIC(float) cl_mem sample, timestep, context, noise;

static const int64_t sample_dims[4] = {SD_BATCH, 4, SD_LATENT_SIDE,
                                       SD_LATENT_SIDE};
static const int64_t timestep_dims[1] = {1};
static const int64_t context_dims[3] = {SD_BATCH, 77, 768};

static cl_context udoncl_context;
static cl_command_queue queue;
static udononnxSession_t *session;

static int release(cl_mem *memory) {
  int failed = *memory && clReleaseMemObject(*memory) != CL_SUCCESS;
  *memory = 0;
  return failed;
}

static udononnxStatus_t release_resources(void) {
  int failed = 0;
  udononnxStatus_t status = UDONONNX_STATUS_SUCCESS;
  if (session) {
    status = udononnxReleaseSession(session);
    session = 0;
  }
  failed |= release(&noise);
  failed |= release(&context);
  failed |= release(&timestep);
  failed |= release(&sample);
  if (queue) {
    failed |= clReleaseCommandQueue(queue) != CL_SUCCESS;
    queue = 0;
  }
  if (udoncl_context) {
    failed |= clReleaseContext(udoncl_context) != CL_SUCCESS;
    udoncl_context = 0;
  }
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return failed ? UDONONNX_STATUS_OPENCL_ERROR : UDONONNX_STATUS_SUCCESS;
}

static cl_mem create(cl_mem_flags flags, size_t words, cl_int *error) {
  return clCreateBuffer(udoncl_context, flags, words * sizeof(float), 0, error);
}

/* Creates the session, binds the inputs and the output, and enqueues the
 * writes of the fixed inputs. */
UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  udononnxStatus_t status = UDONONNX_STATUS_OPENCL_ERROR;
  if (session)
    return UDONONNX_STATUS_BUSY;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  udoncl_context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (!udoncl_context || error != CL_SUCCESS)
    goto fail;
  queue = clCreateCommandQueue(udoncl_context, device, 0, &error);
  if (!queue || error != CL_SUCCESS)
    goto fail;
  sample = create(CL_MEM_READ_ONLY, SD_UNET_SAMPLE_WORDS, &error);
  if (!sample || error != CL_SUCCESS)
    goto fail;
  timestep = create(CL_MEM_READ_ONLY, 1, &error);
  if (!timestep || error != CL_SUCCESS)
    goto fail;
  context = create(CL_MEM_READ_ONLY, SD_UNET_CONTEXT_WORDS, &error);
  if (!context || error != CL_SUCCESS)
    goto fail;
  noise = create(CL_MEM_WRITE_ONLY, SD_UNET_SAMPLE_WORDS, &error);
  if (!noise || error != CL_SUCCESS)
    goto fail;
  if (clEnqueueWriteBuffer(queue, sample, CL_FALSE, 0,
                           SD_UNET_SAMPLE_WORDS * sizeof(float),
                           sd_unet_sample_words, 0, 0, 0) != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, timestep, CL_FALSE, 0, sizeof(float),
                           &sd_unet_timestep_word, 0, 0, 0) != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, context, CL_FALSE, 0,
                           SD_UNET_CONTEXT_WORDS * sizeof(float),
                           sd_unet_context_words, 0, 0, 0) != CL_SUCCESS)
    goto fail;
  status = udononnxCreateSession(udoncl_context, queue, "unet", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  status = udononnxBindInput(session, "sample", sample, 4, sample_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status =
        udononnxBindInput(session, "timestep", timestep, 1, timestep_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindInput(session, "encoder_hidden_states", context, 3,
                               context_dims, 0);
  if (status == UDONONNX_STATUS_SUCCESS)
    status = udononnxBindOutput(session, "out", noise, 4, sample_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  return UDONONNX_STATUS_SUCCESS;
fail:
  release_resources();
  return status;
}

/* Predicts the noise of the bound inputs. It returns once the run is
 * enqueued: StartReadNoise reads through the same in-order queue. */
UDONCL_EXPORT udononnxStatus_t run(void) { return udononnxRun(session); }

/* Releases the session and the buffers; initialize may run again. */
UDONCL_EXPORT udononnxStatus_t dispose(void) {
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  return release_resources();
}
