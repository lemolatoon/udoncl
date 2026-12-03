#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

#include "sd_latent.h"

/* Unity imports the library under Assets/udoncl-generated/sd_vae and names
 * its U# binding UdonclSdVaeBinding. */
UDONCL_PROGRAM("sd_vae");

/* The decoder input and output. latent (1 x 4 x side x side, the latent
 * divided by the scaling factor 0.18215) holds the fixed latent after
 * initialize; U# may overwrite it with TryWriteLatent before Run. sample
 * (1 x 3 x 8 side x 8 side, NCHW, in [-1, 1]) is read with StartReadSample
 * or displayed from GetSampleTexture() by the display shader, which maps it
 * to (x + 1) / 2. */
UDONCL_PUBLIC(float) cl_mem latent, sample;

static const int64_t latent_dims[4] = {1, 4, SD_LATENT_SIDE, SD_LATENT_SIDE};
static const int64_t sample_dims[4] = {1, 3, SD_IMAGE_SIDE, SD_IMAGE_SIDE};

static cl_context context;
static cl_command_queue queue;
static udononnxSession_t *session;

static udononnxStatus_t release_resources(void) {
  int failed = 0;
  udononnxStatus_t status = UDONONNX_STATUS_SUCCESS;
  if (session) {
    status = udononnxReleaseSession(session);
    session = 0;
  }
  if (sample) {
    if (clReleaseMemObject(sample) != CL_SUCCESS)
      failed = 1;
    sample = 0;
  }
  if (latent) {
    if (clReleaseMemObject(latent) != CL_SUCCESS)
      failed = 1;
    latent = 0;
  }
  if (queue) {
    if (clReleaseCommandQueue(queue) != CL_SUCCESS)
      failed = 1;
    queue = 0;
  }
  if (context) {
    if (clReleaseContext(context) != CL_SUCCESS)
      failed = 1;
    context = 0;
  }
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return failed ? UDONONNX_STATUS_OPENCL_ERROR : UDONONNX_STATUS_SUCCESS;
}

/* Creates the session, binds latent and sample to the graph's input and
 * output, and enqueues the write of the fixed latent. */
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
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (!context || error != CL_SUCCESS)
    goto fail;
  queue = clCreateCommandQueue(context, device, 0, &error);
  if (!queue || error != CL_SUCCESS)
    goto fail;
  latent = clCreateBuffer(context, CL_MEM_READ_ONLY,
                          SD_LATENT_WORDS * sizeof(float), 0, &error);
  if (!latent || error != CL_SUCCESS)
    goto fail;
  sample = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                          3u * SD_IMAGE_SIDE * SD_IMAGE_SIDE * sizeof(float), 0,
                          &error);
  if (!sample || error != CL_SUCCESS)
    goto fail;
  if (clEnqueueWriteBuffer(queue, latent, CL_FALSE, 0,
                           SD_LATENT_WORDS * sizeof(float), sd_latent_words, 0,
                           0, 0) != CL_SUCCESS)
    goto fail;
  status = udononnxCreateSession(context, queue, "vae", &session);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  status = udononnxBindInput(session, "latent", latent, 4, latent_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  status = udononnxBindOutput(session, "sample", sample, 4, sample_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    goto fail;
  return UDONONNX_STATUS_SUCCESS;
fail:
  release_resources();
  return status;
}

/* Decodes the bound latent. It returns once the run is enqueued:
 * StartReadSample reads through the same in-order queue. */
UDONCL_EXPORT udononnxStatus_t run(void) { return udononnxRun(session); }

/* Releases the session and the buffers; initialize may run again. */
UDONCL_EXPORT udononnxStatus_t dispose(void) {
  if (!session)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  return release_resources();
}
