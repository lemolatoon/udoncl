#include "../support/FixtureABI.h"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("native_onnx_test");

#include "fixture-model.h"

static cl_context context;
static cl_command_queue queue;
static cl_mem input, output;
#ifdef SECOND_INPUT
static cl_mem second_input;
#endif
#ifdef SECOND_OUTPUT
static cl_mem second_output;
#endif
static udononnxSession_t *session;

UDONCL_EXPORT cl_int fixture_set_input(cl_int port, cl_int index,
                                       uint32_t word) {
  if (index < 0)
    return CL_INVALID_VALUE;
  if (port == 0 && (size_t)index < sizeof(input_words) / sizeof(uint32_t)) {
    input_words[index] = word;
    return CL_SUCCESS;
  }
#ifdef SECOND_INPUT
  if (port == 1 && (size_t)index < sizeof(second_words) / sizeof(uint32_t)) {
    second_words[index] = word;
    return CL_SUCCESS;
  }
#endif
  return CL_INVALID_VALUE;
}

UDONCL_EXPORT uint32_t fixture_get_output(cl_int index) {
#ifdef SECOND_OUTPUT
  const size_t first_count = sizeof(output_words) / sizeof(uint32_t);
  if ((size_t)index >= first_count)
    return second_output_words[(size_t)index - first_count];
#endif
  return output_words[index];
}

static cl_int release(cl_int status) {
  if (session) {
    udononnxReleaseSession(session);
    session = 0;
  }
  if (output) {
    clReleaseMemObject(output);
    output = 0;
  }
#ifdef SECOND_OUTPUT
  if (second_output) {
    clReleaseMemObject(second_output);
    second_output = 0;
  }
#endif
#ifdef SECOND_INPUT
  if (second_input) {
    clReleaseMemObject(second_input);
    second_input = 0;
  }
#endif
  if (input) {
    clReleaseMemObject(input);
    input = 0;
  }
  if (queue) {
    clReleaseCommandQueue(queue);
    queue = 0;
  }
  if (context) {
    clReleaseContext(context);
    context = 0;
  }
  return status;
}

UDONCL_EXPORT cl_int fixture_run(cl_int count) {
  (void)count;
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int status = clGetPlatformIDs(1, &platform, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  if (status != CL_SUCCESS)
    return status;
  context = clCreateContext(0, 1, &device, 0, 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
  queue = clCreateCommandQueue(context, device, 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
  input = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(input_words), 0,
                         &status);
  if (status != CL_SUCCESS)
    return release(status);
  output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(output_words), 0,
                          &status);
  if (status != CL_SUCCESS)
    return release(status);
#ifdef SECOND_OUTPUT
  second_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                 sizeof(second_output_words), 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
#endif
#ifdef SECOND_INPUT
  second_input = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(second_words),
                                0, &status);
  if (status != CL_SUCCESS)
    return release(status);
#endif
  udononnxStatus_t onnx_status =
      udononnxCreateSession(context, queue, "model", &session);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
  onnx_status =
      udononnxBindInput(session, input_name, input, input_rank, input_dims, 0);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#ifdef SECOND_INPUT
  onnx_status = udononnxBindInput(session, second_name, second_input,
                                  second_rank, second_dims, 0);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#endif
  onnx_status = udononnxBindOutput(session, output_name, output, output_rank,
                                   output_dims, 0);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#ifdef SECOND_OUTPUT
  onnx_status = udononnxBindOutput(session, second_output_name, second_output,
                                   second_output_rank, second_output_dims, 0);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#endif
  status = clEnqueueWriteBuffer(queue, input, CL_TRUE, 0, sizeof(input_words),
                                input_words, 0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#ifdef SECOND_INPUT
  status = clEnqueueWriteBuffer(queue, second_input, CL_TRUE, 0,
                                sizeof(second_words), second_words, 0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#endif
  onnx_status = udononnxRun(session);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
  status = clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(output_words),
                               output_words, 0, 0, 0);
#ifdef SECOND_OUTPUT
  if (status != CL_SUCCESS)
    return release(status);
  status = clEnqueueReadBuffer(queue, second_output, CL_TRUE, 0,
                               sizeof(second_output_words), second_output_words,
                               0, 0, 0);
#endif
  return release(status);
}
