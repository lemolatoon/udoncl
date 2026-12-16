#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("artifact_checkpoint_models");
UDONCL_PUBLIC(float) cl_mem first_input, first_output;
UDONCL_PUBLIC(float) cl_mem second_input, second_output;

static cl_context context;
static cl_command_queue queue;
static udononnxSession_t *first_session;
static udononnxSession_t *second_session;
static const int64_t input_shape[] = {2, 2};
static const int64_t output_shape[] = {4, 2};

UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  queue = clCreateCommandQueue(context, device, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  first_input = clCreateBuffer(context, CL_MEM_READ_ONLY, 16, 0, &error);
  first_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 32, 0, &error);
  second_input = clCreateBuffer(context, CL_MEM_READ_ONLY, 16, 0, &error);
  second_output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 32, 0, &error);
  if (udononnxCreateSession(context, queue, "first", &first_session) !=
          UDONONNX_STATUS_SUCCESS ||
      udononnxCreateSession(context, queue, "second", &second_session) !=
          UDONONNX_STATUS_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  if (udononnxBindInput(first_session, "input", first_input, 2, input_shape,
                        0) != UDONONNX_STATUS_SUCCESS ||
      udononnxBindOutput(first_session, "output", first_output, 2, output_shape,
                         0) != UDONONNX_STATUS_SUCCESS ||
      udononnxBindInput(second_session, "input", second_input, 2, input_shape,
                        0) != UDONONNX_STATUS_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  return udononnxBindOutput(second_session, "output", second_output, 2,
                            output_shape, 0);
}

UDONCL_EXPORT udononnxStatus_t run_first(void) {
  return udononnxRun(first_session);
}

UDONCL_EXPORT udononnxStatus_t run_second(void) {
  return udononnxRun(second_session);
}
