#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("tiled_attention");
UDONCL_PUBLIC(float) cl_mem query, key, value, result;

static udononnxSession_t *session;
static const int64_t query_shape[] = {1, QUERY_ROWS, 4};
static const int64_t key_shape[] = {1, 4, 1024};
static const int64_t value_shape[] = {1, 1024, 4};

UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  cl_context context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;

  query = clCreateBuffer(context, CL_MEM_READ_ONLY, 16 * QUERY_ROWS, 0, &error);
  key = clCreateBuffer(context, CL_MEM_READ_ONLY, 16 * 1024, 0, &error);
  value = clCreateBuffer(context, CL_MEM_READ_ONLY, 16 * 1024, 0, &error);
  result =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, 16 * QUERY_ROWS, 0, &error);
  if (udononnxCreateSession(context, queue, "attention", &session) !=
          UDONONNX_STATUS_SUCCESS ||
      udononnxBindInput(session, "query", query, 3, query_shape, 0) !=
          UDONONNX_STATUS_SUCCESS ||
      udononnxBindInput(session, "key", key, 3, key_shape, 0) !=
          UDONONNX_STATUS_SUCCESS ||
      udononnxBindInput(session, "value", value, 3, value_shape, 0) !=
          UDONONNX_STATUS_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  return udononnxBindOutput(session, "result", result, 3, query_shape, 0);
}

UDONCL_EXPORT udononnxStatus_t run_attention(void) {
  return udononnxRun(session);
}
