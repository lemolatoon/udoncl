#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("onnx_session_bindings_two_models");

/* Two models of one Host, each named by its session: "session_model_host"
 * (sum = ((a + b) + c)^T of 32 x 256 floats) and "bounded"
 * (present = Concat(past, step) of at most 15 + 1 rows of 8 floats). */
UDONCL_PUBLIC(float) cl_mem a, b, c, past, step;
UDONCL_PUBLIC(float) cl_mem sum, present;

#define ELEMENTS (32 * 256)
#define CAPACITY 16
#define WIDTH 8

static const int64_t dims[2] = {32, 256};
static const int64_t sum_dims[2] = {256, 32};
static const int64_t step_dims[2] = {1, WIDTH};
static const int64_t buffer_dims[2] = {CAPACITY, WIDTH};

static cl_context context;
static cl_command_queue queue;
static udononnxSession_t *sum_session;
static udononnxSession_t *concat_session;

static cl_mem create(cl_mem_flags flags, size_t bytes, cl_int *error) {
  return clCreateBuffer(context, flags, bytes, 0, error);
}

UDONCL_EXPORT udononnxStatus_t initialize(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int error = CL_SUCCESS;
  udononnxStatus_t status;
  if (sum_session || concat_session)
    return UDONONNX_STATUS_BUSY;
  if (clGetPlatformIDs(1, &platform, 0) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  if (!context || error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  queue = clCreateCommandQueue(context, device, 0, &error);
  if (!queue || error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  a = create(CL_MEM_READ_ONLY, ELEMENTS * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  b = create(CL_MEM_READ_ONLY, ELEMENTS * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  c = create(CL_MEM_READ_ONLY, ELEMENTS * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  sum = create(CL_MEM_WRITE_ONLY, ELEMENTS * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  past =
      create(CL_MEM_READ_ONLY, CAPACITY * WIDTH * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  step = create(CL_MEM_READ_ONLY, WIDTH * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  present =
      create(CL_MEM_WRITE_ONLY, CAPACITY * WIDTH * sizeof(float), &error);
  if (error != CL_SUCCESS)
    return UDONONNX_STATUS_OPENCL_ERROR;
  status = udononnxCreateSession(context, queue, "session_model_host",
                                 &sum_session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxCreateSession(context, queue, "bounded", &concat_session);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(sum_session, "a", a, 2, dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(sum_session, "b", b, 2, dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindInput(sum_session, "c", c, 2, dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindOutput(sum_session, "sum", sum, 2, sum_dims, 0);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return udononnxBindInput(concat_session, "step", step, 2, step_dims, 0);
}

UDONCL_EXPORT udononnxStatus_t run_sum(void) {
  return udononnxRun(sum_session);
}

/* Runs the Concat model on a past of `length` rows. */
UDONCL_EXPORT udononnxStatus_t run_concat(int length) {
  int64_t past_dims[2] = {length, WIDTH};
  int64_t present_dims[2] = {length + 1, WIDTH};
  udononnxStatus_t status = udononnxBindInput(concat_session, "past", past, 2,
                                              past_dims, buffer_dims);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  status = udononnxBindOutput(concat_session, "present", present, 2,
                              present_dims, buffer_dims);
  if (status != UDONONNX_STATUS_SUCCESS)
    return status;
  return udononnxRun(concat_session);
}

UDONCL_EXPORT udononnxStatus_t dispose(void) {
  udononnxStatus_t status = udononnxReleaseSession(sum_session);
  udononnxStatus_t concat = udononnxReleaseSession(concat_session);
  sum_session = 0;
  concat_session = 0;
  clReleaseMemObject(present);
  clReleaseMemObject(step);
  clReleaseMemObject(past);
  clReleaseMemObject(sum);
  clReleaseMemObject(c);
  clReleaseMemObject(b);
  clReleaseMemObject(a);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
  return status != UDONONNX_STATUS_SUCCESS ? status : concat;
}
