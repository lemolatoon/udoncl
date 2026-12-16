#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("native_linked_sessions");

enum { input_words = 32, gathered_words = 6, runs = 2 };
static uint32_t input[runs * input_words];
static uint32_t indices[4];
static uint32_t relu[runs * input_words];
static uint32_t gathered[runs * gathered_words];

UDONCL_EXPORT int32_t fixture_set_input(int32_t port, int32_t index,
                                        uint32_t word) {
  if (index < 0)
    return CL_INVALID_VALUE;
  switch (port) {
  case 0:
  case 1:
    if (index >= input_words)
      return CL_INVALID_VALUE;
    input[port * input_words + index] = word;
    return CL_SUCCESS;
  case 2:
    if (index >= 4)
      return CL_INVALID_VALUE;
    indices[index] = word;
    return CL_SUCCESS;
  default:
    return CL_INVALID_VALUE;
  }
}

UDONCL_EXPORT uint32_t fixture_get_output(int32_t index) {
  int32_t run = index / (input_words + gathered_words);
  int32_t lane = index % (input_words + gathered_words);
  if (index < 0 || run >= runs)
    return 0;
  return lane < input_words
             ? relu[run * input_words + lane]
             : gathered[run * gathered_words + lane - input_words];
}

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      return -__LINE__;                                                        \
  } while (0)

UDONCL_EXPORT int32_t fixture_run(int32_t count) {
  static const int64_t tensor_dims[4] = {1, 2, 4, 4};
  static const int64_t index_dims[1] = {2};
  static const int64_t gathered_dims[2] = {2, 3};
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_int status;
  CHECK(count == runs);
  CHECK(clGetPlatformIDs(1, &platform, 0) == CL_SUCCESS);
  CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) ==
        CL_SUCCESS);
  cl_context context = clCreateContext(0, 1, &device, 0, 0, &status);
  CHECK(context && status == CL_SUCCESS);
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, &status);
  CHECK(queue && status == CL_SUCCESS);
  const uint32_t input_bytes = input_words * sizeof(uint32_t);
  const uint32_t gathered_bytes = gathered_words * sizeof(uint32_t);
  cl_mem x = clCreateBuffer(context, CL_MEM_READ_ONLY, input_bytes, 0, &status);
  CHECK(x && status == CL_SUCCESS);
  cl_mem y =
      clCreateBuffer(context, CL_MEM_READ_WRITE, input_bytes, 0, &status);
  CHECK(y && status == CL_SUCCESS);
  cl_mem ids =
      clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(indices), 0, &status);
  CHECK(ids && status == CL_SUCCESS);
  cl_mem z =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, input_bytes, 0, &status);
  CHECK(z && status == CL_SUCCESS);
  cl_mem g =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, gathered_bytes, 0, &status);
  CHECK(g && status == CL_SUCCESS);

  udononnxSession_t *first = 0, *second = 0, *duplicate = 0;
  CHECK(udononnxCreateSession(context, queue, "second", &second) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxCreateSession(context, queue, "first", &first) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxCreateSession(context, queue, "first", &duplicate) ==
        UDONONNX_STATUS_INVALID_STATE);
  CHECK(udononnxBindInput(first, "x", x, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(first, "y", y, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindInput(second, "a", y, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxRun(second) == UDONONNX_STATUS_MISSING_BINDING);
  CHECK(udononnxBindInput(second, "ids", ids, 1, index_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(second, "z", z, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(second, "g", g, 2, gathered_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(clEnqueueWriteBuffer(queue, ids, CL_TRUE, 0, sizeof(indices), indices,
                             0, 0, 0) == CL_SUCCESS);

  for (int run = 0; run < runs; ++run) {
    CHECK(clEnqueueWriteBuffer(queue, x, CL_TRUE, 0, input_bytes,
                               input + run * input_words, 0, 0,
                               0) == CL_SUCCESS);
    CHECK(udononnxRun(first) == UDONONNX_STATUS_SUCCESS);
    CHECK(udononnxRun(second) == UDONONNX_STATUS_SUCCESS);
    CHECK(clEnqueueReadBuffer(queue, z, CL_TRUE, 0, input_bytes,
                              relu + run * input_words, 0, 0, 0) == CL_SUCCESS);
    CHECK(clEnqueueReadBuffer(queue, g, CL_TRUE, 0, gathered_bytes,
                              gathered + run * gathered_words, 0, 0,
                              0) == CL_SUCCESS);
  }
  CHECK(udononnxReleaseSession(first) == UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxReleaseSession(second) == UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxCreateSession(context, queue, "first", &first) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxReleaseSession(first) == UDONONNX_STATUS_SUCCESS);
  CHECK(clReleaseMemObject(g) == CL_SUCCESS);
  CHECK(clReleaseMemObject(z) == CL_SUCCESS);
  CHECK(clReleaseMemObject(ids) == CL_SUCCESS);
  CHECK(clReleaseMemObject(y) == CL_SUCCESS);
  CHECK(clReleaseMemObject(x) == CL_SUCCESS);
  CHECK(clReleaseCommandQueue(queue) == CL_SUCCESS);
  return clReleaseContext(context);
}
