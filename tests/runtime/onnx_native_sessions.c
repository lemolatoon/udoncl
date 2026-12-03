/* A natively compiled Host with two UdonONNX models (onnx_native_host.h),
 * run by tests/boundary/onnx_native_sessions.py.
 *
 * usage: onnx-native-sessions FIRST SECOND OUTPUT
 *
 * FIRST and SECOND are model files (onnx_native_models.py) of "first"
 * (y = 2 x + 1, x and y float [1, 2, 4, 4]) and "second" (inputs a float
 * [1, 2, 4, 4] and ids int64 [2]; outputs z = Relu(a) and g = Gather of a
 * constant [5, 3] table by ids). Both sessions are live at once and found
 * by name; second runs on first's output. The program runs both twice (x,
 * then -x) and writes z and g of each run to OUTPUT as float32 words. */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <udononnxruntime.h>

#include "onnx_native_host.h"

#define WORDS 32
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #condition);  \
      return 1;                                                                \
    }                                                                          \
  } while (0)

static const int64_t tensor_dims[4] = {1, 2, 4, 4};
static const int64_t ids_dims[1] = {2};
static const int64_t gathered_dims[2] = {2, 3};

int main(int argc, char **argv) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  cl_context context;
  cl_command_queue queue;
  cl_int error = CL_SUCCESS;
  cl_mem x, y, ids, z, g;
  udononnxSession_t *first = 0, *second = 0, *unknown = 0;
  float input[WORDS], relu[WORDS], gathered[6];
  const int64_t indices[2] = {4, 1};
  FILE *output;
  int run, index;
  const char *models[2];
  if (argc != 4) {
    fprintf(stderr, "usage: onnx-native-sessions FIRST SECOND OUTPUT\n");
    return 2;
  }
  models[0] = argv[1];
  models[1] = argv[2];
  CHECK(onnxNativeHostLoadModels(models, 2) == 0);
  CHECK(clGetPlatformIDs(1, &platform, 0) == CL_SUCCESS);
  CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0) ==
        CL_SUCCESS);
  context = clCreateContext(0, 1, &device, 0, 0, &error);
  CHECK(context && error == CL_SUCCESS);
  queue = clCreateCommandQueue(context, device, 0, &error);
  CHECK(queue && error == CL_SUCCESS);
  x = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(input), 0, &error);
  y = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(input), 0, &error);
  ids = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(indices), 0, &error);
  z = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(relu), 0, &error);
  g = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(gathered), 0, &error);
  CHECK(x && y && ids && z && g && error == CL_SUCCESS);

  CHECK(udononnxCreateSession(context, queue, "nope", &unknown) ==
        UDONONNX_STATUS_INVALID_VALUE);
  CHECK(udononnxCreateSession(context, queue, "second", &second) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxCreateSession(context, queue, "first", &first) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxCreateSession(context, queue, "first", &unknown) ==
        UDONONNX_STATUS_INVALID_STATE);
  CHECK(udononnxBindInput(first, "x", x, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(first, "y", y, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindInput(second, "a", y, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxRun(second) == UDONONNX_STATUS_MISSING_BINDING);
  CHECK(udononnxBindInput(second, "ids", ids, 1, ids_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(second, "z", z, 4, tensor_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxBindOutput(second, "g", g, 2, gathered_dims, 0) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(clEnqueueWriteBuffer(queue, ids, CL_TRUE, 0, sizeof(indices), indices,
                             0, 0, 0) == CL_SUCCESS);

  output = fopen(argv[3], "wb");
  CHECK(output);
  for (run = 0; run < 2; ++run) {
    for (index = 0; index < WORDS; ++index)
      input[index] = (run ? -1.0f : 1.0f) * (0.25f * (float)index - 4.0f);
    CHECK(clEnqueueWriteBuffer(queue, x, CL_TRUE, 0, sizeof(input), input, 0, 0,
                               0) == CL_SUCCESS);
    CHECK(udononnxRun(first) == UDONONNX_STATUS_SUCCESS);
    CHECK(udononnxRun(second) == UDONONNX_STATUS_SUCCESS);
    CHECK(clEnqueueReadBuffer(queue, z, CL_TRUE, 0, sizeof(relu), relu, 0, 0,
                              0) == CL_SUCCESS);
    CHECK(clEnqueueReadBuffer(queue, g, CL_TRUE, 0, sizeof(gathered), gathered,
                              0, 0, 0) == CL_SUCCESS);
    CHECK(fwrite(relu, sizeof(relu), 1, output) == 1);
    CHECK(fwrite(gathered, sizeof(gathered), 1, output) == 1);
  }
  CHECK(fclose(output) == 0);
  CHECK(udononnxReleaseSession(first) == UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxReleaseSession(second) == UDONONNX_STATUS_SUCCESS);
  /* A released model may be created again. */
  CHECK(udononnxCreateSession(context, queue, "first", &first) ==
        UDONONNX_STATUS_SUCCESS);
  CHECK(udononnxReleaseSession(first) == UDONONNX_STATUS_SUCCESS);
  CHECK(clReleaseMemObject(g) == CL_SUCCESS);
  CHECK(clReleaseMemObject(z) == CL_SUCCESS);
  CHECK(clReleaseMemObject(ids) == CL_SUCCESS);
  CHECK(clReleaseMemObject(y) == CL_SUCCESS);
  CHECK(clReleaseMemObject(x) == CL_SUCCESS);
  CHECK(clReleaseCommandQueue(queue) == CL_SUCCESS);
  CHECK(clReleaseContext(context) == CL_SUCCESS);
  printf("ok dispatches=%u draws=%u device=\"%s\" uploads=%u readbacks=%u "
         "library_draws=%u\n",
         onnxNativeHostDispatches(), onnxNativeHostDraws(),
         onnxNativeHostDeviceName(), onnxNativeHostUploads(),
         onnxNativeHostReadbacks(), onnxNativeHostLibraryDraws());
  return 0;
}
