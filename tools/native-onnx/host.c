#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/export.h>
#include <udononnxruntime.h>

UDONCL_PROGRAM("native_onnx_test");

#include "fixture-model.h"

static cl_context context;
static cl_command_queue queue;
static udononnxSession_t *session;

// Expand each port to its own global handle and call site so the compiler sees
// the same statically sized OpenCL allocations for any number of graph ports.
#define DECLARE_BUFFER(port, index) static cl_mem port;
UDONCL_TEST_INPUTS(DECLARE_BUFFER)
UDONCL_TEST_OUTPUTS(DECLARE_BUFFER)
#undef DECLARE_BUFFER

#ifdef UDONCL_NATIVE_ONNX_BULK_IO
#define PORT_BYTES(port, index)                                                \
  if (ordinal == index)                                                        \
    return sizeof(port##_words);
#define PORT_OFFSET(port, index)                                               \
  if (ordinal == index)                                                        \
    return (uint32_t)(uintptr_t)port##_words;

UDONCL_EXPORT uint32_t native_onnx_input_bytes(uint32_t ordinal) {
  UDONCL_TEST_INPUTS(PORT_BYTES)
  return 0;
}

UDONCL_EXPORT uint32_t native_onnx_input_offset(uint32_t ordinal) {
  UDONCL_TEST_INPUTS(PORT_OFFSET)
  return 0;
}

UDONCL_EXPORT uint32_t native_onnx_output_bytes(uint32_t ordinal) {
  UDONCL_TEST_OUTPUTS(PORT_BYTES)
  return 0;
}

UDONCL_EXPORT uint32_t native_onnx_output_offset(uint32_t ordinal) {
  UDONCL_TEST_OUTPUTS(PORT_OFFSET)
  return 0;
}
#undef PORT_OFFSET
#undef PORT_BYTES
#else
UDONCL_EXPORT cl_int fixture_set_input(cl_int port, cl_int index,
                                       uint32_t word) {
  if (index < 0)
    return CL_INVALID_VALUE;
#define SET_INPUT(symbol, ordinal)                                             \
  if (port == ordinal &&                                                       \
      (size_t)index < sizeof(symbol##_words) / sizeof(word)) {                 \
    symbol##_words[index] = word;                                              \
    return CL_SUCCESS;                                                         \
  }
  UDONCL_TEST_INPUTS(SET_INPUT)
#undef SET_INPUT
  return CL_INVALID_VALUE;
}

UDONCL_EXPORT uint32_t fixture_get_output(cl_int index) {
  size_t remaining = (size_t)index;
#define GET_OUTPUT(symbol, ordinal)                                            \
  do {                                                                         \
    const size_t count = sizeof(symbol##_words) / sizeof(uint32_t);            \
    if (remaining < count)                                                     \
      return symbol##_words[remaining];                                        \
    remaining -= count;                                                        \
  } while (0);
  UDONCL_TEST_OUTPUTS(GET_OUTPUT)
#undef GET_OUTPUT
  return 0;
}
#endif

static cl_int release(cl_int status) {
  if (session) {
    udononnxReleaseSession(session);
    session = 0;
  }
#define RELEASE_BUFFER(port, index)                                            \
  if (port) {                                                                  \
    clReleaseMemObject(port);                                                  \
    port = 0;                                                                  \
  }
  UDONCL_TEST_OUTPUTS(RELEASE_BUFFER)
  UDONCL_TEST_INPUTS(RELEASE_BUFFER)
#undef RELEASE_BUFFER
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

#define CREATE_BUFFER(port, flags)                                             \
  port = clCreateBuffer(context, flags,                                        \
                        port##_capacity_words * sizeof(uint32_t), 0, &status); \
  if (status != CL_SUCCESS)                                                    \
    return release(status);
#define CREATE_INPUT(port, index) CREATE_BUFFER(port, CL_MEM_READ_ONLY)
#define CREATE_OUTPUT(port, index) CREATE_BUFFER(port, CL_MEM_WRITE_ONLY)
  UDONCL_TEST_INPUTS(CREATE_INPUT)
  UDONCL_TEST_OUTPUTS(CREATE_OUTPUT)
#undef CREATE_OUTPUT
#undef CREATE_INPUT
#undef CREATE_BUFFER

  udononnxStatus_t onnx_status =
      udononnxCreateSession(context, queue, "model", &session);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#define BIND_PORT(port, bind)                                                  \
  onnx_status = bind(session, port##_name, port, port##_rank, port##_dims, 0); \
  if (onnx_status != UDONONNX_STATUS_SUCCESS)                                  \
    return release(onnx_status);
#define BIND_INPUT(port, index) BIND_PORT(port, udononnxBindInput)
#define BIND_OUTPUT(port, index) BIND_PORT(port, udononnxBindOutput)
  UDONCL_TEST_INPUTS(BIND_INPUT)
  UDONCL_TEST_OUTPUTS(BIND_OUTPUT)
#undef BIND_OUTPUT
#undef BIND_INPUT
#undef BIND_PORT

#define WRITE_INPUT(port, index)                                               \
  status = clEnqueueWriteBuffer(queue, port, CL_TRUE, 0, sizeof(port##_words), \
                                port##_words, 0, 0, 0);                        \
  if (status != CL_SUCCESS)                                                    \
    return release(status);
  UDONCL_TEST_INPUTS(WRITE_INPUT)
#undef WRITE_INPUT
  onnx_status = udononnxRun(session);
  if (onnx_status != UDONONNX_STATUS_SUCCESS)
    return release(onnx_status);
#define READ_OUTPUT(port, index)                                               \
  status = clEnqueueReadBuffer(queue, port, CL_TRUE, 0, sizeof(port##_words),  \
                               port##_words, 0, 0, 0);                         \
  if (status != CL_SUCCESS)                                                    \
    return release(status);
  UDONCL_TEST_OUTPUTS(READ_OUTPUT)
#undef READ_OUTPUT
  return release(CL_SUCCESS);
}
