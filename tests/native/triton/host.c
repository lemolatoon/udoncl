#include "../support/FixtureABI.h"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("native_triton_test");

#if defined(UDONCL_TEST_LFM2_ARGMAX)
extern cl_int lfm2_argmax_triton_launch(cl_program program,
                                        cl_command_queue queue, cl_mem x,
                                        cl_mem output);
#define X_WORDS 65536
#if defined(UDONCL_TEST_LFM2_PADDED_OUTPUT)
#define OUTPUT_WORDS 4
#else
#define OUTPUT_WORDS 1
#endif
#elif defined(UDONCL_TEST_GUARDED_INDIRECT)
extern cl_int guarded_indirect_gather_launch(cl_program program,
                                             cl_command_queue queue, cl_mem x,
                                             cl_mem y, cl_mem output);
#define X_WORDS 16
#define Y_WORDS 32
#define OUTPUT_WORDS 32
#elif defined(UDONCL_TEST_DUAL_OUTPUT)
extern cl_int dual_output_launch(cl_program program, cl_command_queue queue,
                                 cl_mem x, cl_mem plus, cl_mem twice);
#define X_WORDS 16
#define OUTPUT_WORDS 32
#elif defined(UDONCL_TEST_ROW_SUM)
extern cl_int row_sum_kernel_launch(cl_program program, cl_command_queue queue,
                                    cl_mem x, cl_mem output, cl_int count);
#define X_WORDS (3 * 259)
#define OUTPUT_WORDS 3
#elif defined(UDONCL_TEST_ROW_SQUARE_SUM)
extern cl_int row_square_sum_kernel_launch(cl_program program,
                                           cl_command_queue queue, cl_mem x,
                                           cl_mem output);
#define X_WORDS (32 * 64)
#define OUTPUT_WORDS 32
#elif defined(UDONCL_TEST_TENSOR_VIEW)
extern cl_int transposed_affine_launch(cl_program program,
                                       cl_command_queue queue, cl_mem x,
                                       cl_mem output);
#define X_WORDS 32
#define OUTPUT_WORDS 32
#elif defined(UDONCL_TEST_LONG_ROW_SUM)
extern cl_int long_row_sum_launch(cl_program program, cl_command_queue queue,
                                  cl_mem x, cl_mem output, cl_int count);
#define X_WORDS (3 * 8193)
#define OUTPUT_WORDS 3
#elif defined(UDONCL_TEST_DOT)
extern cl_int TRITON_DOT_LAUNCH(cl_program program, cl_command_queue queue,
                                cl_mem x, cl_mem y,
#ifdef Z_WORDS
                                cl_mem z,
#endif
                                cl_mem output);
#else
extern cl_int masked_add_launch(cl_program program, cl_command_queue queue,
                                cl_mem x, cl_mem y, cl_mem output,
                                cl_int count);
#define X_WORDS 512
#define Y_WORDS 512
#define OUTPUT_WORDS 512
#define MASKED_ADD
#endif

static const char source[] = "Triton Device test";
static uint32_t x_words[X_WORDS], output_words[OUTPUT_WORDS];
#ifdef Y_WORDS
static uint32_t y_words[Y_WORDS];
static cl_mem y;
#endif
#ifdef Z_WORDS
static uint32_t z_words[Z_WORDS];
static cl_mem z;
#endif
static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_mem x, output;
#ifdef UDONCL_TEST_DUAL_OUTPUT
static cl_mem twice;
#endif

UDONCL_EXPORT cl_int fixture_set_input(cl_int port, cl_int index,
                                       uint32_t word) {
  if (index < 0)
    return CL_INVALID_VALUE;
  switch (port) {
  case 0:
    if (index >= X_WORDS)
      return CL_INVALID_VALUE;
    x_words[index] = word;
    break;
#ifdef Y_WORDS
  case 1:
    if (index >= Y_WORDS)
      return CL_INVALID_VALUE;
    y_words[index] = word;
    break;
#elif defined(UDONCL_TEST_LFM2_PADDED_OUTPUT)
  case 1:
    if (index >= OUTPUT_WORDS)
      return CL_INVALID_VALUE;
    output_words[index] = word;
    break;
#endif
#if defined(Z_WORDS)
  case 2:
    if (index >= Z_WORDS)
      return CL_INVALID_VALUE;
    z_words[index] = word;
    break;
#elif defined(MASKED_ADD)
  case 2:
    if (index >= OUTPUT_WORDS)
      return CL_INVALID_VALUE;
    output_words[index] = word;
    break;
#endif
  default:
    return CL_INVALID_VALUE;
  }
  return CL_SUCCESS;
}

UDONCL_EXPORT uint32_t fixture_get_output(cl_int index) {
  return output_words[index];
}

static cl_int release(cl_int status) {
  if (program) {
    clReleaseProgram(program);
    program = 0;
  }
  if (output) {
    clReleaseMemObject(output);
    output = 0;
  }
#ifdef UDONCL_TEST_DUAL_OUTPUT
  if (twice) {
    clReleaseMemObject(twice);
    twice = 0;
  }
#endif
#ifdef Y_WORDS
  if (y) {
    clReleaseMemObject(y);
    y = 0;
  }
#endif
#ifdef Z_WORDS
  if (z) {
    clReleaseMemObject(z);
    z = 0;
  }
#endif
  if (x) {
    clReleaseMemObject(x);
    x = 0;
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
#ifdef MASKED_ADD
  if (count <= 0 || count > 512)
    return CL_INVALID_VALUE;
#elif defined(UDONCL_TEST_ROW_SUM)
  if (count < 0 || count > 259)
    return CL_INVALID_VALUE;
#elif defined(UDONCL_TEST_LONG_ROW_SUM)
  if (count < 0 || count > 8193)
    return CL_INVALID_VALUE;
#else
  (void)count;
#endif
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
  x = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(x_words), 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
#ifdef Y_WORDS
  y = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(y_words), 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
#endif
#ifdef Z_WORDS
  z = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(z_words), 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
#endif
#ifdef UDONCL_TEST_DUAL_OUTPUT
  output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(output_words) / 2,
                          0, &status);
  if (status != CL_SUCCESS)
    return release(status);
  twice = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(output_words) / 2,
                         0, &status);
#else
  output = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(output_words), 0,
                          &status);
#endif
  if (status != CL_SUCCESS)
    return release(status);

  status = clEnqueueWriteBuffer(queue, x, CL_TRUE, 0, sizeof(x_words), x_words,
                                0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#ifdef Y_WORDS
  status = clEnqueueWriteBuffer(queue, y, CL_TRUE, 0, sizeof(y_words), y_words,
                                0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#endif
#ifdef Z_WORDS
  status = clEnqueueWriteBuffer(queue, z, CL_TRUE, 0, sizeof(z_words), z_words,
                                0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#endif
#if defined(MASKED_ADD) || defined(UDONCL_TEST_LFM2_PADDED_OUTPUT)
  status = clEnqueueWriteBuffer(queue, output, CL_TRUE, 0, sizeof(output_words),
                                output_words, 0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#endif
  const char *program_source = source;
  program = clCreateProgramWithSource(context, 1, &program_source, 0, &status);
  if (status != CL_SUCCESS)
    return release(status);
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
#if defined(UDONCL_TEST_LFM2_ARGMAX)
  status = lfm2_argmax_triton_launch(program, queue, x, output);
#elif defined(UDONCL_TEST_GUARDED_INDIRECT)
  status = guarded_indirect_gather_launch(program, queue, x, y, output);
#elif defined(UDONCL_TEST_DUAL_OUTPUT)
  status = dual_output_launch(program, queue, x, output, twice);
#elif defined(UDONCL_TEST_ROW_SUM)
  status = row_sum_kernel_launch(program, queue, x, output, count);
#elif defined(UDONCL_TEST_ROW_SQUARE_SUM)
  status = row_square_sum_kernel_launch(program, queue, x, output);
#elif defined(UDONCL_TEST_TENSOR_VIEW)
  status = transposed_affine_launch(program, queue, x, output);
#elif defined(UDONCL_TEST_LONG_ROW_SUM)
  status = long_row_sum_launch(program, queue, x, output, count);
#elif defined(UDONCL_TEST_DOT)
#ifdef Z_WORDS
  status = TRITON_DOT_LAUNCH(program, queue, x, y, z, output);
#else
  status = TRITON_DOT_LAUNCH(program, queue, x, y, output);
#endif
#else
  status = masked_add_launch(program, queue, x, y, output, count);
#endif
  if (status != CL_SUCCESS)
    return release(status);
#ifdef UDONCL_TEST_DUAL_OUTPUT
  status = clEnqueueReadBuffer(queue, output, CL_TRUE, 0,
                               sizeof(output_words) / 2, output_words, 0, 0, 0);
  if (status != CL_SUCCESS)
    return release(status);
  status =
      clEnqueueReadBuffer(queue, twice, CL_TRUE, 0, sizeof(output_words) / 2,
                          output_words + OUTPUT_WORDS / 2, 0, 0, 0);
#else
  status = clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(output_words),
                               output_words, 0, 0, 0);
#endif
  return release(status);
}
