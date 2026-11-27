/* A Host helper that takes the input buffer of a launch as a cl_mem
 * parameter: run() calls it once with `first` and once with `second`, so the
 * kernel launch inside it binds a different static buffer at each call site.
 */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_buffer_helper");

#define WORDS 32

static float first_values[WORDS];
static float second_values[WORDS];
static float first_result[WORDS];
static float second_result[WORDS];
static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel scale;
static cl_mem first;
static cl_mem second;
static cl_mem output;
static const char kernel_source[] = "kernels.cl";

UDONCL_EXPORT int initialize(void) {
  cl_platform_id platform;
  cl_device_id device;
  const char *source = kernel_source;
  cl_int status;
  int index;
  for (index = 0; index < WORDS; ++index) {
    first_values[index] = (float)index;
    second_values[index] = 100.0f + (float)index;
  }
  status = clGetPlatformIDs(1, &platform, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  if (status != CL_SUCCESS)
    return status;
  context = clCreateContext(0, 1, &device, 0, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  queue = clCreateCommandQueue(context, device, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  first = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(first_values), 0,
                         &status);
  if (status != CL_SUCCESS)
    return status;
  second = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(second_values), 0,
                          &status);
  if (status != CL_SUCCESS)
    return status;
  output = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(first_result), 0,
                          &status);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueWriteBuffer(queue, first, CL_FALSE, 0, sizeof(first_values),
                                first_values, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueWriteBuffer(queue, second, CL_FALSE, 0,
                                sizeof(second_values), second_values, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &source, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  scale = clCreateKernel(program, "host_lowering_scale", &status);
  return status;
}

/* output = factor * input + 1 on the input buffer the caller names. */
static cl_int scale_from(cl_mem input, float factor) {
  size_t global = WORDS;
  size_t local = 1;
  cl_int status;
  status = clSetKernelArg(scale, 0, sizeof(cl_mem), &input);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(scale, 1, sizeof(cl_mem), &output);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(scale, 2, sizeof(float), &factor);
  if (status != CL_SUCCESS)
    return status;
  return clEnqueueNDRangeKernel(queue, scale, 1, 0, &global, &local, 0, 0, 0);
}

/* first_result = factor * first + 1, then second_result = factor * second + 1
 * through the same helper. */
UDONCL_EXPORT int run(int factor) {
  cl_int status = scale_from(first, (float)factor);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(first_result),
                               first_result, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  status = scale_from(second, (float)factor);
  if (status != CL_SUCCESS)
    return status;
  return clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(second_result),
                             second_result, 0, 0, 0);
}

/* Words 0 to 31 of the first result, then 32 to 63 of the second. */
UDONCL_EXPORT float read_result(int index) {
  return index < WORDS ? first_result[index & (WORDS - 1)]
                       : second_result[index & (WORDS - 1)];
}

UDONCL_EXPORT int dispose(void) {
  clReleaseKernel(scale);
  clReleaseProgram(program);
  clReleaseMemObject(output);
  clReleaseMemObject(second);
  clReleaseMemObject(first);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
  return CL_SUCCESS;
}
