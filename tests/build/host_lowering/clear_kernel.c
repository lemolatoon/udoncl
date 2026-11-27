/* A kernel handle that dispose releases and clears to 0, so a later export
 * sees that the kernel is gone and initialize may create it again. */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_clear_kernel");

#define WORDS 32

static float input_values[WORDS];
static float result[WORDS];
static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel scale;
static cl_mem input;
static cl_mem output;
static const char kernel_source[] = "kernels.cl";

/* Releases what exists and clears every handle. */
static void release_objects(void) {
  if (scale)
    clReleaseKernel(scale);
  if (program)
    clReleaseProgram(program);
  if (output)
    clReleaseMemObject(output);
  if (input)
    clReleaseMemObject(input);
  if (queue)
    clReleaseCommandQueue(queue);
  if (context)
    clReleaseContext(context);
  scale = 0;
  program = 0;
  output = input = 0;
  queue = 0;
  context = 0;
}

UDONCL_EXPORT int initialize(void) {
  cl_platform_id platform;
  cl_device_id device;
  const char *source = kernel_source;
  cl_int status;
  int index;
  if (scale)
    return CL_INVALID_OPERATION;
  for (index = 0; index < WORDS; ++index)
    input_values[index] = (float)index;
  status = clGetPlatformIDs(1, &platform, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  if (status != CL_SUCCESS)
    return status;
  context = clCreateContext(0, 1, &device, 0, 0, &status);
  if (status == CL_SUCCESS)
    queue = clCreateCommandQueue(context, device, 0, &status);
  if (status == CL_SUCCESS)
    input = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(input_values), 0,
                           &status);
  if (status == CL_SUCCESS)
    output =
        clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(result), 0, &status);
  if (status == CL_SUCCESS)
    status = clEnqueueWriteBuffer(queue, input, CL_FALSE, 0,
                                  sizeof(input_values), input_values, 0, 0, 0);
  if (status == CL_SUCCESS)
    program = clCreateProgramWithSource(context, 1, &source, 0, &status);
  if (status == CL_SUCCESS)
    status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status == CL_SUCCESS)
    scale = clCreateKernel(program, "host_lowering_scale", &status);
  if (status != CL_SUCCESS)
    release_objects();
  return status;
}

/* result = factor * input + 1; CL_INVALID_OPERATION once disposed. */
UDONCL_EXPORT int run(int factor) {
  float value = (float)factor;
  size_t global = WORDS;
  size_t local = 1;
  cl_int status;
  if (!scale)
    return CL_INVALID_OPERATION;
  status = clSetKernelArg(scale, 0, sizeof(input), &input);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(scale, 1, sizeof(output), &output);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(scale, 2, sizeof(value), &value);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueNDRangeKernel(queue, scale, 1, 0, &global, &local, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  return clEnqueueReadBuffer(queue, output, CL_TRUE, 0, sizeof(result), result,
                             0, 0, 0);
}

UDONCL_EXPORT float read_result(int index) {
  return result[index & (WORDS - 1)];
}

/* Releases everything initialize created; initialize may run again. */
UDONCL_EXPORT int dispose(void) {
  if (!scale)
    return CL_INVALID_OPERATION;
  release_objects();
  return CL_SUCCESS;
}
