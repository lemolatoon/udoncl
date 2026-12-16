/* Creates three kernels by name. The OpenCL runtime finds the id of a kernel
 * name in a generated table that compares it with its own string literals,
 * private globals that clang names @.str, @.str.1, ... per module, like the
 * Host's own literals. Linking the runtime into the Host must keep both sets
 * apart, or a name compares with a Host literal of another kernel and
 * clCreateKernel returns CL_INVALID_KERNEL_NAME (or another kernel). */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("host_lowering_kernel_names");

#define WORDS 32

static float input_values[WORDS];
static float result[WORDS];
static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel name_a, name_b, name_c;
static cl_mem input, middle, output;
static const char kernel_source[] = "kernel_names.cl";

UDONCL_EXPORT int initialize(void) {
  cl_platform_id platform;
  cl_device_id device;
  const char *source = kernel_source;
  cl_int status;
  int index;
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
    middle =
        clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(result), 0, &status);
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
    name_a = clCreateKernel(program, "host_lowering_name_a", &status);
  if (status == CL_SUCCESS)
    name_b = clCreateKernel(program, "host_lowering_name_b", &status);
  if (status == CL_SUCCESS)
    name_c = clCreateKernel(program, "host_lowering_name_c", &status);
  return status;
}

/* middle = input + 1, output = middle * 2, middle = output + 3: the result
 * is middle, 2 * input + 5. Each kernel is launched from its own site. */
UDONCL_EXPORT int run(int unused) {
  size_t global = WORDS;
  size_t local = 1;
  cl_int status;
  (void)unused;
  status = clSetKernelArg(name_a, 0, sizeof(input), &input);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(name_a, 1, sizeof(middle), &middle);
  if (status != CL_SUCCESS)
    return status;
  status =
      clEnqueueNDRangeKernel(queue, name_a, 1, 0, &global, &local, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(name_b, 0, sizeof(middle), &middle);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(name_b, 1, sizeof(output), &output);
  if (status != CL_SUCCESS)
    return status;
  status =
      clEnqueueNDRangeKernel(queue, name_b, 1, 0, &global, &local, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(name_c, 0, sizeof(output), &output);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(name_c, 1, sizeof(middle), &middle);
  if (status != CL_SUCCESS)
    return status;
  status =
      clEnqueueNDRangeKernel(queue, name_c, 1, 0, &global, &local, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  return clEnqueueReadBuffer(queue, middle, CL_TRUE, 0, sizeof(result), result,
                             0, 0, 0);
}

UDONCL_EXPORT float read_result(int index) {
  return result[index & (WORDS - 1)];
}

UDONCL_EXPORT int dispose(void) {
  clReleaseKernel(name_c);
  clReleaseKernel(name_b);
  clReleaseKernel(name_a);
  clReleaseProgram(program);
  clReleaseMemObject(output);
  clReleaseMemObject(middle);
  clReleaseMemObject(input);
  clReleaseCommandQueue(queue);
  clReleaseContext(context);
  return CL_SUCCESS;
}
