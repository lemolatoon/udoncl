#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("opencl_user_kernel_overflow");

static const char kernel_source[] = "user kernel of the Device library";
static cl_mem bias;
static cl_mem output;

/* Launches fill_rows over 8192 x 2 work items, which write 16384 words, onto
 * a 4096-word output buffer. */
UDONCL_EXPORT int run_overflow(void) {
  cl_platform_id platform;
  cl_device_id device;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel;
  const char *source = kernel_source;
  size_t global[2] = {8192, 2};
  size_t local[2] = {1, 1};

  (void)clGetPlatformIDs(1, &platform, 0);
  (void)clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  context = clCreateContext(0, 1, &device, 0, 0, 0);
  queue = clCreateCommandQueue(context, device, 0, 0);
  bias = clCreateBuffer(context, CL_MEM_READ_ONLY, 16 * sizeof(float), 0, 0);
  output =
      clCreateBuffer(context, CL_MEM_READ_WRITE, 4096 * sizeof(float), 0, 0);
  program = clCreateProgramWithSource(context, 1, &source, 0, 0);
  (void)clBuildProgram(program, 0, 0, 0, 0, 0);
  kernel = clCreateKernel(program, "fill_rows", 0);
  (void)clSetKernelArg(kernel, 0, sizeof(bias), &bias);
  (void)clSetKernelArg(kernel, 1, sizeof(output), &output);
  (void)clEnqueueNDRangeKernel(queue, kernel, 2, 0, global, local, 0, 0, 0);
  (void)clFinish(queue);
  (void)clReleaseKernel(kernel);
  (void)clReleaseProgram(program);
  (void)clReleaseMemObject(output);
  (void)clReleaseMemObject(bias);
  (void)clReleaseCommandQueue(queue);
  (void)clReleaseContext(context);
  return 0;
}
