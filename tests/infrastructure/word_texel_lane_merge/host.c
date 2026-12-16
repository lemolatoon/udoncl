#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

#define LANE_WORDS 1024

UDONCL_PROGRAM("word_texel_lane_merge");

static const char kernel_source[] = "lane merge kernel of the Device library";
static cl_mem value;
static cl_mem out;

/* Launches lane_merge once over LANE_WORDS words. */
UDONCL_EXPORT int run_lane_merge(void) {
  cl_platform_id platform;
  cl_device_id device;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel;
  const char *source = kernel_source;
  size_t global = LANE_WORDS;
  size_t local = 1;

  (void)clGetPlatformIDs(1, &platform, 0);
  (void)clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  context = clCreateContext(0, 1, &device, 0, 0, 0);
  queue = clCreateCommandQueue(context, device, 0, 0);
  value = clCreateBuffer(context, CL_MEM_READ_ONLY, LANE_WORDS * sizeof(float),
                         0, 0);
  out = clCreateBuffer(context, CL_MEM_WRITE_ONLY, LANE_WORDS * sizeof(float),
                       0, 0);
  program = clCreateProgramWithSource(context, 1, &source, 0, 0);
  (void)clBuildProgram(program, 0, 0, 0, 0, 0);
  kernel = clCreateKernel(program, "lane_merge", 0);
  (void)clSetKernelArg(kernel, 0, sizeof(value), &value);
  (void)clSetKernelArg(kernel, 1, sizeof(out), &out);
  (void)clEnqueueNDRangeKernel(queue, kernel, 1, 0, &global, &local, 0, 0, 0);
  (void)clFinish(queue);
  (void)clReleaseKernel(kernel);
  (void)clReleaseProgram(program);
  (void)clReleaseMemObject(out);
  (void)clReleaseMemObject(value);
  (void)clReleaseCommandQueue(queue);
  (void)clReleaseContext(context);
  return 0;
}
