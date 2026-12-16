#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("fragment_arithmetic");

static const float samples[] = {2.5f, -3.0f, 0.0f,  -0.0f,
                                0.5f, -0.5f, 1.25f, 17.0f};
static const char source_text[] = "fragment arithmetic kernels";
static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel square, twice;
static cl_mem input, squared, doubled;
static float square_result, twice_result;

#define TRY(expr)                                                              \
  do {                                                                         \
    cl_int result = (expr);                                                    \
    if (result != CL_SUCCESS)                                                  \
      return result;                                                           \
  } while (0)

UDONCL_EXPORT int initialize(void) {
  cl_platform_id platform;
  cl_device_id device;
  cl_int status;
  const char *source = source_text;
  TRY(clGetPlatformIDs(1, &platform, 0));
  TRY(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0));
  context = clCreateContext(0, 1, &device, 0, 0, &status);
  TRY(status);
  queue = clCreateCommandQueue(context, device, 0, &status);
  TRY(status);
  program = clCreateProgramWithSource(context, 1, &source, 0, &status);
  TRY(status);
  TRY(clBuildProgram(program, 0, 0, 0, 0, 0));
  square = clCreateKernel(program, "square", &status);
  TRY(status);
  twice = clCreateKernel(program, "twice", &status);
  TRY(status);
  input = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float), 0, &status);
  TRY(status);
  squared =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float), 0, &status);
  TRY(status);
  doubled =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float), 0, &status);
  TRY(status);
  return CL_SUCCESS;
}

UDONCL_EXPORT int run(int index) {
  const float value = samples[index & 7];
  const size_t one = 1;
  TRY(clEnqueueWriteBuffer(queue, input, CL_TRUE, 0, sizeof(value), &value, 0,
                           0, 0));
  TRY(clSetKernelArg(square, 0, sizeof(input), &input));
  TRY(clSetKernelArg(square, 1, sizeof(squared), &squared));
  TRY(clEnqueueNDRangeKernel(queue, square, 1, 0, &one, &one, 0, 0, 0));
  TRY(clSetKernelArg(twice, 0, sizeof(input), &input));
  TRY(clSetKernelArg(twice, 1, sizeof(doubled), &doubled));
  TRY(clEnqueueNDRangeKernel(queue, twice, 1, 0, &one, &one, 0, 0, 0));
  TRY(clEnqueueReadBuffer(queue, squared, CL_TRUE, 0, sizeof(float),
                          &square_result, 0, 0, 0));
  TRY(clEnqueueReadBuffer(queue, doubled, CL_TRUE, 0, sizeof(float),
                          &twice_result, 0, 0, 0));
  return CL_SUCCESS;
}

UDONCL_EXPORT float read_result(int index) {
  switch (index) {
  case 0:
    return square_result;
  case 1:
    return twice_result;
  case 2:
    return square_result + 1.0f;
  default:
    return twice_result + 1.0f;
  }
}

UDONCL_EXPORT int dispose(void) {
  TRY(clReleaseMemObject(input));
  TRY(clReleaseMemObject(squared));
  TRY(clReleaseMemObject(doubled));
  TRY(clReleaseKernel(square));
  TRY(clReleaseKernel(twice));
  TRY(clReleaseProgram(program));
  TRY(clReleaseCommandQueue(queue));
  TRY(clReleaseContext(context));
  return CL_SUCCESS;
}
