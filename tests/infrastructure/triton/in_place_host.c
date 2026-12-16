#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("increment");
UDONCL_PUBLIC(float) cl_mem values;
static cl_command_queue queue;
static cl_program program;
#ifndef IN_PLACE_TYPED
static cl_kernel kernel;
#else
extern cl_int increment_launch(cl_program, cl_command_queue, cl_mem);
#endif

UDONCL_EXPORT cl_int initialize(void) {
  static const char placeholder[] = "increment";
  const char *text = placeholder;
  cl_platform_id platform;
  cl_device_id device;
  cl_int status = clGetPlatformIDs(1, &platform, 0);
  if (status != CL_SUCCESS)
    return status;
  status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  if (status != CL_SUCCESS)
    return status;
  cl_context context = clCreateContext(0, 1, &device, 0, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  queue = clCreateCommandQueue(context, device, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  values = clCreateBuffer(context, CL_MEM_READ_WRITE, 20 * sizeof(float), 0,
                          &status);
  if (status != CL_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &text, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
#ifndef IN_PLACE_TYPED
  kernel = clCreateKernel(program, "increment", &status);
#endif
  return status;
}

UDONCL_EXPORT cl_int run(void) {
#ifdef IN_PLACE_TYPED
  cl_int status = increment_launch(program, queue, values);
  return status == CL_SUCCESS ? clFinish(queue) : status;
#else
  size_t count = 16;
  size_t local = 1;
  cl_event completed = 0;
  cl_int status = clSetKernelArg(kernel, 0, sizeof(values), &values);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueNDRangeKernel(queue, kernel, 1, 0, &count, &local, 0, 0,
                                  &completed);
  if (status != CL_SUCCESS)
    return status;
  status = clWaitForEvents(1, &completed);
  cl_int released = clReleaseEvent(completed);
  return status == CL_SUCCESS ? released : status;
#endif
}
