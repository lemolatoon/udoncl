#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("dual_output");
UDONCL_PUBLIC(float) cl_mem source, plus, twice;
static cl_context context;
static cl_command_queue queue;
static cl_program program;
#ifndef DUAL_TYPED
static cl_kernel kernel;
#else
extern cl_int dual_output_launch(cl_program, cl_command_queue, cl_mem, cl_mem,
                                 cl_mem);
#endif

UDONCL_EXPORT cl_int initialize(void) {
  static const char placeholder[] = "dual_output";
  const char *text = placeholder;
  cl_platform_id platform;
  cl_device_id device;
  cl_int status = clGetPlatformIDs(1, &platform, 0);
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
  source =
      clCreateBuffer(context, CL_MEM_READ_ONLY, 16 * sizeof(float), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  plus = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 16 * sizeof(float), 0,
                        &status);
  if (status != CL_SUCCESS)
    return status;
  twice = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 16 * sizeof(float), 0,
                         &status);
  if (status != CL_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &text, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
#ifndef DUAL_TYPED
  kernel = clCreateKernel(program, "dual_output", &status);
#endif
  return status;
}

UDONCL_EXPORT cl_int run(void) {
#ifdef DUAL_TYPED
  cl_int status = dual_output_launch(program, queue, source, plus, twice);
  return status == CL_SUCCESS ? clFinish(queue) : status;
#else
  size_t count = 16;
  size_t local = 1;
  cl_event completed = 0;
  cl_int status = clSetKernelArg(kernel, 0, sizeof(source), &source);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(kernel, 1, sizeof(plus), &plus);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(kernel, 2, sizeof(twice), &twice);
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
