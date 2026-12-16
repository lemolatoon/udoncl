#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("long_row_sum");
UDONCL_PUBLIC(float) cl_mem source, output;
static cl_command_queue queue;
static cl_program program;

extern cl_int long_row_sum_launch(cl_program, cl_command_queue, cl_mem, cl_mem,
                                  cl_int);

UDONCL_EXPORT cl_int initialize(void) {
  static const char placeholder[] = "long_row_sum";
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
  source = clCreateBuffer(context, CL_MEM_READ_ONLY, 24579 * sizeof(float), 0,
                          &status);
  if (status != CL_SUCCESS)
    return status;
  output =
      clCreateBuffer(context, CL_MEM_WRITE_ONLY, 3 * sizeof(float), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &text, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  return clBuildProgram(program, 0, 0, 0, 0, 0);
}

UDONCL_EXPORT cl_int run(void) {
  cl_int status = long_row_sum_launch(program, queue, source, output, 8193);
  return status == CL_SUCCESS ? clFinish(queue) : status;
}
