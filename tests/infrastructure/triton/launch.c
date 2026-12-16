#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("triton_consumer");

extern cl_int add_kernel_launch(cl_program program, cl_command_queue queue,
                                cl_mem x, cl_mem y, cl_mem output,
                                cl_int count);

static const char source[] = "Triton vector addition";
static cl_mem x, y, output;
static float x_values[259], y_values[259], result[259];

UDONCL_EXPORT cl_int run_add(cl_int count) {
  cl_platform_id platform;
  cl_device_id device;
  const char *program_source = source;
  size_t bytes = sizeof(result);
  (void)clGetPlatformIDs(1, &platform, 0);
  (void)clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  cl_context context = clCreateContext(0, 1, &device, 0, 0, 0);
  cl_command_queue queue = clCreateCommandQueue(context, device, 0, 0);
  x = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, 0, 0);
  y = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, 0, 0);
  output = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, 0, 0);
  for (int index = 0; index < 259; ++index) {
    x_values[index] = (float)index;
    y_values[index] = 2.0f * (float)index;
  }
  (void)clEnqueueWriteBuffer(queue, x, CL_FALSE, 0, bytes, x_values, 0, 0, 0);
  (void)clEnqueueWriteBuffer(queue, y, CL_FALSE, 0, bytes, y_values, 0, 0, 0);
  cl_program program =
      clCreateProgramWithSource(context, 1, &program_source, 0, 0);
  (void)clBuildProgram(program, 0, 0, 0, 0, 0);
  cl_int status = add_kernel_launch(program, queue, x, y, output, count);
  (void)clEnqueueReadBuffer(queue, output, CL_TRUE, 0, bytes, result, 0, 0, 0);
  (void)clReleaseProgram(program);
  (void)clReleaseMemObject(output);
  (void)clReleaseMemObject(y);
  (void)clReleaseMemObject(x);
  (void)clReleaseCommandQueue(queue);
  (void)clReleaseContext(context);
  return status;
}

UDONCL_EXPORT float add_result(int index) { return result[index]; }
