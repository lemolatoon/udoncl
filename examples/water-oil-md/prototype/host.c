#define CL_TARGET_OPENCL_VERSION 120
#include "state.h"
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("water_oil_probe");

UDONCL_PUBLIC(float) cl_mem source;
UDONCL_PUBLIC(float) cl_mem particles;

static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel kernel;
static int initialized;
static const char kernel_source[] = "device.cl";
static float result[PROBE_WORDS];

UDONCL_EXPORT int initialize(void) {
  cl_int status;
  if (initialized)
    return CL_INVALID_OPERATION;

  context = clCreateContext(0, 0, 0, 0, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  queue = clCreateCommandQueue(context, 0, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  const char *source_name = kernel_source;
  program = clCreateProgramWithSource(context, 1, &source_name, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  kernel = clCreateKernel(program, "displace", &status);
  if (status != CL_SUCCESS)
    return status;
  source = clCreateBuffer(context, CL_MEM_READ_WRITE, PROBE_BYTES, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  particles =
      clCreateBuffer(context, CL_MEM_READ_WRITE, PROBE_BYTES, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  initialized = 1;
  return CL_SUCCESS;
}

UDONCL_EXPORT int run_probe(void) {
  const size_t work = PROBE_WORDS;
  const size_t local = 1;
  if (!initialized)
    return CL_INVALID_OPERATION;

  cl_int status = clSetKernelArg(kernel, 0, sizeof(cl_mem), &source);
  if (status != CL_SUCCESS)
    return status;
  status = clSetKernelArg(kernel, 1, sizeof(cl_mem), &particles);
  if (status != CL_SUCCESS)
    return status;
  status = clEnqueueNDRangeKernel(queue, kernel, 1, 0, &work, &local, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  return clEnqueueReadBuffer(queue, particles, CL_TRUE, 0, PROBE_BYTES, result,
                             0, 0, 0);
}
