/* Minimal test driver of the water MD Device kernels: it launches every
 * kernel once with its fixed NDRange so the Unity library build derives the
 * kernel entries. It is not the example's Host. */
#define CL_TARGET_OPENCL_VERSION 120
#include "../../../examples/water-md/water_md.h"
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("water_md_kernels");

static const char kernel_source[] = "water MD kernels of the Device library";
static cl_mem state_a;
static cl_mem state_b;
static cl_mem counts;
static cl_mem list;
static cl_mem mutual;
static cl_mem force;
static cl_mem temperature;
static cl_mem order;
static cl_mem fraction;

/* Each launch site states its constant NDRange: 8192 columns by `rows`, or
 * one row of `words`. */
#define LAUNCH_ROWS(kernel, rows)                                              \
  do {                                                                         \
    size_t global[2] = {8192, (rows)};                                         \
    size_t local[2] = {1, 1};                                                  \
    (void)clEnqueueNDRangeKernel(queue, (kernel), 2, 0, global, local, 0, 0,   \
                                 0);                                           \
  } while (0)
#define LAUNCH_ROW(kernel, words)                                              \
  do {                                                                         \
    size_t global = (words);                                                   \
    size_t local = 1;                                                          \
    (void)clEnqueueNDRangeKernel(queue, (kernel), 1, 0, &global, &local, 0, 0, \
                                 0);                                           \
  } while (0)

UDONCL_EXPORT int water_md_test_launch(void) {
  cl_platform_id platform;
  cl_device_id device;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel count;
  cl_kernel build;
  cl_kernel filter;
  cl_kernel forces;
  cl_kernel drift;
  cl_kernel kick;
  cl_kernel tetrahedral;
  cl_kernel liquid;
  float dt = 10.0f, gravity = 0.0f, friction = 0.001f;
  unsigned step = 0u, seed = 1u;
  const char *source = kernel_source;

  (void)clGetPlatformIDs(1, &platform, 0);
  (void)clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, 0);
  context = clCreateContext(0, 1, &device, 0, 0, 0);
  queue = clCreateCommandQueue(context, device, 0, 0);
  state_a = clCreateBuffer(context, CL_MEM_READ_WRITE,
                           WATER_PARTICLES * 8u * 4u, 0, 0);
  state_b = clCreateBuffer(context, CL_MEM_READ_WRITE,
                           WATER_PARTICLES * 8u * 4u, 0, 0);
  counts = clCreateBuffer(context, CL_MEM_READ_WRITE, WATER_PARTICLES * 4u * 4u,
                          0, 0);
  list = clCreateBuffer(context, CL_MEM_READ_WRITE,
                        WATER_PARTICLES * WATER_NEIGHBORS * 4u, 0, 0);
  mutual = clCreateBuffer(context, CL_MEM_READ_WRITE,
                          WATER_PARTICLES * WATER_NEIGHBORS * 4u, 0, 0);
  force = clCreateBuffer(context, CL_MEM_READ_WRITE, WATER_PARTICLES * 4u * 4u,
                         0, 0);
  temperature =
      clCreateBuffer(context, CL_MEM_READ_WRITE, WATER_CELLS * 4u, 0, 0);
  order = clCreateBuffer(context, CL_MEM_READ_WRITE, WATER_PARTICLES * 4u * 4u,
                         0, 0);
  fraction =
      clCreateBuffer(context, CL_MEM_READ_WRITE, WATER_CELLS * 4u * 4u, 0, 0);
  program = clCreateProgramWithSource(context, 1, &source, 0, 0);
  (void)clBuildProgram(program, 0, 0, 0, 0, 0);

  /* Neighbor list rebuild. */
  count = clCreateKernel(program, "water_neighbor_count", 0);
  (void)clSetKernelArg(count, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(count, 1, sizeof(counts), &counts);
  LAUNCH_ROWS(count, 2);
  build = clCreateKernel(program, "water_neighbor_build", 0);
  (void)clSetKernelArg(build, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(build, 1, sizeof(counts), &counts);
  (void)clSetKernelArg(build, 2, sizeof(list), &list);
  LAUNCH_ROWS(build, 8);
  filter = clCreateKernel(program, "water_neighbor_mutual", 0);
  (void)clSetKernelArg(filter, 0, sizeof(list), &list);
  (void)clSetKernelArg(filter, 1, sizeof(mutual), &mutual);
  LAUNCH_ROWS(filter, 8);

  /* One step. */
  forces = clCreateKernel(program, "water_force", 0);
  (void)clSetKernelArg(forces, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(forces, 1, sizeof(mutual), &mutual);
  (void)clSetKernelArg(forces, 2, sizeof(force), &force);
  LAUNCH_ROWS(forces, 2);
  /* State A -> B. */
  drift = clCreateKernel(program, "water_drift", 0);
  (void)clSetKernelArg(drift, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(drift, 1, sizeof(force), &force);
  (void)clSetKernelArg(drift, 2, sizeof(temperature), &temperature);
  (void)clSetKernelArg(drift, 3, sizeof(state_b), &state_b);
  (void)clSetKernelArg(drift, 4, sizeof(dt), &dt);
  (void)clSetKernelArg(drift, 5, sizeof(gravity), &gravity);
  LAUNCH_ROWS(drift, 4);
  /* State B -> A. */
  kick = clCreateKernel(program, "water_kick", 0);
  (void)clSetKernelArg(kick, 0, sizeof(state_b), &state_b);
  (void)clSetKernelArg(kick, 1, sizeof(force), &force);
  (void)clSetKernelArg(kick, 2, sizeof(temperature), &temperature);
  (void)clSetKernelArg(kick, 3, sizeof(state_a), &state_a);
  (void)clSetKernelArg(kick, 4, sizeof(dt), &dt);
  (void)clSetKernelArg(kick, 5, sizeof(gravity), &gravity);
  (void)clSetKernelArg(kick, 6, sizeof(friction), &friction);
  (void)clSetKernelArg(kick, 7, sizeof(step), &step);
  (void)clSetKernelArg(kick, 8, sizeof(seed), &seed);
  LAUNCH_ROWS(kick, 4);

  /* Order parameter and liquid fraction, on demand. */
  tetrahedral = clCreateKernel(program, "water_order", 0);
  (void)clSetKernelArg(tetrahedral, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(tetrahedral, 1, sizeof(mutual), &mutual);
  (void)clSetKernelArg(tetrahedral, 2, sizeof(order), &order);
  LAUNCH_ROWS(tetrahedral, 2);
  liquid = clCreateKernel(program, "water_liquid_fraction", 0);
  (void)clSetKernelArg(liquid, 0, sizeof(state_a), &state_a);
  (void)clSetKernelArg(liquid, 1, sizeof(order), &order);
  (void)clSetKernelArg(liquid, 2, sizeof(fraction), &fraction);
  LAUNCH_ROW(liquid, WATER_CELLS * 4u);

  (void)clFinish(queue);
  return 0;
}
