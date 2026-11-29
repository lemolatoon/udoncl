#define CL_TARGET_OPENCL_VERSION 120
#include "initial_state.h"
#include <CL/cl.h>
#include <udoncl/export.h>

UDONCL_PROGRAM("water_oil_md");
UDONCL_PUBLIC(float) cl_mem particles;
UDONCL_PUBLIC(float) cl_mem density_field;
UDONCL_PUBLIC(float) cl_mem mixing_summary;

static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel kick;
static cl_kernel drift;
static cl_kernel density;
static cl_kernel measure;
static cl_mem intermediate;
static cl_mem impulse;
static int initialized;
static wo_word bath_seed, step_index;
static float initial[WO_STATE_WORDS];
static float gravity_x, gravity_y, gravity_z;
static float linear_x, linear_y, linear_z;
static float omega_x, omega_y, omega_z;
static float alpha_x, alpha_y, alpha_z;
static const char kernel_source[] = "device.cl";

#define CHECK(call)                                                            \
  do {                                                                         \
    status = (call);                                                           \
    if (status != CL_SUCCESS)                                                  \
      return status;                                                           \
  } while (0)

#define ARG(kernel, index, value)                                              \
  CHECK(clSetKernelArg(kernel, index, sizeof(value), &(value)))

static cl_int release_resources(void) {
  /* Release in reverse allocation order. This also unwinds an incomplete
   * initialize. Handle values are reset so a later initialize can retry. */
  cl_int result = CL_SUCCESS;
#define RELEASE(handle, release)                                               \
  do {                                                                         \
    if (handle) {                                                              \
      cl_int error = release(handle);                                          \
      if (result == CL_SUCCESS)                                                \
        result = error;                                                        \
      handle = 0;                                                              \
    }                                                                          \
  } while (0)
  RELEASE(impulse, clReleaseMemObject);
  RELEASE(intermediate, clReleaseMemObject);
  RELEASE(mixing_summary, clReleaseMemObject);
  RELEASE(density_field, clReleaseMemObject);
  RELEASE(particles, clReleaseMemObject);
  RELEASE(measure, clReleaseKernel);
  RELEASE(density, clReleaseKernel);
  RELEASE(drift, clReleaseKernel);
  RELEASE(kick, clReleaseKernel);
  RELEASE(program, clReleaseProgram);
  RELEASE(queue, clReleaseCommandQueue);
  RELEASE(context, clReleaseContext);
#undef RELEASE
  return result;
}

static cl_int create_resources(void) {
  cl_int status;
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
  CHECK(clBuildProgram(program, 0, 0, 0, 0, 0));
  kick = clCreateKernel(program, "water_oil_kick", &status);
  if (status != CL_SUCCESS)
    return status;
  drift = clCreateKernel(program, "water_oil_drift", &status);
  if (status != CL_SUCCESS)
    return status;
  density = clCreateKernel(program, "water_oil_density", &status);
  if (status != CL_SUCCESS)
    return status;
  measure = clCreateKernel(program, "water_oil_measure", &status);
  if (status != CL_SUCCESS)
    return status;
  particles =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(initial), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  density_field = clCreateBuffer(context, CL_MEM_READ_WRITE,
                                 WO_FIELD_WORDS * sizeof(float), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  mixing_summary =
      clCreateBuffer(context, CL_MEM_READ_WRITE, 4 * sizeof(float), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  intermediate =
      clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(initial), 0, &status);
  if (status != CL_SUCCESS)
    return status;
  impulse = clCreateBuffer(context, CL_MEM_READ_WRITE,
                           WO_KICK_WORDS * sizeof(float), 0, &status);
  return status;
}

static cl_int restart(wo_word seed, int mixing) {
  cl_int status;
  wo_initial_state(initial, seed, mixing);
  CHECK(clEnqueueWriteBuffer(queue, particles, CL_FALSE, 0, sizeof(initial),
                             initial, 0, 0, 0));
  bath_seed = seed;
  step_index = 0u;
  gravity_x = 0.0f;
  gravity_y = -WO_UPRIGHT_GRAVITY;
  gravity_z = 0.0f;
  linear_x = linear_y = linear_z = 0.0f;
  omega_x = omega_y = omega_z = 0.0f;
  alpha_x = alpha_y = alpha_z = 0.0f;
  return CL_SUCCESS;
}

UDONCL_EXPORT int initialize(int seed, int mixing) {
  if (initialized)
    return CL_INVALID_OPERATION;
  if (mixing < 0 || mixing > WO_MAX_MIXING)
    return CL_INVALID_VALUE;
  cl_int status = create_resources();
  if (status == CL_SUCCESS)
    status = restart((wo_word)seed, mixing);
  if (status != CL_SUCCESS) {
    release_resources();
    return status;
  }
  initialized = 1;
  return CL_SUCCESS;
}

UDONCL_EXPORT int reset(int seed, int mixing) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (mixing < 0 || mixing > WO_MAX_MIXING)
    return CL_INVALID_VALUE;
  return restart((wo_word)seed, mixing);
}

/* Bounds apply to the components before they enter the kernel, including
 * NaNs and infinities. The kernel independently limits per-particle shake
 * after it combines the rotational and linear terms. */
WO_INLINE int admissible(float value, float magnitude) {
  return value >= -magnitude && value <= magnitude;
}

UDONCL_EXPORT int set_motion(float gx, float gy, float gz, float ax, float ay,
                             float az, float wx, float wy, float wz, float rx,
                             float ry, float rz) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (!admissible(gx, WO_UPRIGHT_GRAVITY) ||
      !admissible(gy, WO_UPRIGHT_GRAVITY) ||
      !admissible(gz, WO_UPRIGHT_GRAVITY) || !admissible(ax, 140.0f) ||
      !admissible(ay, 140.0f) || !admissible(az, 140.0f) ||
      !admissible(wx, 12.0f) || !admissible(wy, 12.0f) ||
      !admissible(wz, 12.0f) || !admissible(rx, 65.0f) ||
      !admissible(ry, 65.0f) || !admissible(rz, 65.0f))
    return CL_INVALID_VALUE;
  gravity_x = gx;
  gravity_y = gy;
  gravity_z = gz;
  linear_x = ax;
  linear_y = ay;
  linear_z = az;
  omega_x = wx;
  omega_y = wy;
  omega_z = wz;
  alpha_x = rx;
  alpha_y = ry;
  alpha_z = rz;
  return CL_SUCCESS;
}

static cl_int substep(cl_mem before, cl_mem after, wo_word current_step) {
  const size_t kick_words = WO_KICK_WORDS;
  const size_t state_words = WO_STATE_WORDS;
  const size_t local = 1u;
  cl_int status;
  ARG(kick, 0, before);
  ARG(kick, 1, impulse);
  ARG(kick, 2, gravity_x);
  ARG(kick, 3, gravity_y);
  ARG(kick, 4, gravity_z);
  ARG(kick, 5, linear_x);
  ARG(kick, 6, linear_y);
  ARG(kick, 7, linear_z);
  ARG(kick, 8, omega_x);
  ARG(kick, 9, omega_y);
  ARG(kick, 10, omega_z);
  ARG(kick, 11, alpha_x);
  ARG(kick, 12, alpha_y);
  ARG(kick, 13, alpha_z);
  ARG(kick, 14, current_step);
  ARG(kick, 15, bath_seed);
  CHECK(
      clEnqueueNDRangeKernel(queue, kick, 1, 0, &kick_words, &local, 0, 0, 0));
  ARG(drift, 0, before);
  ARG(drift, 1, impulse);
  ARG(drift, 2, after);
  return clEnqueueNDRangeKernel(queue, drift, 1, 0, &state_words, &local, 0, 0,
                                0);
}

/* The public RenderTexture is always state A. A full pair returns to A,
 * so the caller can bind the texture once and submit a fixed time step. */
UDONCL_EXPORT int step_pairs(int pairs) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (pairs < 0 || pairs > WO_MAX_PAIRS_PER_CALL)
    return CL_INVALID_VALUE;
  cl_int status;
  for (int i = 0; i < pairs; ++i) {
    CHECK(substep(particles, intermediate, step_index));
    CHECK(substep(intermediate, particles, step_index + 1u));
    step_index += 2u;
  }
  return CL_SUCCESS;
}

UDONCL_EXPORT int refresh_field(int measure_mixing) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (measure_mixing != 0 && measure_mixing != 1)
    return CL_INVALID_VALUE;
  const size_t field_words = WO_FIELD_WORDS;
  const size_t summary_words = 4;
  const size_t local = 1;
  cl_int status;
  ARG(density, 0, particles);
  ARG(density, 1, density_field);
  CHECK(clEnqueueNDRangeKernel(queue, density, 1, 0, &field_words, &local, 0, 0,
                               0));
  if (!measure_mixing)
    return CL_SUCCESS;
  ARG(measure, 0, density_field);
  ARG(measure, 1, mixing_summary);
  return clEnqueueNDRangeKernel(queue, measure, 1, 0, &summary_words, &local, 0,
                                0, 0);
}

UDONCL_EXPORT int dispose(void) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  initialized = 0;
  return release_resources();
}
