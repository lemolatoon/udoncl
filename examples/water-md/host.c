/* The Host of the mW water molecular-dynamics example.
 *
 * 4096 coarse-grained water molecules (mW, Molinero and Moore, J. Phys.
 * Chem. B 113, 4008 (2009)) in a closed 56 x 112 x 56 A box with reflecting
 * walls and gravity along -y. An ice Ih block starts on the floor; a
 * Langevin bath pulls every molecule toward the target temperature of its
 * grid cell, which U# sets, and the per-cell liquid fraction is read back on
 * demand. The Device kernels are those of device.cl; water_md.h holds the
 * constants they share.
 *
 * The Host owns every Device buffer. The state ping-pongs between state A
 * (the public buffer `particles`) and state B (`drifted`): every step is a
 * drift A -> B, the forces of B and a kick B -> A, so every export that
 * advances the dynamics ends in A and the display always reads `particles`.
 * Every dispatch site binds fixed buffers; nothing selects a buffer at run
 * time, and the Host loops over steps instead of unrolling them.
 *
 * Every export returns an OpenCL status: CL_SUCCESS, CL_INVALID_VALUE for an
 * invalid argument, CL_INVALID_OPERATION before initialize (or for a second
 * one), or the first OpenCL error. */
#define CL_TARGET_OPENCL_VERSION 120
#include "water_md.h"
#include <CL/cl.h>
#include <stdint.h>
#include <udoncl/array.h>
#include <udoncl/export.h>

/* Unity imports the library under Assets/udoncl-generated/water_md and names
 * its U# binding UdonclWaterMdBinding. */
UDONCL_PROGRAM("water_md");

/* Time step (fs) and neighbor-list rebuild interval (steps). */
#define WATER_DT 10.0f
#define WATER_REBUILD_INTERVAL 10u
/* Defaults of the parameters U# may change: gravity (A/fs^2 toward -y; 1e-7
 * A/fs^2 adds about 460 bar at the floor of the block) and the Langevin
 * friction (1/fs). */
#define WATER_DEFAULT_GRAVITY 1e-7f
#define WATER_DEFAULT_FRICTION 0.01f
/* Target temperatures are 0.1 K units: 250 K everywhere by default, and at
 * most 1000 K. */
#define WATER_DEFAULT_TEMPERATURE 2500
#define WATER_MAX_TEMPERATURE 10000
/* The pre-melt phase of initialize_from_liquid_fraction: 500 steps (5 ps)
 * with the cells whose liquid fraction exceeds 500 per mille at 450 K. From
 * the block at rest it melts them to their plateau fraction (about 650 per
 * mille) while a 250 K cell one cell away stays below 100. */
#define WATER_PREMELT_STEPS 500
#define WATER_PREMELT_TEMPERATURE 4500
#define WATER_PREMELT_LIQUID 500
#define WATER_MAX_FRACTION 1000

/* Words per particle (or cell) of the state, force, order and fraction
 * buffers. */
#define WATER_STATE_WORDS 8u
#define WATER_FORCE_WORDS 4u
#define WATER_ORDER_WORDS 4u
#define WATER_FRACTION_WORDS 4u

/* State A: 8 float words per particle, x, y, z, 0, vx, vy, vz, 0 (A, A/fs).
 * The display reads it; U# may read and write it (CL_MEM_READ_WRITE). */
UDONCL_PUBLIC(float) cl_mem particles;
/* The tetrahedral order of every particle at the last measurement: 4 float
 * words per particle, q, n (its order neighbors), 0, 0. The display may
 * colour the particles by it. */
UDONCL_PUBLIC(float) cl_mem order;

static cl_context context;
static cl_command_queue queue;
static cl_program program;
static cl_kernel count_kernel;
static cl_kernel build_kernel;
static cl_kernel mutual_kernel;
static cl_kernel force_kernel;
static cl_kernel drift_kernel;
static cl_kernel kick_kernel;
static cl_kernel order_kernel;
static cl_kernel fraction_kernel;
/* State B, between the drift and the kick of a step. */
static cl_mem drifted;
/* The neighbor list: band counts, candidates, and the mutual list the
 * forces use; and the mutual list of the last measurement. */
static cl_mem counts;
static cl_mem candidates;
static cl_mem neighbors;
static cl_mem measured_neighbors;
/* Forces and per-particle energies of the last positions. */
static cl_mem forces;
/* The target temperature of every cell, uint 0.1 K units. */
static cl_mem temperature;
/* The liquid fraction of every cell, computed on demand. */
static cl_mem cell_fraction;

static int initialized;
static int measured;
static uint32_t step_index;
static uint32_t bath_seed;
static float host_gravity;
static float host_friction;
/* The target temperature of every cell (0.1 K), and the targets of a
 * pre-melt phase. */
static uint32_t temperature_grid[WATER_CELLS];
static uint32_t premelt_grid[WATER_CELLS];
/* The last measured fraction: the words the Device wrote, and the per-mille
 * liquid fraction of every cell. */
static uint32_t fraction_words[WATER_CELLS * WATER_FRACTION_WORDS];
static int32_t liquid_per_mille[WATER_CELLS];
/* The initial state, uploaded once per (re)start. */
static float initial_state[WATER_PARTICLES * WATER_STATE_WORDS];

static const char kernel_source[] = "device.cl";

/* ------------------------------------------------------------ ice lattice */

/* The orthorhombic ice Ih cell of tests/boundary/water_md_reference.py
 * (ice_ih_cell) at 0.98 g/cm^3, nearest O-O distance 2.70655 A: width a
 * along x, height c (the hexagonal axis) along y, depth sqrt(3) a along z,
 * all rounded to float. */
#define ICE_WIDTH 4.41978121f
#define ICE_HEIGHT 7.21747255f
#define ICE_DEPTH 7.65528536f
/* Cells of the block along x and z, and the height of its floor (A). */
#define ICE_COLUMNS_X 11u
#define ICE_COLUMNS_Z 7u
#define ICE_FLOOR 1.0f
/* Layers of cells the block needs: 7 x 616 sites hold WATER_PARTICLES. */
#define ICE_LAYERS 7u
/* The eight sites of a cell by row (the lower-z row first) and level (four
 * levels by height). */
static const float ice_site_x[2][4] = {
    {0.0f, 0.0f, 2.2098906f, 2.2098906f},
    {2.2098906f, 2.2098906f, 0.0f, 0.0f},
};
static const float ice_level_y[4] = {0.0f, 2.70655203f, 3.60873628f,
                                     6.31528807f};
static const float ice_site_z[2][4] = {
    {2.55176187f, 2.55176187f, 1.27588093f, 1.27588093f},
    {6.37940454f, 6.37940454f, 5.10352373f, 5.10352373f},
};

/* Places the sites of row `row` (0 or 1) of a level along x, while sites
 * remain. The two rows are placed by two expansions rather than a loop: the
 * Host lowering does not prove the bounds of a two-iteration loop, whose
 * latch clang emits as `row == 0`. */
#define PLACE_ROW(row)                                                         \
  for (column_x = 0; column_x < ICE_COLUMNS_X; ++column_x)                     \
    if (index < WATER_PARTICLES) {                                             \
      unsigned word = index * WATER_STATE_WORDS;                               \
      float x = ice_site_x[row][level] + ICE_WIDTH * (float)column_x;          \
      float y = ice_level_y[level] + ICE_HEIGHT * (float)layer;                \
      float z = ice_site_z[row][level] + ICE_DEPTH * (float)column_z;          \
      state[word] = x;                                                         \
      state[word + 1u] = y;                                                    \
      state[word + 2u] = z;                                                    \
      if (x < low_x)                                                           \
        low_x = x;                                                             \
      if (x > high_x)                                                          \
        high_x = x;                                                            \
      if (y < low_y)                                                           \
        low_y = y;                                                             \
      if (z < low_z)                                                           \
        low_z = z;                                                             \
      if (z > high_z)                                                          \
        high_z = z;                                                            \
      ++index;                                                                 \
    }

/* The ice Ih block of ice_ih_block: WATER_PARTICLES sites of an 11 x 7 cell
 * block filled level by level from the floor, row by row (z) and site by
 * site (x) within a level, the top level partial; centred in x and z, its
 * lowest level ICE_FLOOR above the floor, into `state` (8 words per
 * particle). Velocities are zero. */
static void build_ice_block(float *state) {
  unsigned index = 0, layer, level, column_z, column_x;
  float low_x = 1e30f, low_y = 1e30f, low_z = 1e30f;
  float high_x = -1e30f, high_z = -1e30f;
  float offset_x, offset_y, offset_z;
  for (layer = 0; layer < ICE_LAYERS; ++layer)
    for (level = 0; level < 4u; ++level)
      for (column_z = 0; column_z < ICE_COLUMNS_Z; ++column_z) {
        PLACE_ROW(0)
        PLACE_ROW(1)
      }
  offset_x = 0.5f * (WATER_BOX_X - (high_x - low_x)) - low_x;
  offset_y = ICE_FLOOR - low_y;
  offset_z = 0.5f * (WATER_BOX_Z - (high_z - low_z)) - low_z;
  for (index = 0; index < WATER_PARTICLES; ++index) {
    unsigned word = index * WATER_STATE_WORDS;
    state[word] += offset_x;
    state[word + 1u] += offset_y;
    state[word + 2u] += offset_z;
    state[word + 3u] = 0.0f;
    state[word + 4u] = 0.0f;
    state[word + 5u] = 0.0f;
    state[word + 6u] = 0.0f;
    state[word + 7u] = 0.0f;
  }
}

/* ------------------------------------------------------------- dispatches */

/* Every launch states its constant NDRange: 8192 columns by `rows`. */
#define LAUNCH_ROWS(kernel, rows)                                              \
  do {                                                                         \
    size_t global[2] = {8192, (rows)};                                         \
    size_t local[2] = {1, 1};                                                  \
    status =                                                                   \
        clEnqueueNDRangeKernel(queue, (kernel), 2, 0, global, local, 0, 0, 0); \
    if (status != CL_SUCCESS)                                                  \
      return status;                                                           \
  } while (0)
#define SET_ARG(kernel, index, value)                                          \
  do {                                                                         \
    status = clSetKernelArg((kernel), (index), sizeof(value), &(value));       \
    if (status != CL_SUCCESS)                                                  \
      return status;                                                           \
  } while (0)

/* The neighbor list of state A into `list` (the list of the steps or of a
 * measurement): band counts, candidates, then the mutual list. A macro for
 * the reason COMPUTE_FORCES below is one. */
#define BUILD_NEIGHBORS(list)                                                  \
  do {                                                                         \
    SET_ARG(count_kernel, 0, particles);                                       \
    SET_ARG(count_kernel, 1, counts);                                          \
    LAUNCH_ROWS(count_kernel, 2);                                              \
    SET_ARG(build_kernel, 0, particles);                                       \
    SET_ARG(build_kernel, 1, counts);                                          \
    SET_ARG(build_kernel, 2, candidates);                                      \
    LAUNCH_ROWS(build_kernel, 8);                                              \
    SET_ARG(mutual_kernel, 0, candidates);                                     \
    SET_ARG(mutual_kernel, 1, list);                                           \
    LAUNCH_ROWS(mutual_kernel, 8);                                             \
  } while (0)

/* The forces of `state` (state A or B) from the neighbor list. A macro, not
 * a function: every launch site must name its buffers itself, and the Host
 * lowering does not yet trace a cl_mem through a helper's parameter. */
#define COMPUTE_FORCES(state)                                                  \
  do {                                                                         \
    SET_ARG(force_kernel, 0, state);                                           \
    SET_ARG(force_kernel, 1, neighbors);                                       \
    SET_ARG(force_kernel, 2, forces);                                          \
    LAUNCH_ROWS(force_kernel, 2);                                              \
  } while (0)

/* `steps` velocity Verlet steps with the Langevin bath, each ending in state
 * A; the neighbor list is rebuilt from A before every WATER_REBUILD_INTERVAL-th
 * step. */
static cl_int advance(int steps) {
  cl_int status;
  int done;
  float dt = WATER_DT;
  for (done = 0; done < steps; ++done) {
    if (step_index != 0u && step_index % WATER_REBUILD_INTERVAL == 0u)
      BUILD_NEIGHBORS(neighbors);
    /* Half kick and drift, state A -> B. */
    SET_ARG(drift_kernel, 0, particles);
    SET_ARG(drift_kernel, 1, forces);
    SET_ARG(drift_kernel, 2, drifted);
    SET_ARG(drift_kernel, 3, dt);
    SET_ARG(drift_kernel, 4, host_gravity);
    LAUNCH_ROWS(drift_kernel, 4);
    /* The forces of the drifted positions; the kick keeps them, so they are
     * also the forces of state A after it. */
    COMPUTE_FORCES(drifted);
    /* Half kick and the bath, state B -> A. */
    SET_ARG(kick_kernel, 0, drifted);
    SET_ARG(kick_kernel, 1, forces);
    SET_ARG(kick_kernel, 2, temperature);
    SET_ARG(kick_kernel, 3, particles);
    SET_ARG(kick_kernel, 4, dt);
    SET_ARG(kick_kernel, 5, host_gravity);
    SET_ARG(kick_kernel, 6, host_friction);
    SET_ARG(kick_kernel, 7, step_index);
    SET_ARG(kick_kernel, 8, bath_seed);
    LAUNCH_ROWS(kick_kernel, 4);
    ++step_index;
  }
  return CL_SUCCESS;
}

/* Restarts the dynamics from the ice block at rest: uploads it to state A,
 * then builds its neighbor list and computes its forces. */
static cl_int start_from_ice(void) {
  cl_int status;
  build_ice_block(initial_state);
  status = clEnqueueWriteBuffer(queue, particles, CL_FALSE, 0,
                                sizeof(initial_state), initial_state, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  step_index = 0u;
  measured = 0;
  BUILD_NEIGHBORS(neighbors);
  COMPUTE_FORCES(particles);
  return CL_SUCCESS;
}

/* The liquid fraction of state A: a fresh neighbor list of its own (the
 * steps keep theirs), the order of every particle, the fraction of every
 * cell, read back and compacted to one per-mille value per cell. */
static cl_int measure_state(void) {
  cl_int status;
  unsigned cell;
  BUILD_NEIGHBORS(measured_neighbors);
  SET_ARG(order_kernel, 0, particles);
  SET_ARG(order_kernel, 1, measured_neighbors);
  SET_ARG(order_kernel, 2, order);
  LAUNCH_ROWS(order_kernel, 2);
  SET_ARG(fraction_kernel, 0, particles);
  SET_ARG(fraction_kernel, 1, order);
  SET_ARG(fraction_kernel, 2, cell_fraction);
  {
    size_t global = WATER_CELLS * WATER_FRACTION_WORDS;
    size_t local = 1;
    status = clEnqueueNDRangeKernel(queue, fraction_kernel, 1, 0, &global,
                                    &local, 0, 0, 0);
    if (status != CL_SUCCESS)
      return status;
  }
  status = clEnqueueReadBuffer(queue, cell_fraction, CL_TRUE, 0,
                               sizeof(fraction_words), fraction_words, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  for (cell = 0; cell < WATER_CELLS; ++cell)
    liquid_per_mille[cell] =
        (int32_t)fraction_words[cell * WATER_FRACTION_WORDS];
  measured = 1;
  return CL_SUCCESS;
}

/* Uploads the temperature grid U# set last. */
static cl_int upload_temperature_grid(void) {
  return clEnqueueWriteBuffer(queue, temperature, CL_FALSE, 0,
                              sizeof(temperature_grid), temperature_grid, 0, 0,
                              0);
}

/* Uploads the targets of a pre-melt phase. */
static cl_int upload_premelt_grid(void) {
  return clEnqueueWriteBuffer(queue, temperature, CL_FALSE, 0,
                              sizeof(premelt_grid), premelt_grid, 0, 0, 0);
}

/* ---------------------------------------------------------------- objects */

static cl_mem create_buffer(cl_mem_flags flags, size_t bytes, cl_int *status) {
  return clCreateBuffer(context, flags, bytes, 0, status);
}

/* Releases what exists and clears every handle, so a later failed
 * initialize does not release them again. */
static void release_objects(void) {
  if (fraction_kernel)
    clReleaseKernel(fraction_kernel);
  if (order_kernel)
    clReleaseKernel(order_kernel);
  if (kick_kernel)
    clReleaseKernel(kick_kernel);
  if (drift_kernel)
    clReleaseKernel(drift_kernel);
  if (force_kernel)
    clReleaseKernel(force_kernel);
  if (mutual_kernel)
    clReleaseKernel(mutual_kernel);
  if (build_kernel)
    clReleaseKernel(build_kernel);
  if (count_kernel)
    clReleaseKernel(count_kernel);
  if (program)
    clReleaseProgram(program);
  if (cell_fraction)
    clReleaseMemObject(cell_fraction);
  if (order)
    clReleaseMemObject(order);
  if (temperature)
    clReleaseMemObject(temperature);
  if (forces)
    clReleaseMemObject(forces);
  if (measured_neighbors)
    clReleaseMemObject(measured_neighbors);
  if (neighbors)
    clReleaseMemObject(neighbors);
  if (candidates)
    clReleaseMemObject(candidates);
  if (counts)
    clReleaseMemObject(counts);
  if (drifted)
    clReleaseMemObject(drifted);
  if (particles)
    clReleaseMemObject(particles);
  if (queue)
    clReleaseCommandQueue(queue);
  if (context)
    clReleaseContext(context);
  fraction_kernel = order_kernel = kick_kernel = drift_kernel = force_kernel =
      mutual_kernel = build_kernel = count_kernel = 0;
  program = 0;
  cell_fraction = order = temperature = forces = measured_neighbors =
      neighbors = candidates = counts = drifted = particles = 0;
  queue = 0;
  context = 0;
}

static cl_int create_objects(void) {
  cl_platform_id platform = 0;
  cl_device_id device = 0;
  const char *source = kernel_source;
  cl_int status;
  status = clGetPlatformIDs(1, &platform, 0);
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
  particles = create_buffer(CL_MEM_READ_WRITE,
                            WATER_PARTICLES * WATER_STATE_WORDS * sizeof(float),
                            &status);
  if (status != CL_SUCCESS)
    return status;
  drifted = create_buffer(CL_MEM_READ_WRITE,
                          WATER_PARTICLES * WATER_STATE_WORDS * sizeof(float),
                          &status);
  if (status != CL_SUCCESS)
    return status;
  counts = create_buffer(CL_MEM_READ_WRITE,
                         WATER_PARTICLES * 4u * sizeof(uint32_t), &status);
  if (status != CL_SUCCESS)
    return status;
  candidates = create_buffer(
      CL_MEM_READ_WRITE, WATER_PARTICLES * WATER_NEIGHBORS * sizeof(uint32_t),
      &status);
  if (status != CL_SUCCESS)
    return status;
  neighbors = create_buffer(
      CL_MEM_READ_WRITE, WATER_PARTICLES * WATER_NEIGHBORS * sizeof(uint32_t),
      &status);
  if (status != CL_SUCCESS)
    return status;
  measured_neighbors = create_buffer(
      CL_MEM_READ_WRITE, WATER_PARTICLES * WATER_NEIGHBORS * sizeof(uint32_t),
      &status);
  if (status != CL_SUCCESS)
    return status;
  forces = create_buffer(CL_MEM_READ_WRITE,
                         WATER_PARTICLES * WATER_FORCE_WORDS * sizeof(float),
                         &status);
  if (status != CL_SUCCESS)
    return status;
  temperature =
      create_buffer(CL_MEM_READ_ONLY, WATER_CELLS * sizeof(uint32_t), &status);
  if (status != CL_SUCCESS)
    return status;
  order = create_buffer(CL_MEM_READ_WRITE,
                        WATER_PARTICLES * WATER_ORDER_WORDS * sizeof(float),
                        &status);
  if (status != CL_SUCCESS)
    return status;
  cell_fraction = create_buffer(
      CL_MEM_READ_WRITE, WATER_CELLS * WATER_FRACTION_WORDS * sizeof(uint32_t),
      &status);
  if (status != CL_SUCCESS)
    return status;
  program = clCreateProgramWithSource(context, 1, &source, 0, &status);
  if (status != CL_SUCCESS)
    return status;
  status = clBuildProgram(program, 0, 0, 0, 0, 0);
  if (status != CL_SUCCESS)
    return status;
  count_kernel = clCreateKernel(program, "water_neighbor_count", &status);
  if (status != CL_SUCCESS)
    return status;
  build_kernel = clCreateKernel(program, "water_neighbor_build", &status);
  if (status != CL_SUCCESS)
    return status;
  mutual_kernel = clCreateKernel(program, "water_neighbor_mutual", &status);
  if (status != CL_SUCCESS)
    return status;
  force_kernel = clCreateKernel(program, "water_force", &status);
  if (status != CL_SUCCESS)
    return status;
  drift_kernel = clCreateKernel(program, "water_drift", &status);
  if (status != CL_SUCCESS)
    return status;
  kick_kernel = clCreateKernel(program, "water_kick", &status);
  if (status != CL_SUCCESS)
    return status;
  order_kernel = clCreateKernel(program, "water_order", &status);
  if (status != CL_SUCCESS)
    return status;
  fraction_kernel = clCreateKernel(program, "water_liquid_fraction", &status);
  return status;
}

/* ---------------------------------------------------------------- exports */

/* Creates the Device objects, builds the ice block at rest on the floor,
 * builds its neighbor list and computes its forces. The temperature grid
 * starts at 250 K everywhere, gravity and friction at their defaults, and
 * `seed` selects the bath's random numbers. The bath then heats the block
 * from rest. */
UDONCL_EXPORT int initialize(int seed) {
  cl_int status;
  unsigned cell;
  if (initialized)
    return CL_INVALID_OPERATION;
  status = create_objects();
  if (status != CL_SUCCESS) {
    release_objects();
    return status;
  }
  bath_seed = (uint32_t)seed;
  host_gravity = WATER_DEFAULT_GRAVITY;
  host_friction = WATER_DEFAULT_FRICTION;
  for (cell = 0; cell < WATER_CELLS; ++cell)
    temperature_grid[cell] = WATER_DEFAULT_TEMPERATURE;
  status = upload_temperature_grid();
  if (status == CL_SUCCESS)
    status = start_from_ice();
  if (status != CL_SUCCESS) {
    release_objects();
    return status;
  }
  initialized = 1;
  return CL_SUCCESS;
}

/* Advances the dynamics by `steps` steps of 10 fs (zero does nothing). Call
 * it once per frame; state A (`particles`) holds the result. */
UDONCL_EXPORT int step(int steps) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (steps < 0)
    return CL_INVALID_VALUE;
  return advance(steps);
}

/* Sets the target temperature of every cell: `grid` holds WATER_CELLS (512)
 * ints in 0.1 K units, each within [0, 10000], for the cell ix + 8 iy + 64 iz
 * of the 8 x 8 x 8 grid over the box (7 x 14 x 7 A cells). An invalid grid
 * changes nothing. It uploads the whole grid, so call it only when the grid
 * changes. */
UDONCL_EXPORT int set_temperature_grid(udon_int32_array_t grid) {
  int32_t cell;
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (udonInt32ArrayLength(grid) != (int32_t)WATER_CELLS)
    return CL_INVALID_VALUE;
  for (cell = 0; cell < (int32_t)WATER_CELLS; ++cell) {
    int32_t value = udonInt32ArrayGet(grid, cell);
    if (value < 0 || value > WATER_MAX_TEMPERATURE)
      return CL_INVALID_VALUE;
  }
  for (cell = 0; cell < (int32_t)WATER_CELLS; ++cell)
    temperature_grid[cell] = (uint32_t)udonInt32ArrayGet(grid, cell);
  return upload_temperature_grid();
}

/* Sets gravity (A/fs^2 toward -y, default 1e-7) and the Langevin friction
 * (1/fs, default 0.01; 0 leaves plain velocity Verlet) of the next steps.
 * Both must be finite and the friction non-negative. */
UDONCL_EXPORT int set_parameters(float gravity, float friction) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  /* x - x is NaN for a NaN or an infinity. */
  if (!(gravity - gravity == 0.0f) || !(friction - friction == 0.0f) ||
      friction < 0.0f)
    return CL_INVALID_VALUE;
  host_gravity = gravity;
  host_friction = friction;
  return CL_SUCCESS;
}

/* Measures the liquid fraction of every cell of state A: builds its own
 * neighbor list of A (the steps keep theirs, so a measurement does not
 * change the dynamics), computes the tetrahedral order of every molecule
 * and counts per cell the molecules whose order is below 0.8, then reads
 * the counts back from the Device, which takes at least one frame.
 * ReadLiquidFraction copies the result. */
UDONCL_EXPORT int measure_liquid_fraction(void) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  return measure_state();
}

/* Copies the liquid fraction of the last measurement to `fraction`:
 * WATER_CELLS (512) ints, the liquid molecules per thousand of the cell
 * ix + 8 iy + 64 iz rounded to nearest, 0 for an empty cell. Fails with
 * CL_INVALID_OPERATION before the first measurement since the state (re)started
 * and with CL_INVALID_VALUE for another length. */
UDONCL_EXPORT int read_liquid_fraction(udon_int32_array_t fraction) {
  int32_t cell;
  if (!initialized || !measured)
    return CL_INVALID_OPERATION;
  if (udonInt32ArrayLength(fraction) != (int32_t)WATER_CELLS)
    return CL_INVALID_VALUE;
  for (cell = 0; cell < (int32_t)WATER_CELLS; ++cell)
    udonInt32ArraySet(fraction, cell, liquid_per_mille[cell]);
  return CL_SUCCESS;
}

/* Restarts the dynamics from the liquid fraction another Host measured, for
 * a player who joins late: `fraction` holds WATER_CELLS (512) per-mille
 * values as ReadLiquidFraction returns them, each within [0, 1000]. It
 * builds the ice block at rest, then pre-melts it: WATER_PREMELT_STEPS (500)
 * steps of 10 fs with the cells whose fraction exceeds 500 at 450 K and the
 * others at the grid U# set last, which it then restores. This
 * approximates the melted cells; the shape the liquid flowed into on the
 * other Host is not reproduced. Set the grid of the other Host first. An
 * invalid fraction changes nothing. */
UDONCL_EXPORT int initialize_from_liquid_fraction(udon_int32_array_t fraction) {
  cl_int status;
  int32_t cell;
  if (!initialized)
    return CL_INVALID_OPERATION;
  if (udonInt32ArrayLength(fraction) != (int32_t)WATER_CELLS)
    return CL_INVALID_VALUE;
  for (cell = 0; cell < (int32_t)WATER_CELLS; ++cell) {
    int32_t value = udonInt32ArrayGet(fraction, cell);
    if (value < 0 || value > WATER_MAX_FRACTION)
      return CL_INVALID_VALUE;
  }
  /* `fraction` is read before the first launch, which may suspend the
   * export until a later frame. */
  for (cell = 0; cell < (int32_t)WATER_CELLS; ++cell)
    premelt_grid[cell] =
        udonInt32ArrayGet(fraction, cell) > WATER_PREMELT_LIQUID
            ? (uint32_t)WATER_PREMELT_TEMPERATURE
            : temperature_grid[cell];
  status = start_from_ice();
  if (status != CL_SUCCESS)
    return status;
  status = upload_premelt_grid();
  if (status != CL_SUCCESS)
    return status;
  status = advance(WATER_PREMELT_STEPS);
  if (status != CL_SUCCESS)
    return status;
  return upload_temperature_grid();
}

/* Releases everything initialize created; initialize may run again. */
UDONCL_EXPORT int dispose(void) {
  if (!initialized)
    return CL_INVALID_OPERATION;
  release_objects();
  initialized = 0;
  return CL_SUCCESS;
}
