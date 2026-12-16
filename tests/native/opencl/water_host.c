#include "../../../examples/water-md/host.c"

static float snapshot[WATER_PARTICLES * WATER_STATE_WORDS];
static uint32_t grid_snapshot[WATER_CELLS];

UDONCL_EXPORT int capture_particles(void) {
  return clEnqueueReadBuffer(queue, particles, CL_TRUE, 0, sizeof(snapshot),
                             snapshot, 0, 0, 0);
}

UDONCL_EXPORT int capture_order(void) {
  return clEnqueueReadBuffer(
      queue, order, CL_TRUE, 0,
      WATER_PARTICLES * WATER_ORDER_WORDS * sizeof(float), snapshot, 0, 0, 0);
}

UDONCL_EXPORT int capture_forces(void) {
  return clEnqueueReadBuffer(
      queue, forces, CL_TRUE, 0,
      WATER_PARTICLES * WATER_FORCE_WORDS * sizeof(float), snapshot, 0, 0, 0);
}

UDONCL_EXPORT float snapshot_word(int index) { return snapshot[index]; }

UDONCL_EXPORT int capture_temperature_grid(void) {
  return clEnqueueReadBuffer(queue, temperature, CL_TRUE, 0,
                             sizeof(grid_snapshot), grid_snapshot, 0, 0, 0);
}

UDONCL_EXPORT uint32_t temperature_word(int index) {
  return grid_snapshot[index];
}
