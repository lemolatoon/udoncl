#include "Device.h"
#include "Objects.h"
#include "water_fixture.h"

#include <stdio.h>
#include <string.h>

int32_t __vrc_native_host_initialize(void);
int32_t initialize(int32_t seed);
int32_t step(int32_t steps);
int32_t set_parameters(float gravity, float friction);
int32_t set_temperature_grid(uint32_t handle);
int32_t measure_liquid_fraction(void);
int32_t read_liquid_fraction(uint32_t handle);
int32_t initialize_from_liquid_fraction(uint32_t handle);
int32_t capture_particles(void);
int32_t capture_order(void);
int32_t capture_forces(void);
float snapshot_word(int32_t index);
int32_t capture_temperature_grid(void);
uint32_t temperature_word(int32_t index);
int32_t dispose(void);

static int run_command(const WaterMdCommand command, FILE *input,
                       FILE *output) {
  int32_t cells[WATER_CELLS] = {0};
  uint32_t words = 0;
  int32_t status;
  uint32_t array = 0;
  switch (command.operation) {
  case WATER_CMD_INIT:
    status = initialize(command.count);
    break;
  case WATER_CMD_STEP:
    status = step(command.count);
    break;
  case WATER_CMD_PARAMETERS: {
    float gravity, friction;
    memcpy(&gravity, &command.count, sizeof(gravity));
    if (fread(&friction, sizeof(friction), 1, input) != 1)
      return 0;
    status = set_parameters(gravity, friction);
    break;
  }
  case WATER_CMD_GRID:
  case WATER_CMD_SHORT_GRID:
  case WATER_CMD_PREMELT:
  case WATER_CMD_SHORT_PREMELT:
    if (fread(cells, sizeof(cells[0]), WATER_CELLS, input) != WATER_CELLS)
      return 0;
    array = __vrc_native_i32_array_borrow(
        cells, command.operation == WATER_CMD_SHORT_GRID ||
                       command.operation == WATER_CMD_SHORT_PREMELT
                   ? WATER_CELLS - 1
                   : WATER_CELLS);
    if (!array)
      return 0;
    status = (command.operation == WATER_CMD_PREMELT ||
              command.operation == WATER_CMD_SHORT_PREMELT)
                 ? initialize_from_liquid_fraction(array)
                 : set_temperature_grid(array);
    break;
  case WATER_CMD_MEASURE:
    status = measure_liquid_fraction();
    break;
  case WATER_CMD_FRACTION:
    array = __vrc_native_i32_array_borrow(cells, WATER_CELLS);
    if (!array)
      return 0;
    status = read_liquid_fraction(array);
    if (status == 0)
      words = WATER_CELLS;
    break;
  case WATER_CMD_SAVE_PARTICLES:
    status = capture_particles();
    if (status == 0)
      words = WATER_PARTICLES * WATER_PARTICLE_WORDS;
    break;
  case WATER_CMD_SAVE_ORDER:
    status = capture_order();
    if (status == 0)
      words = WATER_PARTICLES * WATER_MEASURED_ORDER_WORDS;
    break;
  case WATER_CMD_SAVE_FORCES:
    status = capture_forces();
    if (status == 0)
      words = WATER_PARTICLES * WATER_MEASURED_FORCE_WORDS;
    break;
  case WATER_CMD_SAVE_GRID:
    status = capture_temperature_grid();
    if (status == 0)
      words = WATER_CELLS;
    break;
  case WATER_CMD_DISPOSE:
    status = dispose();
    break;
  default:
    return 0;
  }
  if (array && __vrc_native_i32_array_unborrow(array) != 0)
    return 0;
  if (fwrite(&status, sizeof(status), 1, output) != 1)
    return 0;
  if (command.operation == WATER_CMD_FRACTION)
    return fwrite(cells, sizeof(cells[0]), words, output) == words;
  for (uint32_t index = 0; index < words; ++index) {
    if (command.operation == WATER_CMD_SAVE_GRID) {
      const uint32_t value = temperature_word((int32_t)index);
      if (fwrite(&value, sizeof(value), 1, output) != 1)
        return 0;
      continue;
    }
    const float value = snapshot_word((int32_t)index);
    if (fwrite(&value, sizeof(value), 1, output) != 1)
      return 0;
  }
  return 1;
}

int main(int argc, char **argv) {
  if (argc != 4 || udonclNativeDeviceOpen(argv[1]) != 0)
    return 1;
  int result = 2;
  if (__vrc_native_host_initialize() == 0) {
    FILE *input = fopen(argv[2], "rb");
    FILE *output = fopen(argv[3], "wb");
    if (input && output) {
      WaterMdCommand command;
      size_t count;
      while ((count = fread(&command, 1, sizeof(command), input)) ==
             sizeof(command)) {
        if (!run_command(command, input, output))
          break;
      }
      if (count == 0 && feof(input) && !ferror(input))
        result = 0;
    }
    if (input)
      fclose(input);
    if (output && fclose(output) != 0)
      result = 2;
  }
  udonclNativeDeviceClose();
  return result;
}
