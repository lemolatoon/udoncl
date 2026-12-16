#ifndef UDONCL_TESTS_NATIVE_FIXTUREABI_H
#define UDONCL_TESTS_NATIVE_FIXTUREABI_H

#include <stdint.h>

// Raw 32-bit transport preserves the representation of each typed element.
int32_t fixture_set_input(int32_t port, int32_t index, uint32_t word);
int32_t fixture_run(int32_t count);
uint32_t fixture_get_output(int32_t index);

#endif
