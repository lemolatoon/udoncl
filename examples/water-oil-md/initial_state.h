#ifndef UDONCL_EXAMPLES_WATER_OIL_MD_INITIAL_STATE_H
#define UDONCL_EXAMPLES_WATER_OIL_MD_INITIAL_STATE_H

#include "model.h"

WO_INLINE float wo_initial_jitter(wo_word key) {
  return ((float)(wo_hash(key) & 65535u) * (2.0f / 65535.0f) - 1.0f) *
         WO_LATTICE_JITTER;
}

/* Both ends of a vertical pair always have opposite species. At 1000
 * per mille about half the pairs exchange oil and water. Zero is the
 * same two layers for every reset given the same seed. */
WO_INLINE void wo_initial_state(float *state, wo_word seed, int mixing) {
  for (wo_word i = 0; i < WO_PARTICLES; ++i) {
    wo_word column = i % WO_COLUMNS;
    wo_word depth = (i / WO_COLUMNS) % WO_DEPTH;
    wo_word row = i / (WO_COLUMNS * WO_DEPTH);
    wo_word paired = i % WO_SPECIES_COUNT;
    wo_word key = seed ^ (i * 2654435761u);
    wo_word rank = wo_hash(seed ^ (paired * 2246822519u)) % 2000u;
    int oil = (i >= WO_SPECIES_COUNT) ^ (rank < (wo_word)mixing);
    wo_word base = 8u * i;
    state[base] = ((float)column - 3.5f) * WO_LATTICE_X +
                  wo_initial_jitter(key ^ 0x28a48749u);
    state[base + 1u] = WO_LATTICE_BOTTOM + (float)row * WO_LATTICE_Y +
                       wo_initial_jitter(key ^ 0x71162c4bu);
    state[base + 2u] = ((float)depth - 2.0f) * WO_LATTICE_Z +
                       wo_initial_jitter(key ^ 0xb9739ec1u);
    state[base + 3u] = oil ? 1.0f : 0.0f;
    state[base + 4u] = 0.0f;
    state[base + 5u] = 0.0f;
    state[base + 6u] = 0.0f;
    state[base + 7u] = 0.0f;
  }
}

#endif
