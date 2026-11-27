/* Device kernels of the mW water molecular-dynamics example.
 *
 * Every kernel is a gather: it writes exactly one word of its single output
 * buffer per work item, output[word], from const input buffers. Several
 * words per particle are interleaved; with the rgba32_float texel format a
 * texel holds four consecutive words, so the per-particle work indexed by
 * word >> 2 (or >> 3) is computed once per texel.
 *
 * Buffers (N = WATER_PARTICLES = 4096):
 *   state   8 words per particle: x, y, z, 0, vx, vy, vz, 0   (A, A/fs)
 *   force   4 words per particle: fx, fy, fz, energy  (kcal/mol/A, kcal/mol)
 *   counts  4 uint words per particle: candidates per distance band
 *   list    16 uint words per particle: neighbor indices or WATER_NO_NEIGHBOR
 *
 * Kernels whose output exceeds 8192 words run over a 2D NDRange of 8192
 * columns, word = 8192 * gid(1) + gid(0). */
#include "water_md.h"

#define INLINE static inline __attribute__((always_inline))

INLINE uint water_word(void) {
  return (uint)get_global_id(1) * 8192u + (uint)get_global_id(0);
}

/* Squared distance from (x, y, z) to particle j, rounded left to right as
 * the reference computes it. */
INLINE float water_r2(__global const float *state, uint j, float x, float y,
                      float z) {
  uint base = (j & WATER_PARTICLE_MASK) * 8u;
  float dx = x - state[base], dy = y - state[base + 1u],
        dz = z - state[base + 2u];
  return dx * dx + dy * dy + dz * dz;
}

/* Neighbor candidates of each particle per distance band, uncapped.
 * counts[4 i + b] = #{j != i : band(r_ij) == b}. NDRange 8192 x 2. */
__kernel void water_neighbor_count(__global const float *state,
                                   __global uint *counts) {
  uint word = water_word(), i = (word >> 2) & WATER_PARTICLE_MASK,
       band = word & 3u;
  uint base = i * 8u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
  for (uint j = 0; j < WATER_PARTICLES; ++j) {
    float r2 = water_r2(state, j, x, y, z);
    if (j != i) {
      if (r2 < WATER_BAND0_R2)
        ++c0;
      else if (r2 < WATER_BAND1_R2)
        ++c1;
      else if (r2 < WATER_BAND2_R2)
        ++c2;
      else if (r2 < WATER_BAND3_R2)
        ++c3;
    }
  }
  counts[word] = band == 0u ? c0 : band == 1u ? c1 : band == 2u ? c2 : c3;
}

/* The neighbor list: up to WATER_NEIGHBORS candidates per particle, nearer
 * bands first and ascending index within a band, from the band counts of
 * the same state. Empty entries hold WATER_NO_NEIGHBOR. NDRange 8192 x 8. */
__kernel void water_neighbor_build(__global const float *state,
                                   __global const uint *counts,
                                   __global uint *list) {
  uint word = water_word(), i = (word >> 4) & WATER_PARTICLE_MASK,
       slot = word & 15u;
  uint base = i * 8u, first = i * 4u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  uint c0 = counts[first], c1 = counts[first + 1u], c2 = counts[first + 2u],
       c3 = counts[first + 3u];
  /* The band of this slot and its rank among that band's candidates; a
   * slot past every candidate selects nothing (an empty r^2 interval). */
  float lower = 0.0f, upper = -1.0f;
  uint rank = 0u;
  if (slot < c0) {
    lower = -1.0f;
    upper = WATER_BAND0_R2;
    rank = slot;
  } else if (slot < c0 + c1) {
    lower = WATER_BAND0_R2;
    upper = WATER_BAND1_R2;
    rank = slot - c0;
  } else if (slot < c0 + c1 + c2) {
    lower = WATER_BAND1_R2;
    upper = WATER_BAND2_R2;
    rank = slot - c0 - c1;
  } else if (slot < c0 + c1 + c2 + c3) {
    lower = WATER_BAND2_R2;
    upper = WATER_BAND3_R2;
    rank = slot - c0 - c1 - c2;
  }
  uint found = WATER_NO_NEIGHBOR, seen = 0u;
  for (uint j = 0; j < WATER_PARTICLES; ++j) {
    float r2 = water_r2(state, j, x, y, z);
    if (j != i && r2 >= lower && r2 < upper) {
      if (seen == rank)
        found = j;
      ++seen;
    }
  }
  list[word] = found;
}

/* The mutual neighbor list: entry j of particle i is kept only when i is
 * also in j's list, so the pair relation is symmetric and every particle
 * finds all the energy terms it takes part in. NDRange 8192 x 8. */
__kernel void water_neighbor_mutual(__global const uint *list,
                                    __global uint *mutual) {
  uint word = water_word(), i = (word >> 4) & WATER_PARTICLE_MASK;
  uint j = list[word], kept = WATER_NO_NEIGHBOR;
  if (j < WATER_PARTICLES) {
    uint base = (j & WATER_PARTICLE_MASK) * WATER_NEIGHBORS;
    for (uint slot = 0; slot < WATER_NEIGHBORS; ++slot)
      if (list[base + slot] == i)
        kept = j;
  }
  mutual[word] = kept;
}
