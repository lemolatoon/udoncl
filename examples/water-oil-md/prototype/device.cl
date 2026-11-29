#include "state.h"

/* The state has one RGBA float texel per particle: x, y, z and species
 * (0 for water, 1 for oil). This short displacement from rest runs the
 * same texture reads, float math, and species-dependent pair force as
 * the intended MD model. The probe has no time integration loop. */
__kernel void displace(__global const float *before, __global float *after) {
  uint word = (uint)get_global_id(0);
  uint i = word / 4u, lane = word % 4u;
  uint base = i * 4u;
  float x = before[base], y = before[base + 1u], z = before[base + 2u];
  float species = before[base + 3u];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  for (uint j = 0u; j < PROBE_PARTICLES; ++j) {
    uint other = 4u * j;
    float dx = x - before[other], dy = y - before[other + 1u],
          dz = z - before[other + 2u];
    float r2 = dx * dx + dy * dy + dz * dz;
    if (i != j && r2 > 0.25f && r2 < 6.25f) {
      float inv2 = 1.0f / r2;
      float inv6 = inv2 * inv2 * inv2;
      float attraction = species == before[other + 3u] ? 1.0f : 0.25f;
      float scale = 24.0f * inv2 * inv6 * (2.0f * inv6 - attraction);
      fx += scale * dx;
      fy += scale * dy;
      fz += scale * dz;
    }
  }
  float inverse_mass = species == 0.0f ? 0.8f : 1.25f;
  float scale = 0.0002f * inverse_mass;
  after[word] = lane == 0u   ? x + scale * fx
                : lane == 1u ? y + scale * fy - 0.0003f
                : lane == 2u ? z + scale * fz
                             : species;
}
