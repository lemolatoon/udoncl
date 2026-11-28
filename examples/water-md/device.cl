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

/* The mW pair energy phi2(r) for r^2 < WATER_INTERACTION_R2; *slope is
 * (d phi2 / dr) / r, so the force on i from j is *slope * (r_j - r_i). */
INLINE float water_pair(float r2, float *slope) {
  float r = sqrt(r2), gap = r - WATER_CUTOFF;
  float h = exp(WATER_SIGMA / gap);
  float s2 = WATER_SIGMA * WATER_SIGMA / r2, s4 = s2 * s2;
  float poly = WATER_SW_A * WATER_EPSILON * (WATER_SW_B * s4 - 1.0f);
  float dpoly = -4.0f * WATER_SW_A * WATER_EPSILON * WATER_SW_B * s4 / r;
  float dh = -h * WATER_SIGMA / (gap * gap);
  *slope = (dpoly * h + poly * dh) / r;
  return poly * h;
}

/* exp(gamma sigma / (r - a sigma)) of a triplet leg, and its r derivative
 * divided by r. */
INLINE float water_leg(float r2, float *slope) {
  float r = sqrt(r2), gap = r - WATER_CUTOFF;
  float h = exp(WATER_SW_GAMMA * WATER_SIGMA / gap);
  *slope = -h * WATER_SW_GAMMA * WATER_SIGMA / (gap * gap) / r;
  return h;
}

/* The mW triplet energy phi3 of a centre with legs u and w (vectors from the
 * centre, both inside WATER_INTERACTION_R2), and its gradient with respect to u
 * (*gu*) and w (*gw*). */
INLINE float water_triplet(float ux, float uy, float uz, float u2, float wx,
                           float wy, float wz, float w2, float *gux, float *guy,
                           float *guz, float *gwx, float *gwy, float *gwz) {
  float du, dw;
  float hu = water_leg(u2, &du), hw = water_leg(w2, &dw);
  float inv = 1.0f / (sqrt(u2) * sqrt(w2));
  float c = (ux * wx + uy * wy + uz * wz) * inv;
  float delta = c - WATER_COS0;
  float strength = WATER_LAMBDA * WATER_EPSILON;
  float angular = strength * 2.0f * delta * hu * hw;
  float radial_u = strength * delta * delta * du * hw;
  float radial_w = strength * delta * delta * hu * dw;
  float cu = c / u2, cw = c / w2;
  *gux = angular * (wx * inv - cu * ux) + radial_u * ux;
  *guy = angular * (wy * inv - cu * uy) + radial_u * uy;
  *guz = angular * (wz * inv - cu * uz) + radial_u * uz;
  *gwx = angular * (ux * inv - cw * wx) + radial_w * wx;
  *gwy = angular * (uy * inv - cw * wy) + radial_w * wy;
  *gwz = angular * (uz * inv - cw * wz) + radial_w * wz;
  return strength * delta * delta * hu * hw;
}

/* Forces and per-particle energies from the mutual list:
 * force[4 i .. 4 i + 2] = -dE/dr_i and force[4 i + 3] = E_i, where
 * E_i = 1/2 sum_{j in M(i)} phi2(r_ij) + sum_{j<k in M(i)} phi3(i; j, k) and
 * E = sum_i E_i. The force on i gathers its pairs, the triplets centred on
 * i, and the triplets centred on each neighbor j in which i is a leg (M is
 * symmetric, so those are the triplets (j; i, k) for k in M(j)).
 * NDRange 8192 x 2. */
__kernel void water_force(__global const float *state,
                          __global const uint *mutual, __global float *force) {
  uint word = water_word(), i = (word >> 2) & WATER_PARTICLE_MASK,
       lane = word & 3u;
  uint base = i * 8u, row = i * WATER_NEIGHBORS;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f, energy = 0.0f;
  for (uint a = 0; a < WATER_NEIGHBORS; ++a) {
    uint j = mutual[row + a];
    if (j < WATER_PARTICLES) {
      uint jj = j & WATER_PARTICLE_MASK, jbase = jj * 8u;
      float xj = state[jbase], yj = state[jbase + 1u], zj = state[jbase + 2u];
      float ux = xj - x, uy = yj - y, uz = zj - z;
      float u2 = ux * ux + uy * uy + uz * uz;
      if (u2 < WATER_INTERACTION_R2) {
        float slope;
        energy += 0.5f * water_pair(u2, &slope);
        fx += slope * ux;
        fy += slope * uy;
        fz += slope * uz;
        float gux, guy, guz, gwx, gwy, gwz;
        /* Triplets (i; j, k) for k after j in i's list. */
        for (uint b = 0; b < WATER_NEIGHBORS; ++b) {
          uint k = mutual[row + b];
          if (b > a && k < WATER_PARTICLES) {
            uint kbase = (k & WATER_PARTICLE_MASK) * 8u;
            float wx = state[kbase] - x, wy = state[kbase + 1u] - y,
                  wz = state[kbase + 2u] - z;
            float w2 = wx * wx + wy * wy + wz * wz;
            if (w2 < WATER_INTERACTION_R2) {
              energy += water_triplet(ux, uy, uz, u2, wx, wy, wz, w2, &gux,
                                      &guy, &guz, &gwx, &gwy, &gwz);
              fx += gux + gwx;
              fy += guy + gwy;
              fz += guz + gwz;
            }
          }
        }
        /* Triplets (j; i, k) for the other neighbors k of j. */
        uint jrow = jj * WATER_NEIGHBORS;
        for (uint b = 0; b < WATER_NEIGHBORS; ++b) {
          uint k = mutual[jrow + b];
          if (k < WATER_PARTICLES && k != i) {
            uint kbase = (k & WATER_PARTICLE_MASK) * 8u;
            float wx = state[kbase] - xj, wy = state[kbase + 1u] - yj,
                  wz = state[kbase + 2u] - zj;
            float w2 = wx * wx + wy * wy + wz * wz;
            if (w2 < WATER_INTERACTION_R2) {
              water_triplet(-ux, -uy, -uz, u2, wx, wy, wz, w2, &gux, &guy, &guz,
                            &gwx, &gwy, &gwz);
              fx -= gux;
              fy -= guy;
              fz -= guz;
            }
          }
        }
      }
    }
  }
  force[word] = lane == 0u ? fx : lane == 1u ? fy : lane == 2u ? fz : energy;
}

/* A coordinate mirrored into [0, box]; the velocity reverses on a bounce. */
INLINE float water_wall(float x, float box, float *v) {
  float result = x;
  if (x < 0.0f) {
    result = -x;
    *v = -*v;
  } else if (x > box) {
    result = 2.0f * box - x;
    *v = -*v;
  }
  return result;
}

/* Word `lane` of a particle's state. */
INLINE float water_state_word(uint lane, float x, float y, float z, float vx,
                              float vy, float vz) {
  return lane == 0u   ? x
         : lane == 1u ? y
         : lane == 2u ? z
         : lane == 4u ? vx
         : lane == 5u ? vy
         : lane == 6u ? vz
                      : 0.0f;
}

/* The grid cell of a position: ix + 8 iy + 64 iz, clamped to the grid. */
INLINE uint water_axis_cell(float x, float scale) {
  float c = floor(x * scale);
  uint cell = 0u;
  if (c >= (float)(WATER_GRID - 1u))
    cell = WATER_GRID - 1u;
  else if (c > 0.0f)
    cell = (uint)c;
  return cell;
}

INLINE uint water_cell(float x, float y, float z) {
  uint cell = water_axis_cell(x, WATER_CELL_SCALE_X) +
              WATER_GRID * water_axis_cell(y, WATER_CELL_SCALE_Y) +
              WATER_GRID * WATER_GRID * water_axis_cell(z, WATER_CELL_SCALE_Z);
  return cell & (WATER_CELLS - 1u);
}

/* A warm cell wets the reflecting floor. The attraction is the derivative of
 * a quadratic potential well for a fixed target. The bulk stays unmodified,
 * and the cold block sees no attraction. Returns a force in kcal/mol/A. */
INLINE float water_floor_force(float y, uint target) {
  if (y >= WATER_FLOOR_RANGE || target <= WATER_FLOOR_DRY_TARGET)
    return 0.0f;
  float strength =
      target >= WATER_FLOOR_WET_TARGET
          ? 1.0f
          : (float)(target - WATER_FLOOR_DRY_TARGET) /
                (float)(WATER_FLOOR_WET_TARGET - WATER_FLOOR_DRY_TARGET);
  return -(2.0f * WATER_FLOOR_DEPTH / WATER_FLOOR_RANGE) * strength *
         (1.0f - y / WATER_FLOOR_RANGE);
}

/* Velocity Verlet, first half: a half kick with the forces of the current
 * positions, then a full drift; a particle leaving the box [0, X] x [0, Y] x
 * [0, Z] is mirrored back with that velocity component reversed. gravity
 * (A/fs^2) accelerates toward -y. Reads state A, writes state B.
 * NDRange 8192 x 4. */
__kernel void water_drift(__global const float *state,
                          __global const float *force,
                          __global const uint *temperature, __global float *out,
                          float dt, float gravity) {
  uint word = water_word(), i = (word >> 3) & WATER_PARTICLE_MASK,
       lane = word & 7u;
  uint base = i * 8u, fbase = i * 4u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  float floor_force = 0.0f;
  if (y < WATER_FLOOR_RANGE)
    floor_force = water_floor_force(y, temperature[water_cell(x, y, z)]);
  float kick = 0.5f * dt * (WATER_KCAL / WATER_MASS);
  float vx = state[base + 4u] + kick * force[fbase];
  float vy = state[base + 5u] + kick * (force[fbase + 1u] + floor_force) -
             0.5f * dt * gravity;
  float vz = state[base + 6u] + kick * force[fbase + 2u];
  x = water_wall(x + dt * vx, WATER_BOX_X, &vx);
  y = water_wall(y + dt * vy, WATER_BOX_Y, &vy);
  z = water_wall(z + dt * vz, WATER_BOX_Z, &vz);
  out[word] = water_state_word(lane, x, y, z, vx, vy, vz);
}

/* PCG-RXS-M-XS 32-bit hash (Jarzynski and Olano, JCGT 2020). */
INLINE uint water_pcg(uint value) {
  uint state = value * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

/* The top 24 bits of a hash as a uniform number in (0, 1]. */
INLINE float water_uniform(uint bits) {
  return (float)((bits >> 8u) + 1u) * (1.0f / 16777216.0f);
}

#define WATER_TWO_PI 6.28318530717958647692f

/* Velocity Verlet, second half, then the Langevin thermostat: a half kick
 * with the forces of the drifted positions, gravity and the floor, then
 * v <- c1 v + sqrt((1 - c1^2) kB T / m) xi with c1 = exp(-friction dt), T
 * the target of the particle's cell (temperature: 0.1 K units per cell)
 * and xi three standard normal numbers hashed from step, seed and the
 * particle index. friction = 0 leaves plain velocity Verlet. Reads state B,
 * writes state A. NDRange 8192 x 4. */
__kernel void water_kick(__global const float *state,
                         __global const float *force,
                         __global const uint *temperature, __global float *out,
                         float dt, float gravity, float friction, uint step,
                         uint seed) {
  uint word = water_word(), i = (word >> 3) & WATER_PARTICLE_MASK,
       lane = word & 7u;
  uint base = i * 8u, fbase = i * 4u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  uint target = temperature[water_cell(x, y, z)];
  float floor_force = water_floor_force(y, target);
  float kick = 0.5f * dt * (WATER_KCAL / WATER_MASS);
  float vx = state[base + 4u] + kick * force[fbase];
  float vy = state[base + 5u] + kick * (force[fbase + 1u] + floor_force) -
             0.5f * dt * gravity;
  float vz = state[base + 6u] + kick * force[fbase + 2u];
  float kelvin = (float)target * 0.1f;
  float c1 = exp(-friction * dt);
  float sigma =
      sqrt((1.0f - c1 * c1) * WATER_KB * kelvin * (WATER_KCAL / WATER_MASS));
  uint key = water_pcg(seed ^ water_pcg(step)) + i * 4u;
  float u0 = water_uniform(water_pcg(key)),
        u1 = water_uniform(water_pcg(key + 1u)),
        u2 = water_uniform(water_pcg(key + 2u)),
        u3 = water_uniform(water_pcg(key + 3u));
  float r0 = sqrt(-2.0f * log(u0)), r1 = sqrt(-2.0f * log(u2));
  float a0 = WATER_TWO_PI * u1, a1 = WATER_TWO_PI * u3;
  vx = c1 * vx + sigma * (r0 * cos(a0));
  vy = c1 * vy + sigma * (r0 * sin(a0));
  vz = c1 * vz + sigma * (r1 * cos(a1));
  out[word] = water_state_word(lane, x, y, z, vx, vy, vz);
}

/* (cos psi + 1/3)^2 of the angle between two bond vectors. */
INLINE float water_bond_term(float ax, float ay, float az, float bx, float by,
                             float bz) {
  float c = (ax * bx + ay * by + az * bz) / (sqrt(ax * ax + ay * ay + az * az) *
                                             sqrt(bx * bx + by * by + bz * bz));
  float d = c + 1.0f / 3.0f;
  return d * d;
}

/* Tetrahedral order q of each particle from its n <= 4 nearest mutual
 * neighbors closer than sqrt(WATER_ORDER_R2), nearest first (ties by
 * index): q = 1 - 9 / (4 P) sum (cos psi + 1/3)^2 over the P = n (n - 1) / 2
 * bond pairs, the Errington-Debenedetti q for n = 4; q = 0 for n < 2.
 * Four words per particle: q, n, 0, 0. With rgba32_float texels the four
 * words of a texel then share one particle and every branch is uniform: a
 * one-word-per-particle layout puts four particles in a texel, and D3D
 * FXC miscompiles the per-lane branch merges the word-texel emitter
 * generates for the rounds below (lanes with fewer neighbors lose their
 * sum). NDRange 8192 x 2. */
__kernel void water_order(__global const float *state,
                          __global const uint *mutual, __global float *order) {
  uint word = water_word(), i = (word >> 2) & WATER_PARTICLE_MASK,
       lane = word & 3u;
  uint base = i * 8u, row = i * WATER_NEIGHBORS;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  float n0x = 0.0f, n0y = 0.0f, n0z = 0.0f, n1x = 0.0f, n1y = 0.0f, n1z = 0.0f;
  float n2x = 0.0f, n2y = 0.0f, n2z = 0.0f, n3x = 0.0f, n3y = 0.0f, n3z = 0.0f;
  uint found = 0u, last_j = 0u;
  float last_r2 = -1.0f;
  /* Selection by rounds: round m takes the nearest neighbor after the one
   * round m - 1 took in (r^2, index) order. */
  for (uint m = 0; m < 4u; ++m) {
    float best_r2 = WATER_ORDER_R2, bx = 0.0f, by = 0.0f, bz = 0.0f;
    uint best_j = WATER_NO_NEIGHBOR;
    for (uint a = 0; a < WATER_NEIGHBORS; ++a) {
      uint j = mutual[row + a];
      if (j < WATER_PARTICLES) {
        uint jbase = (j & WATER_PARTICLE_MASK) * 8u;
        float dx = state[jbase] - x, dy = state[jbase + 1u] - y,
              dz = state[jbase + 2u] - z;
        float r2 = dx * dx + dy * dy + dz * dz;
        bool after = r2 > last_r2 || (r2 == last_r2 && j > last_j);
        bool before = r2 < best_r2 || (r2 == best_r2 && j < best_j);
        if (r2 < WATER_ORDER_R2 && after && before) {
          best_r2 = r2;
          best_j = j;
          bx = dx;
          by = dy;
          bz = dz;
        }
      }
    }
    if (best_j != WATER_NO_NEIGHBOR) {
      if (m == 0u) {
        n0x = bx;
        n0y = by;
        n0z = bz;
      } else if (m == 1u) {
        n1x = bx;
        n1y = by;
        n1z = bz;
      } else if (m == 2u) {
        n2x = bx;
        n2y = by;
        n2z = bz;
      } else {
        n3x = bx;
        n3y = by;
        n3z = bz;
      }
      found = m + 1u;
      last_r2 = best_r2;
      last_j = best_j;
    }
  }
  float sum = 0.0f;
  if (found >= 2u)
    sum += water_bond_term(n0x, n0y, n0z, n1x, n1y, n1z);
  if (found >= 3u)
    sum += water_bond_term(n0x, n0y, n0z, n2x, n2y, n2z) +
           water_bond_term(n1x, n1y, n1z, n2x, n2y, n2z);
  if (found >= 4u)
    sum += water_bond_term(n0x, n0y, n0z, n3x, n3y, n3z) +
           water_bond_term(n1x, n1y, n1z, n3x, n3y, n3z) +
           water_bond_term(n2x, n2y, n2z, n3x, n3y, n3z);
  float pairs = (float)(found * (found - 1u) / 2u);
  float q = found >= 2u ? 1.0f - 9.0f / (4.0f * pairs) * sum : 0.0f;
  order[word] = lane == 0u ? q : lane == 1u ? (float)found : 0.0f;
}

/* Liquid fraction of each grid cell (cell = ix + 8 iy + 64 iz): four uint
 * words per cell, the liquid molecules per thousand rounded to nearest (0
 * for an empty cell), the molecules, the liquid molecules (order q below
 * WATER_LIQUID_ORDER), and 0. Each cell gathers over all particles.
 * NDRange 2048. */
__kernel void water_liquid_fraction(__global const float *state,
                                    __global const float *order,
                                    __global uint *fraction) {
  uint word = (uint)get_global_id(0), cell = (word >> 2) & (WATER_CELLS - 1u),
       lane = word & 3u;
  uint population = 0u, liquid = 0u;
  for (uint j = 0; j < WATER_PARTICLES; ++j) {
    uint base = j * 8u;
    if (water_cell(state[base], state[base + 1u], state[base + 2u]) == cell) {
      ++population;
      if (order[j * 4u] < WATER_LIQUID_ORDER)
        ++liquid;
    }
  }
  uint per_mille =
      population > 0u ? (liquid * 1000u + population / 2u) / population : 0u;
  fraction[word] = lane == 0u   ? per_mille
                   : lane == 1u ? population
                   : lane == 2u ? liquid
                                : 0u;
}
