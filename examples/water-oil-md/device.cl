#include "model.h"

WO_INLINE float wo_limit_scale(float x, float y, float z, float magnitude) {
  float norm_squared = x * x + y * y + z * z;
  return norm_squared > magnitude * magnitude ? magnitude / sqrt(norm_squared)
                                              : 1.0f;
}

/* Caller rotates gravity and origin acceleration into the container. Only
 * the shake term is limited, so tilting while stationary preserves gravity. */
WO_INLINE void wo_frame_acceleration(float x, float y, float z, float vx,
                                     float vy, float vz, float gx, float gy,
                                     float gz, float ax, float ay, float az,
                                     float wx, float wy, float wz, float rx,
                                     float ry, float rz, float *out_x,
                                     float *out_y, float *out_z) {
  /* c = omega × r, e = alpha × r, k = omega × v. */
  float cx = wy * z - wz * y, cy = wz * x - wx * z, cz = wx * y - wy * x;
  float ex = ry * z - rz * y, ey = rz * x - rx * z, ez = rx * y - ry * x;
  float kx = wy * vz - wz * vy, ky = wz * vx - wx * vz, kz = wx * vy - wy * vx;
  float sx = ax - ex - (wy * cz - wz * cy) - 2.0f * kx;
  float sy = ay - ey - (wz * cx - wx * cz) - 2.0f * ky;
  float sz = az - ez - (wx * cy - wy * cx) - 2.0f * kz;
  float scale = wo_limit_scale(sx, sy, sz, WO_SHAKE_LIMIT);
  *out_x = gx + sx * scale;
  *out_y = gy + sy * scale;
  *out_z = gz + sz * scale;
}

/* U(r) = 4(r^-12 - a r^-6). Both species share the repulsive core.
 * Below 0.86 diameters the force is continued linearly in displacement,
 * avoiding the singular derivative during a sharp shake. */
WO_INLINE float wo_pair_coefficient(float squared_distance, float attraction) {
  float limited =
      squared_distance < WO_CORE_SQUARED ? WO_CORE_SQUARED : squared_distance;
  float inverse2 = 1.0f / limited;
  float inverse6 = inverse2 * inverse2 * inverse2;
  return 24.0f * (inverse2 * inverse6 * (2.0f * inverse6 - attraction));
}

/* A deterministic, zero-mean, unit-variance bath variate from a sum of four
 * independent 12-bit uniforms. No RNG words pass through float textures. */
WO_INLINE float wo_bath_impulse(wo_word key) {
  wo_word a = wo_hash(key), b = wo_hash(key ^ 0xb5297a4du);
  wo_word sum =
      (a & 4095u) + ((a >> 16u) & 4095u) + (b & 4095u) + ((b >> 16u) & 4095u);
  return ((float)sum - 8190.0f) * (1.7320508f / 4096.0f);
}

__kernel void water_oil_kick(__global const float *state,
                             __global float *impulse, float gx, float gy,
                             float gz, float ax, float ay, float az, float wx,
                             float wy, float wz, float rx, float ry, float rz,
                             uint step, uint seed) {
  uint word = (uint)get_global_id(0);
  uint i = word / 4u, lane = word % 4u, base = i * 8u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  float species = state[base + 3u];
  float vx = state[base + 4u], vy = state[base + 5u], vz = state[base + 6u];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  for (uint j = 0u; j < WO_PARTICLES; ++j) {
    uint other = 8u * j;
    float dx = x - state[other], dy = y - state[other + 1u],
          dz = z - state[other + 2u];
    float squared_distance = dx * dx + dy * dy + dz * dz;
    if (i != j && squared_distance < WO_CUTOFF_SQUARED) {
      float attraction =
          species == state[other + 3u] ? 1.0f : WO_UNLIKE_ATTRACTION;
      float coefficient = wo_pair_coefficient(squared_distance, attraction);
      fx += dx * coefficient;
      fy += dy * coefficient;
      fz += dz * coefficient;
    }
  }

  float inverse_mass =
      species == 0.0f ? 1.0f / WO_WATER_MASS : 1.0f / WO_OIL_MASS;
  float frame_x, frame_y, frame_z;
  wo_frame_acceleration(x, y, z, vx, vy, vz, gx, gy, gz, ax, ay, az, wx, wy, wz,
                        rx, ry, rz, &frame_x, &frame_y, &frame_z);
  uint noise_key = seed ^ (step * 2654435761u) ^ (i * 2246822519u);
  float thermal = sqrt(WO_BATH_VARIANCE * inverse_mass);
  float next_x = (vx + (fx * inverse_mass + frame_x) * WO_DT) * WO_BATH_DECAY +
                 thermal * wo_bath_impulse(noise_key ^ 0x68e31da4u);
  float next_y = (vy + (fy * inverse_mass + frame_y) * WO_DT) * WO_BATH_DECAY +
                 thermal * wo_bath_impulse(noise_key ^ 0x1b56c4e9u);
  float next_z = (vz + (fz * inverse_mass + frame_z) * WO_DT) * WO_BATH_DECAY +
                 thermal * wo_bath_impulse(noise_key ^ 0x9e3779b9u);
  float speed_scale = wo_limit_scale(next_x, next_y, next_z, WO_SPEED_LIMIT);
  impulse[word] = (lane == 0u   ? next_x
                   : lane == 1u ? next_y
                   : lane == 2u ? next_z
                                : 0.0f) *
                  speed_scale;
}

/* With the velocity limit, one step can cross each wall at most once. A
 * reflection preserves the remaining distance and damps the normal speed.
 * Tangential velocity remains unchanged at each collision. */
WO_INLINE void wo_reflect(float *r, float *v, float wall) {
  float next = *r + *v * WO_DT;
  if (next > wall) {
    next = 2.0f * wall - next;
    *v *= -WO_WALL_RESTITUTION;
  } else if (next < -wall) {
    next = -2.0f * wall - next;
    *v *= -WO_WALL_RESTITUTION;
  }
  *r = next;
}

__kernel void water_oil_drift(__global const float *state,
                              __global const float *impulse,
                              __global float *next) {
  uint word = (uint)get_global_id(0);
  uint i = word / 8u, lane = word % 8u, base = i * 8u, kick = i * 4u;
  float x = state[base], y = state[base + 1u], z = state[base + 2u];
  float vx = impulse[kick], vy = impulse[kick + 1u], vz = impulse[kick + 2u];
  wo_reflect(&x, &vx, WO_HALF_X - WO_WALL_INSET);
  wo_reflect(&y, &vy, WO_HALF_Y - WO_WALL_INSET);
  wo_reflect(&z, &vz, WO_HALF_Z - WO_WALL_INSET);

  next[word] = lane == 0u   ? x
               : lane == 1u ? y
               : lane == 2u ? z
               : lane == 3u ? state[base + 3u]
               : lane == 4u ? vx
               : lane == 5u ? vy
               : lane == 6u ? vz
                            : 0.0f;
}

/* A compact quartic splat at each point of a regular 3D grid. Samples
 * include both ends of every axis. The display interpolates these samples
 * spatially and uses separate water/oil densities for color and opacity. */
__kernel void water_oil_density(__global const float *state,
                                __global float *field) {
  uint word = (uint)get_global_id(0), voxel = word / 4u, lane = word % 4u;
  uint ix = voxel % WO_FIELD_X;
  uint iy = (voxel / WO_FIELD_X) % WO_FIELD_Y;
  uint iz = voxel / (WO_FIELD_X * WO_FIELD_Y);
  float x = -WO_HALF_X + (float)ix * (2.0f * WO_HALF_X / (WO_FIELD_X - 1u));
  float y = -WO_HALF_Y + (float)iy * (2.0f * WO_HALF_Y / (WO_FIELD_Y - 1u));
  float z = -WO_HALF_Z + (float)iz * (2.0f * WO_HALF_Z / (WO_FIELD_Z - 1u));
  float water = 0.0f, oil = 0.0f;
  for (uint i = 0u; i < WO_PARTICLES; ++i) {
    uint base = 8u * i;
    float dx = x - state[base], dy = y - state[base + 1u],
          dz = z - state[base + 2u];
    float squared = dx * dx + dy * dy + dz * dz;
    if (squared < WO_FIELD_RADIUS_SQUARED) {
      float falloff = 1.0f - squared / WO_FIELD_RADIUS_SQUARED;
      float weight = falloff * falloff;
      if (state[base + 3u] == 0.0f)
        water += weight;
      else
        oil += weight;
    }
  }
  field[word] = lane == 0u ? water : lane == 1u ? oil : 0.0f;
}

/* A cheap visual mixing measurement for late joiners. It considers the
 * mixed volume as well as vertical stratification, so tilting a separated
 * liquid alone does not imply complete mixing. */
__kernel void water_oil_measure(__global const float *field,
                                __global float *summary) {
  uint lane = (uint)get_global_id(0);
  float water_sum = 0.0f, oil_sum = 0.0f, water_height = 0.0f,
        oil_height = 0.0f;
  float overlap = 0.0f;
  for (uint i = 0u; i < WO_FIELD_VOXELS; ++i) {
    uint offset = i * 4u;
    float water = field[offset], oil = field[offset + 1u];
    float height = (float)((i / WO_FIELD_X) % WO_FIELD_Y);
    water_sum += water;
    oil_sum += oil;
    water_height += water * height;
    oil_height += oil * height;
    overlap += water < oil ? water : oil;
  }
  float sum = water_sum + oil_sum;
  float fraction = sum > 0.0f ? (2.0f * overlap) / sum : 0.0f;
  float gap = (water_sum > 0.0f && oil_sum > 0.0f)
                  ? (oil_height / oil_sum - water_height / water_sum) *
                        (2.0f * WO_HALF_Y / (WO_FIELD_Y - 1u))
                  : 0.0f;
  summary[lane] = lane == 0u ? fraction : lane == 1u ? gap : 0.0f;
}
