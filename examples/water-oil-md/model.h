#ifndef UDONCL_EXAMPLES_WATER_OIL_MD_MODEL_H
#define UDONCL_EXAMPLES_WATER_OIL_MD_MODEL_H

/* Length is measured in Lennard–Jones diameters. A diameter maps to
 * 0.025 m; the particle box has the same proportions as the exhibit. */
#define WO_HALF_X 4.4f
#define WO_HALF_Y 6.0f
#define WO_HALF_Z 2.8f
#define WO_WALL_INSET 0.3f
#define WO_WALL_RESTITUTION 0.70f
#define WO_COLUMNS 8u
#define WO_ROWS 8u
#define WO_DEPTH 5u
#define WO_PARTICLES (WO_COLUMNS * WO_ROWS * WO_DEPTH)
#define WO_SPECIES_COUNT (WO_PARTICLES / 2u)

/* State texels are (x,y,z,species) and (vx,vy,vz,0). The kick stage
 * uses just one temporary velocity texel per particle. */
#define WO_STATE_WORDS (8u * WO_PARTICLES)
#define WO_KICK_WORDS (4u * WO_PARTICLES)

/* Linear texture, with water and oil density in its first two lanes. */
#define WO_FIELD_X 12u
#define WO_FIELD_Y 16u
#define WO_FIELD_Z 8u
#define WO_FIELD_VOXELS (WO_FIELD_X * WO_FIELD_Y * WO_FIELD_Z)
#define WO_FIELD_WORDS (4u * WO_FIELD_VOXELS)
#define WO_FIELD_RADIUS_SQUARED (1.45f * 1.45f)

/* Units are reduced MD units. The exhibit clock uses 180 substeps/s. */
#define WO_SECONDS_TO_STEPS 180u
#define WO_DT 0.012f
#define WO_WATER_MASS 1.55f
#define WO_OIL_MASS 0.90f
#define WO_UNLIKE_ATTRACTION 0.45f
#define WO_CUTOFF_SQUARED 6.25f
#define WO_CORE_SQUARED (0.86f * 0.86f)

/* A 0.10 s input time unit and the length unit above give local
 * acceleration as m/s² × 0.4, angular velocity as rad/s × 0.10
 * and angular acceleration as rad/s² × 0.01. */
#define WO_UPRIGHT_GRAVITY 3.924f
#define WO_SHAKE_LIMIT 42.0f
#define WO_SPEED_LIMIT 8.0f

/* Ornstein–Uhlenbeck bath at reduced temperature 0.60 and friction 1.50.
 * exp(-friction * dt) and (1 - exp(-2 * friction * dt)) * temperature. */
#define WO_BATH_DECAY 0.98216103f
#define WO_BATH_VARIANCE 0.021215824f

/* The initial lattice contains eight layers and ends below 30% headspace. */
#define WO_LATTICE_X 1.06f
#define WO_LATTICE_Y 1.06f
#define WO_LATTICE_Z 1.055f
#define WO_LATTICE_BOTTOM (-5.42f)
#define WO_LATTICE_JITTER 0.031f
#define WO_MAX_MIXING 1000
#define WO_MAX_PAIRS_PER_CALL 4

#define WO_INLINE static inline __attribute__((always_inline))
#ifdef __OPENCL_C_VERSION__
typedef uint wo_word;
#else
#include <stdint.h>
typedef uint32_t wo_word;
#endif

WO_INLINE wo_word wo_hash(wo_word value) {
  wo_word state = value * 747796405u + 2891336453u;
  wo_word mixed = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (mixed >> 22u) ^ mixed;
}

#endif
