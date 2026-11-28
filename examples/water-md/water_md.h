/* Shared constants of the mW water molecular-dynamics example.
 *
 * Units: angstrom, femtosecond, g/mol, kcal/mol, kelvin.
 *
 * The model is mW coarse-grained water (V. Molinero and E. B. Moore,
 * J. Phys. Chem. B 113, 4008 (2009)): one particle per molecule interacting
 * through a Stillinger-Weber two-body plus three-body potential.
 *
 * tests/boundary/water_md_reference.py mirrors every value here; the
 * water-md-reference test checks that they agree. */
#ifndef UDONCL_EXAMPLES_WATER_MD_H
#define UDONCL_EXAMPLES_WATER_MD_H

/* Molecules. A power of two: Device kernels mask gathered indices with
 * WATER_PARTICLES - 1, and their NDRanges are fixed for 4096. */
#define WATER_PARTICLES 4096u
#define WATER_PARTICLE_MASK (WATER_PARTICLES - 1u)

/* Neighbor list entries per particle and the empty-entry sentinel. */
#define WATER_NEIGHBORS 16u
#define WATER_NO_NEIGHBOR 0xFFFFFFFFu

/* Closed box [0, X] x [0, Y] x [0, Z] with reflecting walls; y is vertical
 * and gravity points to -y. */
#define WATER_BOX_X 108.0f
#define WATER_BOX_Y 112.0f
#define WATER_BOX_Z 72.0f

/* Effective wetting floor: a short-range attraction scaled by the local bath
 * between the dry/cold and wet/warm targets (in units of 0.1 K). */
#define WATER_FLOOR_RANGE 8.0f
#define WATER_FLOOR_DEPTH 4.0f
#define WATER_FLOOR_DRY_TARGET 2500u
#define WATER_FLOOR_WET_TARGET 3000u

/* Temperature and liquid-fraction grid: cell = ix + 8 iy + 64 iz. */
#define WATER_GRID 8u
#define WATER_CELLS 512u
#define WATER_CELL_SCALE_X (8.0f / WATER_BOX_X)
#define WATER_CELL_SCALE_Y (8.0f / WATER_BOX_Y)
#define WATER_CELL_SCALE_Z (8.0f / WATER_BOX_Z)

/* mW Stillinger-Weber parameters (Molinero and Moore 2009, Table 1). */
#define WATER_EPSILON 6.189f
#define WATER_SIGMA 2.3925f
#define WATER_LAMBDA 23.15f
#define WATER_A 1.8f
#define WATER_COS0 (-1.0f / 3.0f)
#define WATER_SW_A 7.049556277f
#define WATER_SW_B 0.6022245584f
#define WATER_SW_GAMMA 1.2f
/* p = 4 and q = 0 are folded into the two-body expression. */
#define WATER_CUTOFF (WATER_A * WATER_SIGMA)
/* Pairs and triplet legs interact below r^2 = 18.375 (r = a sigma - 0.0199
 * A). Beyond it exp(sigma / (r - a sigma)) < exp(-120) and
 * exp(gamma sigma / (r - a sigma)) < exp(-144) are zero in float, so the
 * truncation changes no float32 energy, and r - a sigma stays clear of 0
 * after the float32 square root (just below a sigma it rounds up to a sigma
 * and 1 / (r - a sigma) would be infinite). */
#define WATER_INTERACTION_R2 18.375f
#define WATER_MASS 18.015f

/* kcal/mol expressed in g/mol A^2/fs^2, and the Boltzmann constant. */
#define WATER_KCAL 4.184e-4f
#define WATER_KB 0.0019872041f

/* Squared radii of the four neighbor-list distance bands. Band 0 covers the
 * interaction cutoff a*sigma = 4.3065 A (r^2 = 18.546); the list radius is
 * 5.0 A, a 0.69 A skin. When more than WATER_NEIGHBORS candidates fall
 * inside the list radius, nearer bands are kept first. The values are exact
 * binary fractions so the Device and the reference compare the same floats. */
#define WATER_BAND0_R2 18.5625f
#define WATER_BAND1_R2 20.75f
#define WATER_BAND2_R2 22.875f
#define WATER_BAND3_R2 25.0f

/* Tetrahedral order: up to four nearest neighbors closer than 3.2016 A. */
#define WATER_ORDER_R2 10.25f
/* A molecule whose order q is below this threshold counts as liquid. */
#define WATER_LIQUID_ORDER 0.8f

#endif
