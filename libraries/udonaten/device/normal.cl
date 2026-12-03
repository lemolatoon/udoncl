#ifdef __OPENCL_C_VERSION__
#define UDONATEN_NORMAL_GID() ((size_t)get_global_id(0))
#else
#include <math.h>
#include <stddef.h>
typedef unsigned int uint;
extern size_t udonaten_normal_cpu_gid;
#define UDONATEN_NORMAL_GID() (udonaten_normal_cpu_gid)
#define __kernel
#define __global
#define log logf
#define sin sinf
#define cos cosf
#define sqrt sqrtf
#endif

/* Philox4x32-10 (Salmon et al., Random123), the counter-based generator
 * behind curand's curandStatePhilox4_32_10_t and PyTorch's CUDA generator. */
#define UDONATEN_NORMAL_PHILOX_M0 0xD2511F53u
#define UDONATEN_NORMAL_PHILOX_M1 0xCD9E8D57u
#define UDONATEN_NORMAL_PHILOX_W0 0x9E3779B9u
#define UDONATEN_NORMAL_PHILOX_W1 0xBB67AE85u

/* The high word of a 32 x 32 bit product from 16-bit limbs: Device code has
 * no 64-bit integers.  The low word is the wrapping 32-bit product. */
#define UDONATEN_NORMAL_MULHI(a, b)                                            \
  (((a) >> 16) * ((b) >> 16) + ((((a) & 0xffffu) * ((b) >> 16)) >> 16) +       \
   ((((a) >> 16) * ((b) & 0xffffu)) >> 16) +                                   \
   ((((((a) & 0xffffu) * ((b) & 0xffffu)) >> 16) +                             \
     ((((a) & 0xffffu) * ((b) >> 16)) & 0xffffu) +                             \
     ((((a) >> 16) * ((b) & 0xffffu)) & 0xffffu)) >>                           \
    16))

/* Ten rounds over the counter words c0..c3 with the key words k0, k1, both
 * uint lvalues.  The counter becomes the output block; the key is bumped. */
#define UDONATEN_NORMAL_PHILOX(c0, c1, c2, c3, k0, k1)                         \
  do {                                                                         \
    for (uint udonaten_normal_round = 0u; udonaten_normal_round < 10u;         \
         ++udonaten_normal_round) {                                            \
      uint udonaten_normal_hi0 =                                               \
          UDONATEN_NORMAL_MULHI(UDONATEN_NORMAL_PHILOX_M0, (c0));              \
      uint udonaten_normal_lo0 = UDONATEN_NORMAL_PHILOX_M0 * (c0);             \
      uint udonaten_normal_hi1 =                                               \
          UDONATEN_NORMAL_MULHI(UDONATEN_NORMAL_PHILOX_M1, (c2));              \
      uint udonaten_normal_lo1 = UDONATEN_NORMAL_PHILOX_M1 * (c2);             \
      (c0) = udonaten_normal_hi1 ^ (c1) ^ (k0);                                \
      (c1) = udonaten_normal_lo1;                                              \
      (c2) = udonaten_normal_hi0 ^ (c3) ^ (k1);                                \
      (c3) = udonaten_normal_lo0;                                              \
      (k0) += UDONATEN_NORMAL_PHILOX_W0;                                       \
      (k1) += UDONATEN_NORMAL_PHILOX_W1;                                       \
    }                                                                          \
  } while (0)

/* curand's uniform scales for Box-Muller: CURAND_2POW32_INV and
 * CURAND_2POW32_INV_2PI. */
#define UDONATEN_NORMAL_2POW32_INV 2.3283064e-10f
#define UDONATEN_NORMAL_2POW32_INV_2PI (2.3283064e-10f * 6.2831855f)

/* The carry out of the 32-bit sum s = a + b, from bits alone: the Device
 * proof has no zero extension of a comparison. */
#define UDONATEN_NORMAL_CARRY(a, b, s)                                         \
  ((((a) & (b)) | (((a) | (b)) & ~(s))) >> 31)

/* ATen-owned normal_(mean, std) on CUDA (DistributionTemplates.h
 * normal_kernel): thread idx of `threads` (block size times grid size) runs
 * curand_init(seed, idx, offset) and, for its k-th grid-stride pass, draws
 * curand_normal4, whose component ii lands on element
 * k * 4 * threads + ii * threads + idx.  curand_normal4 is Box-Muller over
 * one Philox block: components 0 and 1 are s*sin(v) and s*cos(v) of words 0
 * and 1, components 2 and 3 the same of words 2 and 3.  curand_init puts the
 * seed in the key, the subsequence idx in counter words 2 and 3 and offset/4
 * in words 0 and 1; PyTorch advances the offset in steps of four, so the k-th
 * draw is the Philox block of that counter plus k.  This gathers that value
 * for one element per fragment.  A fragment past numel copies `previous`, as
 * a Device pass writes every word of its output. */
__kernel void udonaten_normal(__global const float *previous,
                              __global float *output, int numel, int threads,
                              int seed_lo, int seed_hi, int offset_lo,
                              int offset_hi, float mean, float std) {
  uint gid = (uint)UDONATEN_NORMAL_GID();
  float value = previous[gid];
  if (gid < (uint)numel) {
    uint stride = (uint)threads;
    uint pass = gid / (4u * stride);
    uint lane = gid - pass * 4u * stride;
    uint component = lane / stride;
    uint idx = lane - component * stride;
    uint base_lo = ((uint)offset_lo >> 2) | ((uint)offset_hi << 30);
    uint base_hi = (uint)offset_hi >> 2;
    uint c0 = base_lo + pass;
    uint carry = UDONATEN_NORMAL_CARRY(base_lo, pass, c0);
    uint c1 = base_hi + carry;
    uint carry_hi = UDONATEN_NORMAL_CARRY(base_hi, carry, c1);
    uint c2 = idx + carry_hi;
    uint c3 = UDONATEN_NORMAL_CARRY(idx, carry_hi, c2);
    uint k0 = (uint)seed_lo;
    uint k1 = (uint)seed_hi;
    UDONATEN_NORMAL_PHILOX(c0, c1, c2, c3, k0, k1);
    uint radius_word = component < 2u ? c0 : c2;
    uint angle_word = component < 2u ? c1 : c3;
    float u = (float)radius_word * UDONATEN_NORMAL_2POW32_INV +
              UDONATEN_NORMAL_2POW32_INV / 2.0f;
    float v = (float)angle_word * UDONATEN_NORMAL_2POW32_INV_2PI +
              UDONATEN_NORMAL_2POW32_INV_2PI / 2.0f;
    float s = sqrt(-2.0f * log(u));
    float z = (component & 1u) == 0u ? s * sin(v) : s * cos(v);
    value = z * std + mean;
  }
  output[gid] = value;
}
