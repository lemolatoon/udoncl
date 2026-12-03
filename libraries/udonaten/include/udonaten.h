#ifndef UDONATEN_H
#define UDONATEN_H

#include "udondnn.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef udondnnHandle_t udonatenHandle_t;
typedef udondnnTensorDescriptor_t udonatenTensorDescriptor_t;
typedef udondnnStatus_t udonatenStatus_t;

/* ATen: add.Tensor(self, other, *, alpha=1). */
udonatenStatus_t
udonatenAdd(udonatenHandle_t handle, udonatenTensorDescriptor_t self_descriptor,
            const float *self, udonatenTensorDescriptor_t other_descriptor,
            const float *other, float alpha,
            udonatenTensorDescriptor_t output_descriptor, float *output);

/* ATen: sub.Tensor(self, other, *, alpha=1). */
udonatenStatus_t
udonatenSub(udonatenHandle_t handle, udonatenTensorDescriptor_t self_descriptor,
            const float *self, udonatenTensorDescriptor_t other_descriptor,
            const float *other, float alpha,
            udonatenTensorDescriptor_t output_descriptor, float *output);

/* ATen: mul.Tensor(self, other). */
udonatenStatus_t
udonatenMul(udonatenHandle_t handle, udonatenTensorDescriptor_t self_descriptor,
            const float *self, udonatenTensorDescriptor_t other_descriptor,
            const float *other, udonatenTensorDescriptor_t output_descriptor,
            float *output);

/* ATen: sigmoid(self). */
udonatenStatus_t udonatenSigmoid(udonatenHandle_t handle,
                                 udonatenTensorDescriptor_t input_descriptor,
                                 const float *input,
                                 udonatenTensorDescriptor_t output_descriptor,
                                 float *output);

/* ATen: relu(self). */
udonatenStatus_t udonatenRelu(udonatenHandle_t handle,
                              udonatenTensorDescriptor_t input_descriptor,
                              const float *input,
                              udonatenTensorDescriptor_t output_descriptor,
                              float *output);

/* ATen: tanh(self). */
udonatenStatus_t udonatenTanh(udonatenHandle_t handle,
                              udonatenTensorDescriptor_t input_descriptor,
                              const float *input,
                              udonatenTensorDescriptor_t output_descriptor,
                              float *output);

/* ATen: embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse). */
udonatenStatus_t udonatenEmbedding(udonatenHandle_t handle,
                                   udonatenTensorDescriptor_t weight_descriptor,
                                   const float *weight, const int32_t *indices,
                                   int indices_count, int64_t padding_idx,
                                   int scale_grad_by_freq, int sparse,
                                   udonatenTensorDescriptor_t output_descriptor,
                                   float *output);

/* ATen: rms_norm(input, normalized_shape, weight=None, eps=None). */
udonatenStatus_t
udonatenRmsNorm(udonatenHandle_t handle,
                udonatenTensorDescriptor_t input_descriptor, const float *input,
                const int64_t *normalized_shape, size_t normalized_dimensions,
                udonatenTensorDescriptor_t weight_descriptor,
                const float *weight, const float *epsilon,
                udonatenTensorDescriptor_t output_descriptor, float *output);

/* ATen: tile(input, dims). The dimensions are aligned to the trailing input
 * dimensions; omitted leading repeats are one, as in ATen tile_symint. */
udonatenStatus_t udonatenTile(udonatenHandle_t handle,
                              udonatenTensorDescriptor_t input_descriptor,
                              const float *input, const int64_t *dims,
                              size_t dimensions,
                              udonatenTensorDescriptor_t output_descriptor,
                              float *output);

/* The state of PyTorch's CUDA generator (at::CUDAGeneratorImpl): its seed
 * (current_seed) and its Philox offset (philox_offset_per_thread), which
 * every draw advances in steps of four.  {seed, 0} is manual_seed(seed). */
typedef struct udonatenGenerator {
  uint64_t seed;
  uint64_t philox_offset_per_thread;
} udonatenGenerator_t;

/* ATen: normal_(self, mean=0, std=1, *, generator) on CUDA, in place, with
 * mean and std in the float accumulation type ATen casts them to.  The
 * values are PyTorch's for a float tensor on a GPU whose resident threads
 * cover numel rounded up to 256 (normal_kernel in DistributionTemplates.h).
 * std must not be negative, as in ATen.  On success the generator's offset
 * advances by four per grid-stride pass, as PyTorch's does. */
udonatenStatus_t udonatenNormal_(udonatenHandle_t handle,
                                 udonatenTensorDescriptor_t self_descriptor,
                                 float *self, float mean, float std,
                                 udonatenGenerator_t *generator);

#ifdef __cplusplus
}
#endif

#endif
