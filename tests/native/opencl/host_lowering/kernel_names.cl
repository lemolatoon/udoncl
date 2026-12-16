/* The three kernels of kernel_names.c, chained through three buffers. */
__kernel void host_lowering_name_a(__global const float *input,
                                   __global float *output) {
  size_t index = get_global_id(0);
  output[index] = input[index] + 1.0f;
}

__kernel void host_lowering_name_b(__global const float *input,
                                   __global float *output) {
  size_t index = get_global_id(0);
  output[index] = input[index] * 2.0f;
}

__kernel void host_lowering_name_c(__global const float *input,
                                   __global float *output) {
  size_t index = get_global_id(0);
  output[index] = input[index] + 3.0f;
}
