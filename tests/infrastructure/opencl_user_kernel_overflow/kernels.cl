/* Writes one word per work item of a 2D NDRange of 8192-wide rows. */
__kernel void fill_rows(__global const float *bias, __global float *output) {
  uint word = (uint)get_global_id(1) * 8192u + (uint)get_global_id(0);
  output[word] = bias[word & 15u] + 1.0f;
}
