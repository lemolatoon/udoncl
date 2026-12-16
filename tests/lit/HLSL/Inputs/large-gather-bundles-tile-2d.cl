__kernel void tile_2d(__global const float *input, __global float *output) {
  uint x = get_global_id(0);
  uint y = get_global_id(1);
  uint gid = y * 8u + x;
  output[gid] = input[(gid + 1u) % 32u] + (float)(x + y);
}
