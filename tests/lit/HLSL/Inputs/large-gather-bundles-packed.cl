__kernel void packed(__global const uint *input, __global float *output,
                     int base) {
  uint gid = get_global_id(0);
  uint word = input[base + gid];
  output[gid] = (float)(word & 15u);
}
