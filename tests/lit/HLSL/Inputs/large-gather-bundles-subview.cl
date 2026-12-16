__kernel void subview(__global const float *input, __global float *output,
                      int base) {
  uint gid = get_global_id(0);
  output[gid] = input[base + gid];
}
