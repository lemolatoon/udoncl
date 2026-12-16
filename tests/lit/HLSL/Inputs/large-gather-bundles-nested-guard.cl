__kernel void nested_guard(__global const float *input, __global float *output,
                           int count, int limit) {
  uint gid = get_global_id(0);
  float value = 0.0f;
  if (gid < (uint)count)
    if (gid < (uint)limit)
      value = input[gid];
  output[gid] = value;
}
