__kernel void unguarded_index(__global const float *input,
                              __global const uint *indices,
                              __global float *output, int base,
                              int input_words) {
  uint gid = get_global_id(0);
  uint index = indices[gid];
  if (index < (uint)input_words)
    index = index;
  output[gid] = input[(uint)base + index];
}
