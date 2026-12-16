__kernel void guarded_index(__global const float *input,
                            __global const uint *indices,
                            __global float *output, int base, int input_words) {
  uint gid = get_global_id(0);
  uint index = indices[gid];
  float value = 0.0f;
  if (index < (uint)input_words)
    value = input[(uint)base + index];
  output[gid] = value;
}
