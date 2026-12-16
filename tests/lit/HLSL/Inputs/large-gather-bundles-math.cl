__kernel void math_probe(__global const float *input, __global float *output) {
  uint gid = get_global_id(0);
  float value = input[gid];
  output[gid] = cos(value) + sin(value) + exp(value);
}
