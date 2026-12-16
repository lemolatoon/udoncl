__kernel void square(__global const float *input, __global float *output) {
  size_t index = get_global_id(0);
  output[index] = input[index] * input[index];
}

__kernel void twice(__global const float *input, __global float *output) {
  size_t index = get_global_id(0);
  output[index] = input[index] + input[index];
}
