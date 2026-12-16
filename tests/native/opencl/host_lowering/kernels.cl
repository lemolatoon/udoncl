/* output = factor * input + 1, one word per work item. */
__kernel void host_lowering_scale(__global const float *input,
                                  __global float *output, float factor) {
  size_t index = get_global_id(0);
  output[index] = factor * input[index] + 1.0f;
}
