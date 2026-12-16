__kernel void two_outputs(__global const float *input, __global float *first,
                          __global float *second) {
  uint gid = get_global_id(0);
  first[gid] = input[gid];
  second[gid] = input[gid];
}
