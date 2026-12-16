__kernel void add_scaled(__global const float *lhs, __global const float *rhs,
                         __global float *result, float scale) {
  uint gid = get_global_id(0);
  result[gid] = (lhs[gid] + rhs[gid]) * scale;
}
