/* Each word is a lane of a four-word texel, so neighbouring words take
 * different branches. `found` is a select of constants, and the merge of the
 * second branch compares it with its largest value: D3DCompile folded the
 * `all()` guard of that merge to one lane, and the other three lost their
 * values. */
__kernel void lane_merge(__global const float *value, __global float *out) {
  uint word = (uint)get_global_id(0);
  float x = value[word];
  uint found = 0u;
  if (x > 2.0f)
    found = 4u;
  else if (x > 0.0f)
    found = 3u;
  if (found >= 4u)
    x += 2.0f;
  out[word] = x;
}
