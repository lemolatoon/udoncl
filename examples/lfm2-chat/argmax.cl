/* Greedy decoding: the index of the largest logit of the last run, ties to
 * the lowest index. The model's logits are 65536 wide, but only the first
 * 64400 are token IDs of the tokenizer; the rest are never selected. One
 * work item reads every candidate. */
#define LFM2_ARGMAX_TOKENS 64400u

__kernel void lfm2_argmax(__global const float *logits, __global uint *token) {
  uint best = 0u;
  float value = 0.0f;
  for (uint index = 0u; index < LFM2_ARGMAX_TOKENS; ++index) {
    float candidate = logits[index];
    if (index == 0u || candidate > value) {
      value = candidate;
      best = index;
    }
  }
  token[get_global_id(0)] = best;
}
