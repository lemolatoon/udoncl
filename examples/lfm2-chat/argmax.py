"""Greedy decoding on the real LFM2 logits, with one Triton program."""

import triton
import triton.language as tl


@triton.jit
def lfm2_argmax_triton(logits, token):
    # The model pads its logit row to 65536. The tokenizer has 64400 IDs.
    best_value = tl.load(logits)
    best_index = tl.full((), 0, tl.int32)
    index = tl.full((), 1, tl.int32)
    while index < 64400:
        candidate = tl.load(logits + index)
        better = candidate > best_value
        best_index = tl.where(better, index, best_index)
        best_value = tl.where(better, candidate, best_value)
        index += 1
    tl.store(token, best_index)
