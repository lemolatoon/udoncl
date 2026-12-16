"""Read mixed f32 and i32 inputs, guarding the gather and reversing the output."""

import triton
import triton.language as tl


@triton.jit
def guarded_indirect_gather(data, indices, output, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(indices + lane)
    value = tl.load(data + index, mask=(index >= 0) & (index < 16), other=-7.0)
    tl.store(output + (31 - lane), value)
