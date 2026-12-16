"""Read bounded indirect input indices and reverse the output on a full tile."""

import triton
import triton.language as tl


@triton.jit
def guarded_indirect_gather(data, indices, output):
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    index = tl.load(indices + i)
    value = tl.load(data + index, mask=(0 <= index) & (index < 16), other=-7.0)
    tl.store(output + (31 - i), value)
