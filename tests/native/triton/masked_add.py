"""A Triton masked pointwise kernel shared by compiler and interpreter tests."""

import triton
import triton.language as tl


@triton.jit
def masked_add(x, y, output, count, BLOCK_SIZE: tl.constexpr):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = index < count
    a = tl.load(x + index, mask=in_bounds & ((index & 3) != 1), other=7.0)
    b = tl.load(y + index, mask=in_bounds, other=0.0)
    tl.store(output + index, a + b, mask=in_bounds & ((index & 7) != 2))
