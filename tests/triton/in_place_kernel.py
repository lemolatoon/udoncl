"""Update a contiguous buffer through one public Triton pointer."""

import triton
import triton.language as tl


@triton.jit
def increment(values, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values_at_index = values + index
    tl.store(values_at_index, tl.load(values_at_index) + 1.0)
