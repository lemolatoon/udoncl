"""Triton source for the dual-output kernel used by the AOT launch test."""

import triton
import triton.language as tl


@triton.jit
def dual_output(source, plus, twice, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(source + index)
    tl.store(plus + index, value + 1.0)
    tl.store(twice + index, value * 2.0)
