"""Masked dynamic row sum and fixed-width square sum."""

import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(data, output, count, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    values = tl.load(data + row * STRIDE + column, mask=column < count, other=7.0)
    tl.store(output + row, tl.sum(values, axis=0))


@triton.jit
def row_square_sum_kernel(data, output, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    values = tl.load(data + row * BLOCK + column)
    tl.store(output + row, tl.sum(values * values, axis=0))
