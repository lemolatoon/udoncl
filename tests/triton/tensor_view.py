"""Apply pointwise arithmetic to a transposed tile before its only store."""

import triton
import triton.language as tl


@triton.jit
def transposed_affine(source, output):
    row = tl.arange(0, 4)
    column = tl.arange(0, 8)
    values = tl.load(source + row[:, None] * 8 + column[None, :])
    result = tl.trans(values) * 2.0 + 1.0
    tl.store(output + column[:, None] * 4 + row[None, :], result)
