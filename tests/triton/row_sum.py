import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(x, output, n_cols, ROW_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK_SIZE)
    values = tl.load(x + row * ROW_STRIDE + column, mask=column < n_cols, other=7.0)
    tl.store(output + row, tl.sum(values, axis=0))


@triton.jit
def row_square_sum_kernel(x, output, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offsets = row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(x + offsets)
    tl.store(output + row, tl.sum(values * values, axis=0))
