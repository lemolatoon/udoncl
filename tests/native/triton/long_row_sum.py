import triton
import triton.language as tl


@triton.jit
def long_row_sum(x, output, n_cols, ROW_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK_SIZE)
    values = tl.load(x + row * ROW_STRIDE + column, mask=column < n_cols, other=7.0)
    tl.store(output + row, tl.sum(values, axis=0))
