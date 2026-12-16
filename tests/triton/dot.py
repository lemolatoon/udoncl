import triton
import triton.language as tl


@triton.jit
def dot_kernel(a, b, c, out, ROWS: tl.constexpr, COLS: tl.constexpr, INNER: tl.constexpr,
               A_ROW: tl.constexpr, A_INNER: tl.constexpr, B_INNER: tl.constexpr,
               B_COL: tl.constexpr, C_ROW: tl.constexpr, C_COL: tl.constexpr,
               USE_TF32: tl.constexpr):
    row = tl.arange(0, ROWS)[:, None]
    col = tl.arange(0, COLS)[None, :]
    inner = tl.arange(0, INNER)
    lhs = tl.load(a + row * A_ROW + inner[None, :] * A_INNER)
    rhs = tl.load(b + inner[:, None] * B_INNER + col * B_COL)
    acc = tl.load(c + row * C_ROW + col * C_COL)
    result = tl.dot(lhs, rhs, acc, input_precision="tf32" if USE_TF32 else "ieee")
    tl.store(out + row * COLS + col, result)


@triton.jit
def dot_default_kernel(a, b, out, ROWS: tl.constexpr, COLS: tl.constexpr, INNER: tl.constexpr):
    row = tl.arange(0, ROWS)[:, None]
    col = tl.arange(0, COLS)[None, :]
    inner = tl.arange(0, INNER)
    lhs = tl.load(a + row * INNER + inner[None, :])
    rhs = tl.load(b + inner[:, None] * COLS + col)
    tl.store(out + row * COLS + col, tl.dot(lhs, rhs, input_precision="ieee"))


@triton.jit
def tiled_dot_kernel(a, b, c, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     A_ROW: tl.constexpr, B_COL: tl.constexpr, C_ROW: tl.constexpr,
                     FLAT_GRID: tl.constexpr):
    if FLAT_GRID:
        pid = tl.program_id(0)
        tiles_n = tl.cdiv(N, BN)
        tile_m, tile_n = pid // tiles_n, pid % tiles_n
    else:
        tile_m, tile_n = tl.program_id(0), tl.program_id(1)
    row = (tile_m * BM + tl.arange(0, BM))[:, None]
    col = (tile_n * BN + tl.arange(0, BN))[None, :]
    inner = tl.arange(0, BK)
    lhs = tl.load(a + row * A_ROW + inner[None, :],
                  mask=(row < M) & (inner[None, :] < K), other=0.0)
    rhs = tl.load(b + inner[:, None] + col * B_COL,
                  mask=(inner[:, None] < K) & (col < N), other=0.0)
    active = (row < M) & (col < N)
    acc = tl.load(c + row * C_ROW + col, mask=active, other=0.0)
    dot = tl.dot(lhs, rhs, acc, input_precision="ieee")
    tl.store(out + row * N + col, dot, mask=active)


@triton.jit
def tiled_dot_loop_kernel(a, b, c, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          A_ROW: tl.constexpr, B_COL: tl.constexpr, C_ROW: tl.constexpr):
    row = (tl.program_id(0) * BM + tl.arange(0, BM))[:, None]
    col = (tl.program_id(1) * BN + tl.arange(0, BN))[None, :]
    active = (row < M) & (col < N)
    acc = tl.load(c + row * C_ROW + col, mask=active, other=0.0)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + tl.arange(0, BK)
        lhs = tl.load(a + row * A_ROW + inner[None, :],
                      mask=(row < M) & (inner[None, :] < K), other=0.0)
        rhs = tl.load(b + inner[:, None] + col * B_COL,
                      mask=(inner[:, None] < K) & (col < N), other=0.0)
        acc = tl.dot(lhs, rhs, acc, input_precision="ieee")
    tl.store(out + row * N + col, acc, mask=active)
