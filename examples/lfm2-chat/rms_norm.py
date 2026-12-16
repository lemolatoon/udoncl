"""The two device passes of weighted RMSNorm for a single hidden row."""

import triton
import triton.language as tl


@triton.jit
def rms_norm_square_sum(x, partials, CHUNK: tl.constexpr):
    chunk = tl.program_id(0)
    offsets = chunk * CHUNK + tl.arange(0, CHUNK)
    values = tl.load(x + offsets)
    tl.store(partials + chunk, tl.sum(values * values, axis=0))


@triton.jit
def rms_norm_weighted(x, partials, scale, y, epsilon, WIDTH: tl.constexpr,
                      PARTIALS: tl.constexpr):
    element = tl.program_id(0)
    total = tl.full((), 0.0, tl.float32)
    index = tl.full((), 0, tl.int32)
    while index < PARTIALS:
        total += tl.load(partials + index)
        index += 1
    inverse = 1.0 / tl.sqrt(total / WIDTH + epsilon)
    normalized = tl.load(x + element) * inverse
    tl.store(y + element, normalized * tl.load(scale + element))
