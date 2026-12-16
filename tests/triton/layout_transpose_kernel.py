import triton
import triton.language as tl

@triton.jit
def transpose_probe(source, destination, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = (i % 32) * 64 + i // 32
    tl.store(destination + i, tl.load(source + index))
