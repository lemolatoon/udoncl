"""Print OpenCL or LLVM input with one deliberately invalid MD draw property."""

import re
import sys


mutations = {
    "output-oob": ("out[word] =", "out[word + 1u] ="),
    "input-oob": ("state[base]", "state[base + 256u]"),
    "scatter": ("out[word] =", "out[word & 3u] ="),
    "write-input": ("out[word] =", "((__global float *)state)[word] ="),
    "barrier": ("out[word] =", "barrier(CLK_GLOBAL_MEM_FENCE); out[word] ="),
    "wrong-dimension": ("get_global_id(0)", "get_global_id(1)"),
    "unbounded-loop": ("++j)", "j += 0u)"),
}
layout = {"padded-f32": "-f32:64", "global-pointer64": "-p1:64:64"}

name, = sys.argv[1:]
source = sys.stdin.read()
if name in layout:
    source, edits = re.subn(r'(target datalayout = "[^"]*)"',
                            lambda match: match[1] + layout[name] + '"', source)
    if edits != 1:
        raise ValueError("expected exactly one target data layout")
else:
    original, replacement = mutations[name]
    if original not in source:
        raise ValueError(f"MD fixture is missing the input to mutate: {original}")
    source = source.replace(original, replacement)
sys.stdout.write(source)
