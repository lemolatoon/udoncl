"""Write a texture-transpose graph with one chosen variation."""

from pathlib import Path
import re
import sys


case, source_path, output_path, *extra = sys.argv[1:]
source = Path(source_path).read_text(encoding="utf-8")
if case == "mixed":
    source = source.replace("%value = memref.load %source[%address]",
                            "%value = memref.load %source[%i]")
elif case == "odd":
    rows, columns = 31, 67
    source = (source.replace("2048", str(rows * columns))
              .replace("capacity_bytes = 8192", f"capacity_bytes = {rows * columns * 4}")
              .replace("%rows = arith.constant 32", f"%rows = arith.constant {rows}")
              .replace("%columns = arith.constant 64", f"%columns = arith.constant {columns}"))
elif case == "transfer":
    source = source.replace("    return %twice : i32", """\
    %zero = arith.constant 0 : i32
    %bytes = arith.constant 8192 : i32
    %copied = vrc.buffer_copy %temporary, %first, %zero, %zero, %bytes
        : (!vrc.buffer, !vrc.buffer, i32, i32, i32) -> !vrc.event
    return %twice : i32""")
elif case == "triton":
    lowered, = extra
    kernel = re.search(r"^    gpu.func @transpose_probe\b.*?^    }$",
                       Path(lowered).read_text(encoding="utf-8"),
                       re.MULTILINE | re.DOTALL)[0]
    source = re.sub(r"^    gpu.func @select_words\b.*?^    }$",
                    lambda _: kernel.replace("@transpose_probe", "@select_words"),
                    source, count=1, flags=re.MULTILINE | re.DOTALL)
else:
    raise ValueError(f"unknown texture transpose input: {case}")
Path(output_path).write_text(source, encoding="utf-8")
