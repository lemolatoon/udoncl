"""Reference the original Triton kernel and the renderer's FP32 reductions."""

import argparse
import math
from pathlib import Path
import struct


ROWS = 3
COLUMNS = 8193
TILE = 16384


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def staged_sum(row, count, stage_width):
    terms = list(row[:count]) + [7.0] * (TILE - count)

    def sequential(values):
        total = values[0]
        for value in values[1:]:
            total = float32(total + value)
        return total

    partials = [sequential(terms[start:start + stage_width])
                for start in range(0, len(terms), stage_width)]
    total = sequential(partials)
    # A contribution passes through its partial sum and then the final sum.
    unit_roundoff = 2 ** -24
    roundings = stage_width + len(partials) - 2
    relative_error = roundings * unit_roundoff / (1 - roundings * unit_roundoff)
    return total, math.fsum(terms), relative_error * math.fsum(map(abs, terms))


def interpreter(source, count):
    import numpy as np
    import torch

    from long_row_sum import long_row_sum

    values = torch.from_numpy(np.array(source, dtype=np.float32).reshape(ROWS, COLUMNS))
    result = torch.empty((ROWS,), dtype=torch.float32)
    long_row_sum[(ROWS,)](values, result, count, COLUMNS, TILE)
    return result.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("count", type=int)
    parser.add_argument("--stage-width", type=int, choices=(5410, 8192))
    parser.add_argument("--checked-ir", action="store_true")
    args = parser.parse_args()
    if args.checked_ir and args.stage_width is None:
        parser.error("--checked-ir requires --stage-width")
    source = struct.unpack(f"<{ROWS * COLUMNS}f", Path(args.input).read_bytes())
    reference = None if args.checked_ir else interpreter(source, args.count)
    if args.stage_width is None:
        assert reference is not None
        result = reference
    else:
        result = []
        for index in range(ROWS):
            row = source[index * COLUMNS:(index + 1) * COLUMNS]
            staged, exact, limit = staged_sum(row, args.count, args.stage_width)
            if math.isnan(exact):
                assert math.isnan(staged)
                if reference is not None:
                    assert math.isnan(reference[index]), (index, reference[index])
            else:
                assert abs(staged - exact) <= limit, (index, staged, exact, limit)
                if reference is not None:
                    assert abs(reference[index] - exact) <= limit, (index, reference[index], exact, limit)
            result.append(staged)
    Path(args.output).write_bytes(struct.pack(f"<{ROWS}f", *result))


if __name__ == "__main__":
    main()
