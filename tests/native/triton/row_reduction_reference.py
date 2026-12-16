"""Run each row reduction under the upstream Triton CPU interpreter."""

import argparse
import os
from pathlib import Path

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("Run this reference with TRITON_INTERPRET=1")

import numpy as np
import torch

from row_reduction import row_square_sum_kernel, row_sum_kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    data = torch.from_numpy(np.fromfile(args.input, dtype=np.float32))
    if args.count is None:
        if data.numel() != 32 * 64:
            parser.error("expected 32 rows with 64 values each")
        output = torch.empty(32, dtype=torch.float32)
        row_square_sum_kernel[(32,)](data, output, BLOCK=64, num_warps=4)
    else:
        if not 0 <= args.count <= 259 or data.numel() != 3 * 259:
            parser.error("expected three rows of 259 values and a count from 0 to 259")
        output = torch.empty(3, dtype=torch.float32)
        row_sum_kernel[(3,)](data, output, args.count, STRIDE=259, BLOCK=512,
                             num_warps=4)
    output.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
