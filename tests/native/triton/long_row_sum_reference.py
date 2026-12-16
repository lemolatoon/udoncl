"""Evaluate the original unsplit long-row kernel on Triton's CPU interpreter."""

import argparse

import numpy as np
import torch

from long_row_sum import long_row_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    source = torch.from_numpy(np.fromfile(args.input, dtype="<f4").reshape(3, 8193))
    result = torch.empty((3,), dtype=torch.float32)
    long_row_sum[(3,)](source, result, args.count, 8193, 16384)
    result.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
