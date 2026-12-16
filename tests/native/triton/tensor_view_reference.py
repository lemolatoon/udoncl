"""Run the transposed affine Triton kernel on the CPU interpreter."""

import argparse

import numpy as np
import torch

from tensor_view import transposed_affine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    source = torch.from_numpy(np.fromfile(args.input, dtype="<f4").reshape(4, 8))
    result = torch.empty((8, 4), dtype=torch.float32)
    transposed_affine[(1,)](source, result)
    result.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
