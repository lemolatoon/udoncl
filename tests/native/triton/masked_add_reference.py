"""Run masked_add in the Triton interpreter against the C++ test inputs."""

import argparse
import os
from pathlib import Path

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("Run this reference with TRITON_INTERPRET=1")

import numpy as np
import torch

from masked_add import masked_add


def load(path):
    return torch.from_numpy(np.fromfile(path, dtype=np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", type=Path, required=True)
    parser.add_argument("--y", type=Path, required=True)
    parser.add_argument("--initial-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    args = parser.parse_args()

    x, y, output = (load(path) for path in (args.x, args.y, args.initial_output))
    if not 0 < args.count <= min(x.numel(), y.numel(), output.numel()):
        parser.error("count must fit in all three buffers")
    if args.block_size < 1 or output.numel() % args.block_size:
        parser.error("block size must be positive and divide the output capacity")
    masked_add[(output.numel() // args.block_size,)](
        x, y, output, args.count, BLOCK_SIZE=args.block_size, num_warps=4
    )
    output.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
