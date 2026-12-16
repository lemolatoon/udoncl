"""Run the mixed-type gather with the upstream Triton CPU interpreter."""

import argparse
import os
from pathlib import Path

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("Run this reference with TRITON_INTERPRET=1")

import numpy as np
import torch

from indirect_gather import guarded_indirect_gather


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("indices", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = torch.from_numpy(np.fromfile(args.data, dtype=np.float32))
    indices = torch.from_numpy(np.fromfile(args.indices, dtype=np.int32))
    if data.numel() != 16 or indices.numel() != 32:
        parser.error("expected 16 values and 32 indices")
    output = torch.empty(32, dtype=torch.float32)
    guarded_indirect_gather[(2,)](data, indices, output, BLOCK=16, num_warps=4)
    output.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
