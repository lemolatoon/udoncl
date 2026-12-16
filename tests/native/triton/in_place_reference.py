"""Evaluate the real Triton increment twice and preserve the last four words."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "triton"))
from in_place_kernel import increment


if __name__ == "__main__":
    values = torch.from_file(sys.argv[1], size=20, dtype=torch.float32).clone()
    for _ in range(2):
        increment[(1,)](values, 16)
    values.numpy().tofile(sys.argv[2])
