"""Evaluate the real dual-output Triton kernel on two independent outputs."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "triton"))
from dual_output_kernel import dual_output


if __name__ == "__main__":
    source = torch.from_file(sys.argv[1], size=16, dtype=torch.float32)
    plus = torch.empty_like(source)
    twice = torch.empty_like(source)
    dual_output[(1,)](source, plus, twice, 16)
    torch.stack((plus, twice)).numpy().tofile(sys.argv[2])
