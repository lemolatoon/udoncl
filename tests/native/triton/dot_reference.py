"""Evaluate a Triton dot kernel on the upstream CPU interpreter."""

import argparse

import numpy as np
import torch

import dot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--constants", required=True)
    parser.add_argument("--inputs", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--words", type=int, required=True)
    parser.add_argument("--flush-denormals", action="store_true")
    args = parser.parse_args()
    if args.flush_denormals and not torch.set_flush_denormal(True):
        parser.error("CPU denormal flushing is unavailable")
    inputs = [torch.from_numpy(np.fromfile(path, dtype="<f4")) for path in args.inputs]
    result = torch.empty((args.words,), dtype=torch.float32)
    grid = tuple(map(int, args.grid.split(",")))
    constants = tuple(map(int, args.constants.split(",")))
    getattr(dot, args.kernel)[grid](*inputs, result, *constants)
    result.numpy().tofile(args.output)


if __name__ == "__main__":
    main()
