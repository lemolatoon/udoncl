"""Run a large SD model (UNet, VAE or CLIP) natively on the GPU against a
reference.

usage: python examples/sd/run_native.py MODEL.onnx --build-dir BUILD
           --output OUTDIR --reference WANT.npy [--input NAME=FILE.npy ...]
           [--atol TOLERANCE] [--timeout-hours 8]

The model goes through the ONNX Host pipeline with the tools of BUILD
(tests/boundary/onnx_native_harness.py) and runs once on the native
fragment renderer. A full-width model at its real size does not finish on
the WARP software device, so this runner always takes the hardware D3D11
adapter: UDONCL_NATIVE_D3D11_DEVICE is set to "hardware", or kept when it
names an adapter as "hardware:NAME". WARP or any other value is refused
before anything is compiled, and when no hardware adapter exists the run
fails with the renderer's error instead of falling back to WARP. Every
other native run (CTest, the validation service, CI) keeps WARP.

Each graph input is bound in order from --input NAME=FILE.npy (float32 or
int64 arrays); the first graph output is compared with --reference. It
prints the device, the maximum and mean absolute error, max |reference| and
the seconds taken, and exits non-zero when the output is not finite or,
with --atol, when an error exceeds it. It needs NumPy and the onnx package.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/boundary"))

from onnx_native_harness import Harness, Session, hardware_device  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--input", action="append", default=[], metavar="NAME=FILE.npy")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--timeout-hours", type=float, default=8.0)
    args = parser.parse_args()
    try:
        device = hardware_device()
    except RuntimeError as error:
        parser.exit(2, f"run_native.py: {error}\n")

    import numpy as np
    import onnx
    import onnx_op_cases as cases

    feeds = {}
    for item in args.input:
        name, _, path = item.partition("=")
        if not path:
            parser.error(f"--input {item!r} is not NAME=FILE.npy")
        feeds[name] = np.load(path)
    model = onnx.load(str(args.model), load_external_data=False)
    missing = [item.name for item in model.graph.input if item.name not in feeds]
    if missing:
        parser.error(f"no --input for {', '.join(missing)}")
    want = np.load(args.reference)
    build = args.build_dir
    suffix = ".exe" if sys.platform == "win32" else ""
    args.output.mkdir(parents=True, exist_ok=True)
    harness = Harness(
        build / f"tools/vrccl/udonclc{suffix}",
        build / f"tools/vrc-opt/udoncl-opt{suffix}",
        build / f"tools/onnx-frontend/udoncl-onnx-frontend{suffix}",
        build / f"tests/onnx-host-trace{suffix}",
        args.output,
        device=device,
    )
    run = harness.run
    seconds = args.timeout_hours * 3600
    harness.run = lambda command, timeout=seconds, **kwargs: run(command, timeout=timeout, **kwargs)
    start = time.time()
    host, kernels, _ = harness.compile_library(args.model, "model", [])
    print("compiled", round(time.time() - start, 1), "s", flush=True)
    session = Session(harness, "model", host, kernels)
    for index, item in enumerate(model.graph.input):
        words = cases.words_of(feeds[item.name])
        assert session.bind(0, index, session.buffer(len(words), words)) == 0, item.name
    pointer = session.buffer(want.size)
    assert session.bind(1, 0, pointer) == 0
    assert session.run() == 0
    saved = session.save(pointer, want.size, "output0")
    session.execute()
    got = np.frombuffer(saved.read_bytes(), np.float32).reshape(want.shape)
    error = np.abs(got - want)
    finite = bool(np.isfinite(got).all())
    worst = float(np.nanmax(error))
    print(
        "device", device, "finite", finite, "max abs err", worst, "mean err", float(np.nanmean(error)),
        "max |want|", float(np.abs(want).max()), "seconds", round(time.time() - start, 1),
    )
    if not finite or (args.atol is not None and worst > args.atol):
        sys.exit(1)


if __name__ == "__main__":
    main()
