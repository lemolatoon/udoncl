"""ONNX Runtime oracle of the examples/sd UNet step.

usage: sd_unet_oracle.py MODEL.onnx INPUTS_PREFIX OUTPUT

MODEL.onnx is the UNet graph a configured examples/sd tree generates
(sd_unet.onnx) and INPUTS_PREFIX the raw fixed inputs it writes beside it
(sd_unet_inputs.{sample,timestep,context}.bin, from
examples/sd/generate_unet_onnx.py), so the oracle computes what the
artifact's Host computes. OUTPUT receives the sidecar of
scripts/write_onnx_oracle.py: the three inputs and the predicted noise.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from write_onnx_oracle import write_float32_oracle  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=str)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    import onnxruntime as ort

    # The graph as written: ONNX Runtime's default optimizations may fuse a
    # weight-only DequantizeLinear and MatMul into a kernel of lower
    # precision (MatMulNBits), which is not the model's arithmetic.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    names = [item.name for item in session.get_inputs()]
    if names != ["sample", "timestep", "encoder_hidden_states"]:
        parser.error(f"{args.model} is not the examples/sd UNet graph: {names}")
    shapes = {item.name: item.shape for item in session.get_inputs()}
    files = {"sample": "sample", "timestep": "timestep", "encoder_hidden_states": "context"}
    feeds = {}
    for name in names:
        values = np.fromfile(f"{args.inputs}.{files[name]}.bin", dtype="<f4")
        if values.size != int(np.prod(shapes[name])):
            parser.error(f"{args.inputs}.{files[name]}.bin holds {values.size} words, not {shapes[name]}")
        feeds[name] = values.reshape(shapes[name])
    (noise,) = session.run(None, feeds)
    write_float32_oracle(
        args.output,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        inputs=feeds,
        outputs=[("out", np.asarray(noise, dtype=np.float32))],
    )
    print(f"sd_unet_oracle out={list(noise.shape)} range=[{noise.min():.4f}, {noise.max():.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
