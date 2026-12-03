"""ONNX Runtime oracle of the examples/sd VAE decoder.

usage: sd_vae_oracle.py MODEL.onnx LATENT.bin OUTPUT

MODEL.onnx and LATENT.bin are the decoder graph and the raw fixed latent a
configured examples/sd tree generates (sd_vae_decoder.onnx and
sd_latent.bin, written by examples/sd/generate_vae_onnx.py), so the oracle
decodes exactly what the artifact's Host decodes. OUTPUT receives the
sidecar of scripts/write_onnx_oracle.py: the input latent and the output
sample (1 x 3 x 8 side x 8 side) computed by ONNX Runtime on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from write_onnx_oracle import write_float32_oracle  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("latent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    import onnxruntime as ort

    # The graph as written: ONNX Runtime's default optimizations may fuse a
    # weight-only DequantizeLinear and MatMul into a kernel of lower
    # precision (MatMulNBits), which is not the model's arithmetic.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    (graph_input,) = session.get_inputs()
    (graph_output,) = session.get_outputs()
    if graph_input.name != "latent" or graph_output.name != "sample":
        parser.error(f"{args.model} is not the examples/sd decoder graph")
    latent = np.fromfile(args.latent, dtype="<f4")
    side = math.isqrt(latent.size // 4)
    shape = [1, 4, side, side]
    if latent.size != 4 * side * side or list(graph_input.shape) != shape:
        parser.error(f"{args.latent} holds {latent.size} words, not the graph's {graph_input.shape}")
    latent = latent.reshape(shape)
    (sample,) = session.run(None, {"latent": latent})
    write_float32_oracle(
        args.output,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        inputs={"latent": latent},
        outputs=[("sample", np.asarray(sample, dtype=np.float32))],
        metadata={"latent_side": side},
    )
    print(f"sd_vae_oracle sample={list(sample.shape)} range=[{sample.min():.4f}, {sample.max():.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
