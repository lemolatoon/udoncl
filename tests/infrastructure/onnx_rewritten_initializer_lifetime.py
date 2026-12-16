"""Exercise lifetime of initializer storage rewritten by the real ONNX frontend."""

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/native/onnx"))
from dequantize import make_dequantize


def main():
    frontend = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="compile-", dir=output))
    model_path = run / "blocked-weight.onnx"
    weights = (np.arange(128 * 16, dtype=np.int32) % 16 - 8).reshape(128, 16)
    scales = np.full((4, 16), 0.015, dtype=np.float32)
    model = make_dequantize(
        (4, 128), (4, 16), weights, scales, None, TensorProto.INT4,
        axis=0, block_size=32, opset=21, consumer="MatMul",
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, model_path)
    expected_weights = bytes(
        (int(low) & 0xF) | ((int(high) & 0xF) << 4)
        for low, high in weights.reshape(-1, 2)
    )

    for attempt in range(12):
        result = run / f"host-{attempt}.mlir"
        static_data = run / f"static-{attempt}"
        subprocess.run(
            [
                sys.executable,
                ROOT / "scripts/compile_onnx_mlir.py",
                model_path,
                "-o",
                result,
                "--frontend",
                frontend,
                "--lower-to-host",
                "--static-data-directory",
                static_data,
            ],
            check=True,
        )
        payloads = [file.read_bytes() for file in static_data.glob("*.bytes")]
        if expected_weights not in payloads:
            raise RuntimeError(f"Compile {attempt} did not retain the packed initializer in {static_data}")
    print(f"Verified rewritten packed initializer in 12 independent frontend processes under {run}")


if __name__ == "__main__":
    main()
