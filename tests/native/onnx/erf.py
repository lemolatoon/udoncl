"""Write the fixed-shape ONNX Erf fixture for the Native Device test."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def erf(x: FLOAT[160]) -> FLOAT[160]:
    return op.Erf(x)


if __name__ == "__main__":
    model = erf.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
