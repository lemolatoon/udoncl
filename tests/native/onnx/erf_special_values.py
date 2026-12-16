"""Write the four-value Erf model for saturation and infinity."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def erf(x: FLOAT[4]) -> FLOAT[4]:
    return op.Erf(x)


if __name__ == "__main__":
    model = erf.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
