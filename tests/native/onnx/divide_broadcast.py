"""Divide by a runtime tensor broadcast along the leading and last axes."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def divide(x: FLOAT[2, 3, 4], d: FLOAT[3, 1]) -> FLOAT[2, 3, 4]:
    return op.Div(x, d)


if __name__ == "__main__":
    model = divide.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
