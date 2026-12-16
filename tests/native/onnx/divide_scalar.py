"""Divide a transformer-sized tensor by a scalar initializer."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script

DIVISOR = onnx.helper.make_tensor("divisor", onnx.TensorProto.FLOAT, [], [-1.375])


@script()
def divide(x: FLOAT[2, 1024, 640]) -> FLOAT[2, 1024, 640]:
    return op.Div(x, op.Constant(value=DIVISOR))


if __name__ == "__main__":
    model = divide.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
