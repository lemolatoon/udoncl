"""Fuse division by a fixed tensor with an elementwise multiplication."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script

DIVISOR = onnx.helper.make_tensor("divisor", onnx.TensorProto.FLOAT, [1], [1.4142135])


@script()
def divide_product(x: FLOAT[4, 300]) -> FLOAT[4, 300]:
    return op.Mul(op.Div(x, op.Constant(value=DIVISOR)), x)


if __name__ == "__main__":
    model = divide_product.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
