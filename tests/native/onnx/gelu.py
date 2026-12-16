"""Write the exact GELU decomposition used in transformer ONNX exports."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


ROOT_TWO = onnx.helper.make_tensor("root_two", onnx.TensorProto.FLOAT, [], [1.4142135])
ONE = onnx.helper.make_tensor("one", onnx.TensorProto.FLOAT, [], [1.0])
HALF = onnx.helper.make_tensor("half", onnx.TensorProto.FLOAT, [], [0.5])


@script()
def gelu(x: FLOAT[2, 77, 320]) -> FLOAT[2, 77, 320]:
    root_two = op.Constant(value=ROOT_TWO)
    one = op.Constant(value=ONE)
    half = op.Constant(value=HALF)
    return op.Mul(op.Mul(x, op.Add(op.Erf(op.Div(x, root_two)), one)), half)


if __name__ == "__main__":
    model = gelu.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
