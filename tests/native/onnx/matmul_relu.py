"""Write the ONNX MatMul and Relu fixture for the Native Device test."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def matmul_relu(x: FLOAT[2, 3], weights: FLOAT[3, 2]) -> FLOAT[2, 2]:
    return op.Relu(op.MatMul(x, weights))


if __name__ == "__main__":
    model = matmul_relu.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
