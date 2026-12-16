"""Write a batched ONNX MatMul whose right operand is broadcast."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def batched_matmul(x: FLOAT[2, 3, 5], weights: FLOAT[1, 5, 4]) -> FLOAT[2, 3, 4]:
    return op.MatMul(x, weights)


if __name__ == "__main__":
    model = batched_matmul.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
