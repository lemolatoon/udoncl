"""Write the rank-four Transpose fixture for Native Device execution."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def transpose(x: FLOAT[2, 6, 5, 7]) -> FLOAT[2, 5, 6, 7]:
    return op.Transpose(x, perm=[0, 2, 1, 3])


if __name__ == "__main__":
    model = transpose.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
