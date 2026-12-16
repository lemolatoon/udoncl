"""Write Erf over a shape spanning several Device rows."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset17 as op, script


@script()
def erf(x: FLOAT[4, 4096]) -> FLOAT[4, 4096]:
    return op.Erf(x)


if __name__ == "__main__":
    model = erf.to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
