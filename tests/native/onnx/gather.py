"""Gather signed runtime ids from a table supplied by the C++ fixture."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import numpy_helper
from onnxscript import FLOAT, INT32, INT64, opset17 as op, script

ZERO = onnx.helper.make_tensor("zero", onnx.TensorProto.FLOAT, [1], [0.0])


@script()
def gather_i64(table: FLOAT[4096, 96], ids: INT64[3, 100]) -> FLOAT[3, 100, 96]:
    return op.Add(op.Gather(table, ids, axis=0), op.Constant(value=ZERO))


@script()
def gather_i32(table: FLOAT[500, 64], ids: INT32[2, 2, 77]) -> FLOAT[2, 2, 77, 64]:
    return op.Add(op.Gather(table, ids, axis=0), op.Constant(value=ZERO))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2] == "int64":
        model = gather_i64.to_model_proto()
        shape = (4096, 96)
    elif sys.argv[2] == "int32":
        model = gather_i32.to_model_proto()
        shape = (500, 64)
    else:
        raise SystemExit("Expected int64 or int32 ids")
    table = np.fromfile(path.parent / "table.f32", dtype=np.float32).reshape(shape)
    model.graph.initializer.append(numpy_helper.from_array(table, "table"))
    del model.graph.input[0]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
