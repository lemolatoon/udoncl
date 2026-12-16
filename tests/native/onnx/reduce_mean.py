"""Author fixed-shape ReduceMean variants from opsets 13 and 18."""

from pathlib import Path
import sys

import onnx
from onnxscript import FLOAT, opset13 as v13, opset18 as v18, script


@script()
def last_axis(x: FLOAT[1, 77, 64]) -> FLOAT[1, 77, 1]:
    return v13.ReduceMean(x, axes=[-1], keepdims=1)


@script()
def middle_axes(x: FLOAT[2, 3, 4, 5]) -> FLOAT[2, 4]:
    return v13.ReduceMean(x, axes=[1, 3], keepdims=0)


@script()
def every_axis(x: FLOAT[3, 5, 7]) -> FLOAT[1, 1, 1]:
    return v13.ReduceMean(x, keepdims=1)


@script()
def long_rows(x: FLOAT[8, 4096]) -> FLOAT[8, 1]:
    return v13.ReduceMean(x, axes=[1], keepdims=1)


AXES = onnx.helper.make_tensor("axes", onnx.TensorProto.INT64, [2], [0, -2])
EMPTY_AXES = onnx.helper.make_tensor("empty_axes", onnx.TensorProto.INT64, [0], [])
TWO = onnx.helper.make_tensor("two", onnx.TensorProto.FLOAT, [1], [2.0])


@script()
def axes_input(x: FLOAT[4, 6, 5]) -> FLOAT[5]:
    average = v18.ReduceMean(x, v18.Constant(value=AXES), keepdims=0)
    return v18.Mul(average, v18.Constant(value=TWO))


@script()
def v18_every_axis(x: FLOAT[4, 6, 5]) -> FLOAT[1, 1, 1]:
    average = v18.ReduceMean(x, keepdims=1)
    return v18.Mul(average, v18.Constant(value=TWO))


@script()
def noop_with_empty_axes(x: FLOAT[4, 6, 5]) -> FLOAT[4, 6, 5]:
    average = v18.ReduceMean(x, v18.Constant(value=EMPTY_AXES), keepdims=1,
                            noop_with_empty_axes=1)
    return v18.Mul(average, v18.Constant(value=TWO))


if __name__ == "__main__":
    models = {
        "last_axis": last_axis,
        "middle_axes": middle_axes,
        "every_axis": every_axis,
        "long_rows": long_rows,
        "axes_input": axes_input,
        "v18_every_axis": v18_every_axis,
        "noop_with_empty_axes": noop_with_empty_axes,
    }
    model = models[sys.argv[2]].to_model_proto()
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(sys.argv[1]))
