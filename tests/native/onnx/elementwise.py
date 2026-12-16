"""Author elementwise graphs that cover broadcasting, roots and powers."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import numpy_helper
from onnxscript import FLOAT, opset17 as op, script


@script()
def sub_broadcast(a: FLOAT[1, 77, 64], b: FLOAT[1, 77, 1]) -> FLOAT[1, 77, 64]:
    return op.Sub(a, b)


@script()
def sub_constant(a: FLOAT[4, 20000], b: FLOAT[20000]) -> FLOAT[4, 20000]:
    return op.Sub(a, b)


@script()
def sqrt_values(x: FLOAT[4102]) -> FLOAT[4102]:
    return op.Sqrt(x)


EPS = onnx.helper.make_tensor("eps", onnx.TensorProto.FLOAT, [], [1e-5])


@script()
def sqrt_of_variance(x: FLOAT[1, 77, 1]) -> FLOAT[1, 77, 1]:
    return op.Sqrt(op.Add(x, op.Constant(value=EPS)))


@script()
def pow_constant(x: FLOAT[3, 1000], e: FLOAT[()]) -> FLOAT[3, 1000]:
    return op.Pow(x, e)


@script()
def pow_integer_exponents(x: FLOAT[64, 16], e: FLOAT[16]) -> FLOAT[64, 16]:
    return op.Pow(x, e)


@script()
def pow_fractional_exponents(x: FLOAT[64, 16], e: FLOAT[64, 1]) -> FLOAT[64, 16]:
    return op.Pow(x, e)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    name = sys.argv[2]
    models = {
        "sub_broadcast": sub_broadcast,
        "sub_constant": sub_constant,
        "sqrt_values": sqrt_values,
        "sqrt_of_variance": sqrt_of_variance,
        "pow_constant": pow_constant,
        "pow_integer_exponents": pow_integer_exponents,
        "pow_fractional_exponents": pow_fractional_exponents,
    }
    model = models[name].to_model_proto()
    if name in ("sub_constant", "pow_constant"):
        values = np.fromfile(path.parent / "initializer.f32", dtype=np.float32)
        constant_name = model.graph.input[1].name
        shape = (20000,) if name == "sub_constant" else ()
        model.graph.initializer.append(
            numpy_helper.from_array(values.reshape(shape), constant_name)
        )
        del model.graph.input[1]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
