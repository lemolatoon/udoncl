"""Build nearest-neighbor Resize fixtures with exact coordinate attributes."""

from pathlib import Path
import sys

import onnx
from onnx import TensorProto, helper


def make_resize(
    shape, scales=None, *, sizes=None, coordinate="asymmetric", rounding="floor", opset=17
):
    if sizes is None:
        initializer = helper.make_tensor("scales", TensorProto.FLOAT, [len(shape)], scales)
        inputs = ["x", "", "scales"]
        output_shape = [int(extent * scale) for extent, scale in zip(shape, scales, strict=True)]
    else:
        initializer = helper.make_tensor("sizes", TensorProto.INT64, [len(shape)], sizes)
        inputs = ["x", "", "", "sizes"]
        output_shape = sizes
    node = helper.make_node(
        "Resize",
        inputs,
        ["y"],
        mode="nearest",
        coordinate_transformation_mode=coordinate,
        nearest_mode=rounding,
    )
    graph = helper.make_graph(
        [node],
        "nearest",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        [initializer],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)


if __name__ == "__main__":
    destination, variant = Path(sys.argv[1]), sys.argv[2]
    match variant:
        case "asymmetric_floor":
            model = make_resize((1, 3, 5, 4), (1, 1, 2, 2))
        case "opset19":
            model = make_resize((2, 3, 5, 4), (1, 1, 2, 2), opset=19)
        case "half_pixel":
            model = make_resize(
                (1, 2, 4, 6), (1, 1, 2, 2), coordinate="half_pixel", rounding="round_prefer_floor"
            )
        case "pytorch_half_pixel":
            model = make_resize(
                (1, 2, 3, 3),
                (1, 1, 3, 3),
                coordinate="pytorch_half_pixel",
                rounding="round_prefer_ceil",
            )
        case "downsample_asymmetric":
            model = make_resize((1, 2, 8, 6), (1, 1, 0.5, 1))
        case "downsample_offset":
            model = make_resize(
                (1, 2, 8, 6), (1, 1, 0.5, 0.5), coordinate="half_pixel", rounding="round_prefer_ceil"
            )
        case "sizes":
            model = make_resize((1, 2, 3, 5), sizes=(1, 2, 6, 10))
        case "largest_buffer":
            model = make_resize((1, 256, 256, 256), (1, 1, 2, 2))
        case _:
            raise ValueError(f"Unknown Resize fixture {variant}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
