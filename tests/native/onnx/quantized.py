"""Author MatMulNBits fixtures with packed weights from native test inputs."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def packed(directory, name, columns, depth, *, has_zero_point):
    blocks = (depth + 31) // 32
    weights = np.fromfile(directory / f"{name}.u8", dtype=np.uint8).reshape(columns, blocks, 16)
    scales = np.fromfile(directory / f"{name}-scales.f32", dtype=np.float32).reshape(columns, blocks)
    tensors = [numpy_helper.from_array(weights, name), numpy_helper.from_array(scales, f"{name}_scales")]
    if has_zero_point:
        zeros = np.fromfile(directory / f"{name}-zeros.u8", dtype=np.uint8).reshape(
            columns, (blocks + 1) // 2
        )
        tensors.append(numpy_helper.from_array(zeros, f"{name}_zeros"))
    return tensors


def model(destination, depth, columns, *, has_zero_point):
    initializers = packed(destination.parent, "weight", columns, depth, has_zero_point=has_zero_point)
    node = helper.make_node(
        "MatMulNBits", ["x"] + [item.name for item in initializers], ["y"],
        domain="com.microsoft", K=depth, N=columns, bits=4, block_size=32,
    )
    graph = helper.make_graph(
        [node],
        "quantized",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, (1, 1, depth))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, (1, 1, columns))],
        initializers,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def gather_normalized(destination):
    vocabulary, hidden = 4096, 2048
    tensors = packed(destination.parent, "embedding", vocabulary, hidden, has_zero_point=True)
    dense_bytes = numpy_helper.to_array(tensors[0]).reshape(vocabulary, hidden // 2)
    tensors[0] = numpy_helper.from_array(dense_bytes, "embedding")
    scale = np.fromfile(destination.parent / "rms.f32", dtype=np.float32).reshape(hidden)
    tensors.append(numpy_helper.from_array(scale, "rms"))
    nodes = [
        helper.make_node(
            "GatherBlockQuantized", ["embedding", "input_ids", "embedding_scales", "embedding_zeros"],
            ["embedded"], domain="com.microsoft", bits=4, block_size=32, gather_axis=0, quantize_axis=1
        ),
        helper.make_node("SimplifiedLayerNormalization", ["embedded", "rms"], ["normed"], epsilon=1e-5),
    ]
    graph = helper.make_graph(
        nodes, "quantized_gather",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, (1, 4))],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, (1, 4, hidden))
         for name in ("embedded", "normed")],
        tensors,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


def tied_embedding(destination):
    vocabulary, hidden = 2048, 128
    tensors = packed(destination.parent, "embedding", vocabulary, hidden, has_zero_point=True)
    head = numpy_helper.to_array(tensors[0])
    table = head.reshape(vocabulary, hidden // 2)
    gamma = np.fromfile(destination.parent / "gamma.f32", dtype=np.float32).reshape(hidden)
    bias = np.fromfile(destination.parent / "bias.f32", dtype=np.float32).reshape(vocabulary)
    initializers = [
        tensors[1], tensors[2],
        numpy_helper.from_array(table, "table"),
        numpy_helper.from_array(head, "head"),
        numpy_helper.from_array(gamma, "gamma"),
        numpy_helper.from_array(gamma.copy(), "gamma_copy"),
        numpy_helper.from_array(bias, "bias"),
    ]
    nodes = [
        helper.make_node(
            "GatherBlockQuantized", ["table", "input_ids", "embedding_scales", "embedding_zeros"],
            ["embedded"], domain="com.microsoft", bits=4, block_size=32, gather_axis=0, quantize_axis=1,
        ),
        helper.make_node("Mul", ["embedded", "gamma"], ["scaled"]),
        helper.make_node("Mul", ["embedded", "gamma_copy"], ["copied"]),
        helper.make_node(
            "MatMulNBits", ["scaled", "head", "embedding_scales", "embedding_zeros"], ["projected"],
            domain="com.microsoft", K=hidden, N=vocabulary, bits=4, block_size=32,
        ),
        helper.make_node("Add", ["projected", "bias"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "tied_embedding",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, (1, 1))],
        [helper.make_tensor_value_info("embedded", TensorProto.FLOAT, (1, 1, hidden)),
         helper.make_tensor_value_info("copied", TensorProto.FLOAT, (1, 1, hidden)),
         helper.make_tensor_value_info("logits", TensorProto.FLOAT, (1, 1, vocabulary))],
        initializers,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


if __name__ == "__main__":
    destination, case = Path(sys.argv[1]), sys.argv[2]
    if case == "odd_zero_point":
        result = model(destination, 96, 40, has_zero_point=True)
    elif case == "partial_weight":
        result = model(destination, 65, 37, has_zero_point=False)
    elif case == "deep_projection":
        result = model(destination, 8192, 64, has_zero_point=False)
    elif case == "wide_projection":
        result = model(destination, 64, 65536, has_zero_point=False)
    elif case == "full_packed_projection":
        result = model(destination, 2048, 65536, has_zero_point=True)
    elif case == "gather_normalized":
        result = gather_normalized(destination)
    elif case == "tied_embedding":
        result = tied_embedding(destination)
    else:
        raise ValueError(f"Unknown quantized fixture {case}")
    if case != "gather_normalized":
        onnx.checker.check_model(result, full_check=True)
    onnx.save(result, destination)
