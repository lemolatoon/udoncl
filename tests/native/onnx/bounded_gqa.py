"""Build a GroupQueryAttention graph with the decoder's symbolic past extent."""

from pathlib import Path
import sys

import onnx
from onnx import TensorProto, helper


def make_model():
    query_heads, kv_heads, head_size = 32, 8, 64
    batch = "batch_size"
    past = "past_sequence_length"
    total = "total_sequence_length"
    nodes = [
        helper.make_node("ReduceSum", ["attention_mask", "one"], ["count"], keepdims=0),
        helper.make_node("Sub", ["count", "one"], ["last"]),
        helper.make_node("Cast", ["last"], ["seqlens_k"], to=TensorProto.INT32),
        helper.make_node("Shape", ["attention_mask"], ["mask_shape"]),
        helper.make_node("Gather", ["mask_shape", "index"], ["extent"], axis=0),
        helper.make_node("Cast", ["extent"], ["total"], to=TensorProto.INT32),
        helper.make_node(
            "GroupQueryAttention",
            ["q", "k", "v", "past_key", "past_value", "seqlens_k", "total", "", ""],
            ["attention", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=query_heads,
            kv_num_heads=kv_heads,
            scale=0.125,
            do_rotary=0,
            local_window_size=-1,
            softcap=0.0,
        ),
    ]
    # Keep the batch symbol on all ports so the frontend records every dimension.
    inputs = [
        helper.make_tensor_value_info("q", TensorProto.FLOAT, [batch, 1, query_heads * head_size]),
        helper.make_tensor_value_info("k", TensorProto.FLOAT, [batch, 1, kv_heads * head_size]),
        helper.make_tensor_value_info("v", TensorProto.FLOAT, [batch, 1, kv_heads * head_size]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [batch, total]),
        helper.make_tensor_value_info("past_key", TensorProto.FLOAT, [batch, kv_heads, past, head_size]),
        helper.make_tensor_value_info("past_value", TensorProto.FLOAT, [batch, kv_heads, past, head_size]),
    ]
    outputs = [
        helper.make_tensor_value_info("attention", TensorProto.FLOAT, [batch, 1, query_heads * head_size]),
        helper.make_tensor_value_info("present_key", TensorProto.FLOAT, [batch, kv_heads, total, head_size]),
        helper.make_tensor_value_info("present_value", TensorProto.FLOAT, [batch, kv_heads, total, head_size]),
    ]
    initializers = [
        helper.make_tensor("one", TensorProto.INT64, [1], [1]),
        helper.make_tensor("index", TensorProto.INT64, [], [1]),
    ]
    return helper.make_model(
        helper.make_graph(nodes, "bounded_grouped_attention", inputs, outputs, initializers),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )


if __name__ == "__main__":
    onnx.save(make_model(), Path(sys.argv[1]))
