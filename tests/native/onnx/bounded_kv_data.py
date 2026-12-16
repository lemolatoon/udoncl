"""Prepare original bounded-KV graph inputs and an independent CPU oracle."""

from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "boundary"))
from onnx_bounded_kv_fixture import HEADS, HEAD_DIM, KV_HEADS, build_model, oracle


BOUND = 8
PITCH = BOUND + 1
POISON = np.uint32(0x7FC00001)
UNDEFINED = np.uint32(0xFFFFFFFF)
SHAPE = (1, KV_HEADS, PITCH, HEAD_DIM)
CACHE_WORDS = int(np.prod(SHAPE))


def float_words(values):
    return np.asarray(values, dtype="<f4").ravel().view("<u4")


def pitched(values, length, pitch, sentinel):
    result = np.full(CACHE_WORDS, sentinel, dtype="<u4")
    heads = result[: KV_HEADS * pitch * HEAD_DIM].reshape(KV_HEADS, pitch, HEAD_DIM)
    heads[:, :length] = float_words(values).reshape(KV_HEADS, length, HEAD_DIM)
    return result


def prepare(output):
    model = output / "bounded-kv.onnx"
    model.write_bytes(build_model())
    cases = oracle(model, [0, 1, 5, BOUND])["cases"]
    inputs, expected = [], []

    def record(mode, past, past_pitch, present_pitch, feeds, result, held=None):
        mask = np.full((PITCH, 2), POISON, dtype="<u4")
        mask[: PITCH if mode == 1 else past + 1] = [1, 0]
        inputs.append(np.concatenate((
            np.array([mode, past, past_pitch, present_pitch], dtype="<u4"),
            *(float_words(feeds[name]) for name in ("query", "key", "value")),
            mask.ravel(),
            *(pitched(feeds[name], past, past_pitch, POISON)
              for name in ("past_key", "past_value")),
        )))
        present = (
            [held[name].reshape(-1).copy() for name in ("key", "value")]
            if held is not None else
            [pitched(result[name], past + 1, present_pitch, UNDEFINED)
             for name in ("present_key", "present_value")]
        )
        expected.append(np.concatenate((float_words(result["attention"]), *present)))

    for case in cases:
        past = case["past"]
        for past_pitch, present_pitch in ((past, past + 1), (PITCH, PITCH)):
            record(0, past, past_pitch, present_pitch, case["inputs"], case["outputs"])

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    reference = ort.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"])
    names = [item.name for item in reference.get_outputs()]
    generator = np.random.default_rng(0x1A7E)
    held = {name: np.full(SHAPE, POISON, dtype="<u4") for name in ("key", "value")}
    for past in [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7, 8]:
        feeds = {
            name: generator.uniform(-1, 1, (1, heads, 1, HEAD_DIM)).astype(np.float32)
            for name, heads in (("query", HEADS), ("key", KV_HEADS), ("value", KV_HEADS))
        }
        feeds["attention_mask"] = np.ones((1, past + 1), dtype=np.int64)
        for name in ("key", "value"):
            feeds["past_" + name] = held[name][:, :, :past].view("<f4").copy()
        result = dict(zip(names, reference.run(names, feeds)))
        for name in ("key", "value"):
            held[name][:, :, past] = feeds[name][:, :, 0].view("<u4")
        record(1, past, PITCH, PITCH, feeds, result, held)

    case = cases[-1]
    record(2, BOUND, BOUND, PITCH, case["inputs"], case["outputs"])
    np.concatenate(inputs).tofile(output / "bounded-kv-input.bin")
    np.concatenate(expected).tofile(output / "bounded-kv-reference.bin")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
