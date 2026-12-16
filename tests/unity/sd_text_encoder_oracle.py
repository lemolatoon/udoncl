"""ONNX Runtime oracle of the examples/sd text encoder.

usage: sd_text_encoder_oracle.py MODEL.onnx PROMPTS.json TOKENIZER_DIR OUTPUT

MODEL.onnx is the text encoder graph a configured examples/sd tree
generates (sd_text_encoder.onnx) and PROMPTS.json the batch's prompts it
writes beside it (examples/sd/generate_text_encoder_onnx.py
--prompt-json). Each prompt is tokenized as diffusers does for SD 1.5,
with Hugging Face tokenizers on TOKENIZER_DIR (tokenizer.json and
tokenizer_config.json; scripts/fetch_clip_tokenizer.py): truncated and
padded with the pad token to model_max_length. OUTPUT receives the sidecar
of scripts/write_onnx_oracle.py: input_ids (int64 [batch, 77], which the
Host's tokenizer must reproduce) and last_hidden_state, computed by ONNX
Runtime on the graph as written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from write_onnx_oracle import write_float32_oracle  # noqa: E402


def token_ids(tokenizer_directory: Path, prompts: list[str]) -> np.ndarray:
    """The prompts' token IDs as transformers' CLIPTokenizer(prompt,
    padding="max_length", max_length=model_max_length, truncation=True)."""
    from tokenizers import Tokenizer

    config = json.loads((tokenizer_directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(tokenizer_directory / "tokenizer.json"))
    length = int(config["model_max_length"])
    pad_token = config["pad_token"]
    pad_token = pad_token["content"] if isinstance(pad_token, dict) else pad_token
    pad_id = tokenizer.token_to_id(pad_token)
    if pad_id is None:
        raise ValueError(f"pad token {pad_token!r} is not in the vocabulary")
    tokenizer.enable_truncation(length)
    tokenizer.enable_padding(length=length, pad_id=pad_id, pad_token=pad_token)
    return np.array([encoding.ids for encoding in tokenizer.encode_batch(prompts)], dtype=np.int64)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    import onnxruntime as ort

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))["prompts"]
    # The graph as written: ONNX Runtime's default optimizations may fuse a
    # weight-only DequantizeLinear and MatMul into a kernel of lower
    # precision (MatMulNBits), which is not the model's arithmetic.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if [item.name for item in inputs] != ["input_ids"]:
        parser.error(f"{args.model} is not the examples/sd text encoder graph")
    ids = token_ids(args.tokenizer, prompts)
    if list(ids.shape) != list(inputs[0].shape):
        parser.error(f"{len(prompts)} prompts give token IDs {list(ids.shape)}, the graph takes {inputs[0].shape}")
    (hidden,) = session.run(None, {"input_ids": ids})
    write_float32_oracle(
        args.output,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        inputs={"input_ids": ids},
        outputs=[("last_hidden_state", np.asarray(hidden, dtype=np.float32))],
        metadata={"prompts": prompts},
    )
    print(f"sd_text_encoder_oracle last_hidden_state={list(hidden.shape)} "
          f"range=[{hidden.min():.4f}, {hidden.max():.4f}] tokens={[int((row != row[-1]).sum()) for row in ids]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
