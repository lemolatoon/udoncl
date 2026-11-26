"""Greedy chat-templated LFM2 oracle: text -> tokens -> ORT -> text.

usage: lfm2_chat_oracle.py ROOT OUTPUT [--user TEXT] [--next-user TEXT ...]
                           [--capacity N] [--max-new-tokens N]

What examples/lfm2-chat does, computed with ONNX Runtime from the pinned
LFM2.5-1.2B-JP q4 model and tokenizer (scripts/fetch_lfm2_onnx.py,
scripts/fetch_lfm2_tokenizer.py, both offline):

* The first message is the pinned chat template rendered with one user
  message and the generation prompt, no system prompt; the template renders
  BOS itself, so its text is tokenized without special tokens.
* Every run computes one position t from input_ids, position_ids = t and an
  all-ones attention mask of t + 1 positions on the past of every position
  before it, and the conv states of the previous run.
* The next token is the ArgMax of the first 64400 logits (the tokenizer's
  token IDs of the 65536-wide logits), the lowest ID on ties. A reply stops
  at <|im_end|> or at the limit: --max-new-tokens or what the capacity still
  holds (capacity + 1 - position).
* A later user message (--next-user, repeatable) continues the conversation
  as the Host does: the reply's last token, which no run computed, runs
  first, followed by <|im_end|> when the reply was cut off, then the
  template text after the <|im_end|> that ends a reply through the next
  generation prompt, tokenized without special tokens.

Every run also goes through the same graph with every MatMulNBits at
accuracy_level 0 (float activations, as UdonCL computes it); the shipped
graph's accuracy_level 4 quantizes the activations to int8. Both must
select the same token at every position, so a pinned token never depends
on that difference. The output is chat-oracle.json with the fields of
tests/boundary/tinyllama_chat_oracle.py: the top-level fields describe the
first turn, ``turns`` the later ones; the decoded reply skips special
tokens.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

# Token IDs of the tokenizer; the model's logits are 65536 wide.
TOKENS = 64400
BOS, EOS = 1, 7
CONV_SHAPE = (1, 2048, 3)
KV_SHAPE = (1, 8, 0, 64)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def utf16_units(text: str) -> list[int]:
    encoded = text.encode("utf-16-le")
    return [
        int.from_bytes(encoded[index : index + 2], "little")
        for index in range(0, len(encoded), 2)
    ]


class Model:
    """One ONNX Runtime session and its conversation state."""

    def __init__(self, model):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        self.session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.outputs = [item.name for item in self.session.get_outputs()]
        self.state = {}
        for item in self.session.get_inputs():
            if item.name.startswith("past_conv."):
                self.state[item.name] = np.zeros(CONV_SHAPE, np.float32)
            elif item.name.startswith("past_key_values."):
                self.state[item.name] = np.zeros(KV_SHAPE, np.float32)

    def step(self, token: int, position: int) -> np.ndarray:
        feed = dict(self.state)
        feed["input_ids"] = np.array([[token]], np.int64)
        feed["attention_mask"] = np.ones((1, position + 1), np.int64)
        feed["position_ids"] = np.array([[position]], np.int64)
        results = dict(zip(self.outputs, self.session.run(self.outputs, feed)))
        for name in self.state:
            self.state[name] = results[
                name.replace("past_conv.", "present_conv.")
                if name.startswith("past_conv.")
                else name.replace("past_key_values.", "present.")
            ]
        logits = results["logits"][0, -1]
        if not np.isfinite(logits).all():
            raise SystemExit(f"non-finite logits at position {position}")
        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--user", default="こんにちは")
    parser.add_argument(
        "--next-user",
        action="append",
        default=[],
        help="a later user message of the same conversation (repeatable)",
    )
    parser.add_argument("--capacity", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    capacity = args.capacity

    fetch_tokenizer = load("fetch_lfm2_tokenizer", root / "scripts/fetch_lfm2_tokenizer.py")
    fetch_model = load("fetch_lfm2_onnx", root / "scripts/fetch_lfm2_onnx.py")
    bundle = fetch_tokenizer.ensure(fetch_tokenizer.default_cache(), offline=True)
    model_path = fetch_model.ensure(fetch_model.default_cache(), offline=True)
    config = json.loads((bundle / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
    if tokenizer.get_vocab_size() != TOKENS or tokenizer.id_to_token(EOS) != config["eos_token"]:
        raise SystemExit("unexpected LFM2 tokenizer")
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (bundle / "chat_template.jinja").read_text(encoding="utf-8")
    )

    def render(messages: list[dict[str, str]]) -> str:
        return template.render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=config["bos_token"],
            eos_token=config["eos_token"],
        )

    def turn_text(user: str) -> str:
        """The template text after the <|im_end|> that ends a reply, through
        the generation prompt after the next user message."""
        sentinel = "udoncl-reply"
        rendered = render(
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": sentinel},
                {"role": "user", "content": user},
            ]
        )
        tail = rendered[rendered.index(sentinel) + len(sentinel) :]
        if not tail.startswith(config["eos_token"]):
            raise SystemExit("the chat template does not end a reply with EOS")
        return tail[len(config["eos_token"]) :]

    prompt_text = render([{"role": "user", "content": args.user}])
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False).ids
    if prompt_tokens[:1] != [BOS] or prompt_tokens[1:2] == [BOS]:
        raise SystemExit(f"the first message must start with one BOS: {prompt_tokens[:2]}")
    if len(prompt_tokens) + args.max_new_tokens - 1 > capacity:
        raise SystemExit(
            f"prompt of {len(prompt_tokens)} tokens plus {args.max_new_tokens} "
            f"new tokens exceeds capacity {capacity}"
        )

    shipped = Model(str(model_path))
    graph = onnx.load(str(model_path))
    for node in graph.graph.node:
        if node.op_type == "MatMulNBits":
            for attribute in node.attribute:
                if attribute.name == "accuracy_level":
                    attribute.i = 0
    floating = Model(graph.SerializeToString())
    del graph

    position = 0

    def step(token: int) -> tuple[np.ndarray, np.ndarray]:
        nonlocal position
        if position >= capacity:
            raise SystemExit(f"position {position} reaches capacity {capacity}")
        result = shipped.step(token, position), floating.step(token, position)
        position += 1
        return result

    def select(logits: tuple[np.ndarray, np.ndarray]) -> tuple[int, float]:
        # Lowest ID wins exact ties, as the Host's ArgMax kernel.
        tokens = [int(np.argmax(item[:TOKENS])) for item in logits]
        if tokens[0] != tokens[1]:
            raise SystemExit(
                f"accuracy_level 4 and float activations select different tokens "
                f"{tokens} at position {position}; pin another prompt"
            )
        best = logits[1][:TOKENS]
        return tokens[0], float(best[tokens[0]] - np.max(np.delete(best, tokens[0])))

    def feed(tokens: list[int]):
        for token in tokens:
            logits = step(token)
        return logits

    def generate(logits, limit: int) -> dict:
        generated: list[int] = []
        margins: list[float] = []
        while True:
            token, margin = select(logits)
            generated.append(token)
            margins.append(margin)
            if token == EOS or len(generated) == limit:
                break
            logits = step(token)
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "generated_tokens": generated,
            "stopped_at_eos": generated[-1] == EOS,
            "generated_text": text,
            "generated_text_utf16": utf16_units(text),
            "min_greedy_margin": min(margins),
            "greedy_margins": margins,
        }

    started = time.perf_counter()
    first = generate(feed(prompt_tokens), args.max_new_tokens)
    previous = first["generated_tokens"]
    turns = []
    for user in args.next_user:
        last = previous[-1]
        closing = [last] + ([EOS] if last != EOS else [])
        text = turn_text(user)
        appended = tokenizer.encode(text, add_special_tokens=False).ids
        if not appended or appended[0] == BOS:
            raise SystemExit("a turn must be non-empty and must not start with BOS")
        if position + len(closing) + len(appended) > capacity:
            raise SystemExit(
                f"turn {user!r} needs {position + len(closing) + len(appended)} "
                f"positions, more than capacity {capacity}"
            )
        context = position
        logits = feed(closing + appended)
        limit = min(args.max_new_tokens, capacity + 1 - position)
        reply = generate(logits, limit)
        turns.append(
            {
                "user_text": user,
                "turn_text": text,
                "max_new_tokens": limit,
                "closing_tokens": closing,
                "turn_tokens": appended,
                "prompt_tokens": closing + appended,
                "context_tokens": context,
                **reply,
            }
        )
        previous = reply["generated_tokens"]
    elapsed = time.perf_counter() - started

    result = {
        "schema": "udoncl.lfm2-chat-oracle.v1",
        "model_sha256": fetch_model.MODEL_SHA256,
        "tokenizer_bundle": bundle.name,
        "onnxruntime": ort.__version__,
        "capacity": capacity,
        "max_new_tokens": args.max_new_tokens,
        "system_text": "",
        "user_text": args.user,
        "prompt_text": prompt_text,
        "prompt_tokens": prompt_tokens,
        **first,
        "turns": turns,
        "seconds": elapsed,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "chat-oracle.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"lfm2_chat_oracle prompt={len(prompt_tokens)} "
        f"generated={len(first['generated_tokens'])} eos={first['stopped_at_eos']} "
        f"min_margin={first['min_greedy_margin']:.4f} tokens={first['generated_tokens']}"
    )
    for index, turn in enumerate(turns, 2):
        print(
            f"lfm2_chat_oracle turn={index} prompt={len(turn['prompt_tokens'])} "
            f"context={turn['context_tokens']} max_new_tokens={turn['max_new_tokens']} "
            f"generated={len(turn['generated_tokens'])} eos={turn['stopped_at_eos']} "
            f"min_margin={turn['min_greedy_margin']:.4f} tokens={turn['generated_tokens']}"
        )


if __name__ == "__main__":
    main()
