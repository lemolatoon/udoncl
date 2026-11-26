"""The pinned LFM2 chat oracle of the real-model Unity gate.

usage: lfm2_chat_oracle_check.py ROOT OUTPUT

Runs tests/boundary/lfm2_chat_oracle.py with the two user messages that
scripts/tinyllama_gates.py pins for the lfm2-chat target and checks its
result against independent references:

* the first prompt is the chat template's tokens of tests/boundary/
  lfm2_real_onnx.py (BOS, the user turn of "こんにちは", the generation
  prompt), and its reply starts with that test's ORT greedy reply, which the
  native compiled model matches;
* both replies end with <|im_end|> within the reply limit of 32 tokens, and
  the second turn continues after the first reply's <|im_end|>;
* the replies are the pinned tokens and text below, so a change of the
  oracle (tokenizer, template, ORT) shows up here rather than as a Unity
  gate failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
if output.exists():
    shutil.rmtree(output)

USER = "こんにちは"
NEXT_USER = "日本の首都はどこですか？"
# tests/boundary/lfm2_real_onnx.py
PROMPT = [1, 6, 6423, 708, 55217, 1262, 3939, 1425, 7, 708, 6, 64015, 708]
REFERENCE = [55217, 1262, 3939, 1425, 8668, 5710, 30480, 27269, 12080, 2513, 4778,
             19854, 1190, 14836, 1687, 10391]
EOS = 7
FIRST = REFERENCE + [EOS]
FIRST_TEXT = "こんにちは！今日はどのようにお手伝いできますか？"
SECOND = [55194, 14638, 6790, 1425, 20374, 2551, 1147, EOS]
SECOND_TEXT = "日本の首都は東京です。"

subprocess.run(
    [sys.executable, root / "tests/boundary/lfm2_chat_oracle.py", root, output,
     "--user", USER, "--next-user", NEXT_USER, "--capacity", "32768"],
    check=True, timeout=1800,
)
oracle = json.loads((output / "chat-oracle.json").read_text(encoding="utf-8"))
assert oracle["schema"] == "udoncl.lfm2-chat-oracle.v1", oracle["schema"]
assert oracle["system_text"] == "" and oracle["max_new_tokens"] == 32
assert oracle["prompt_tokens"] == PROMPT, oracle["prompt_tokens"]
assert oracle["generated_tokens"][: len(REFERENCE)] == REFERENCE, oracle["generated_tokens"]
assert oracle["generated_tokens"] == FIRST, oracle["generated_tokens"]
assert oracle["generated_text"] == FIRST_TEXT, oracle["generated_text"]
assert oracle["stopped_at_eos"]
(turn,) = oracle["turns"]
assert turn["user_text"] == NEXT_USER
# The first reply ended with <|im_end|>: only that token closes it.
assert turn["closing_tokens"] == [EOS], turn["closing_tokens"]
assert turn["context_tokens"] == len(PROMPT) + len(FIRST) - 1
assert turn["generated_tokens"] == SECOND, turn["generated_tokens"]
assert turn["generated_text"] == SECOND_TEXT, turn["generated_text"]
assert turn["stopped_at_eos"]
for reply in (oracle, turn):
    assert reply["min_greedy_margin"] > 0.5, reply["greedy_margins"]
print(
    f"lfm2_chat_oracle_check=passed first={len(FIRST)} second={len(SECOND)} "
    f"min_margin={min(oracle['min_greedy_margin'], turn['min_greedy_margin']):.3f}"
)
