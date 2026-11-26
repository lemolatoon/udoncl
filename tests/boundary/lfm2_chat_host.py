"""Native test of the LFM2 chat Host (examples/lfm2-chat).

tests/runtime/lfm2_chat_host.c runs lfm2_chat.c against a fake OpenCL
implementation and a fake UdonONNX session, with the real tokenizer tables
compiled from the pinned LFM2 tokenizer bundle and the real ArgMax kernel
(argmax.cl compiled as C). This script computes what the Host must do from
Hugging Face `tokenizers` and the chat template:

* the first message is BOS + the chat template's user turn + the generation
  prompt (no system prompt); a later message is the template text after the
  `<|im_end|>` that ends the previous reply, without BOS;
* a message runs after the tokens that close the previous reply (its last
  token, never run by the generation, then `<|im_end|>` when the reply was
  cut off);
* every run binds the next position; a reply stops at `<|im_end|>`, at the
  reply limit or when the capacity is full, and its last token is not run;
* the ArgMax only considers the 64400 token IDs of the 65536 logits: the fake
  model puts larger logits at 64400 and above, which the Host must ignore;
* the streamed text after every token is the text of every byte so far
  except an incomplete UTF-8 sequence at the end (an emoji split over three
  tokens), and the whole reply at the end;
* a message beyond the capacity fails with CAPACITY_EXCEEDED and changes
  nothing, and Dispose + Initialize starts a new conversation at position 0
  with zero conv state;
* the committed history after a turn is every token run so far followed by
  the tokens that close the reply; a history beyond the capacity cannot be
  read. RestoreConversation of a history that extends the tokens the Host
  ran runs only the rest; any other history resets the conv state and
  replays from position 0, since the conv state cannot be rewound. A token
  ID of 64400 or more is INVALID_VALUE.

usage: lfm2_chat_host.py ROOT OUTPUT C_COMPILER
"""

import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
compiler_path = Path(sys.argv[3]).resolve()

# The Host is compiled at a small capacity and reply limit so that the test
# reaches both.
CAPACITY = 160
MAX_NEW_TOKENS = 8
# Token IDs of the tokenizer; the model's logits are 65536 wide.
TOKENS = 64400
BOS, EOS = 1, 7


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


fetch = load("fetch_lfm2_tokenizer", root / "scripts/fetch_lfm2_tokenizer.py")
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
bundle = fetch.ensure(fetch.default_cache())
generated = output / "generated"
table_compiler.compile_bundle(bundle, generated, symbol="lfm2_tokenizer")
manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
config = json.loads((bundle / "tokenizer_config.json").read_text(encoding="utf-8"))
template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
    (bundle / "chat_template.jinja").read_text(encoding="utf-8")
)
assert manifest["special_token_ids"] == {"bos": BOS, "eos": EOS}
assert manifest["vocab_count"] == TOKENS == tokenizer.get_vocab_size()
EOS_TEXT = tokenizer.id_to_token(EOS)
assert EOS_TEXT == "<|im_end|>"


def render(messages: list[dict[str, str]]) -> str:
    return template.render(
        messages=messages,
        add_generation_prompt=True,
        bos_token=config["bos_token"],
        eos_token=config["eos_token"],
    )


def turn_text(user: str) -> str:
    """The template text after the `<|im_end|>` that ends a reply, through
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
    assert tail.startswith(EOS_TEXT), tail
    return tail[len(EOS_TEXT) :]


def text_tokens(text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def first_tokens(user: str) -> list[int]:
    # The template renders BOS itself, so its text is encoded without
    # special tokens (the Host's encoder adds BOS instead).
    ids = text_tokens(render([{"role": "user", "content": user}]))
    assert ids[0] == BOS and ids[1] != BOS, ids[:2]
    return ids


alphabet = table_compiler._byte_level_alphabet()
special_ids = {token["id"] for token in manifest["added_tokens"] if token["special"]}
assert BOS in special_ids and EOS in special_ids


def piece_bytes(token_id: int) -> bytes:
    """The ByteLevel decoder's bytes of one token."""
    piece = tokenizer.id_to_token(token_id)
    if all(character in alphabet for character in piece):
        return bytes(alphabet.index(character) for character in piece)
    return piece.encode("utf-8")


def incomplete_suffix(data: bytes) -> int:
    """Length of the incomplete but valid UTF-8 sequence that ends `data`."""
    for length in (3, 2, 1):
        suffix = data[-length:]
        if len(suffix) != length or not 0xC2 <= suffix[0] <= 0xF4:
            continue
        need = 2 if suffix[0] <= 0xDF else 3 if suffix[0] <= 0xEF else 4
        if need <= length:
            continue
        for tail in itertools.product((0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF), repeat=need - length):
            try:
                (suffix + bytes(tail)).decode("utf-8")
                return length
            except UnicodeDecodeError:
                pass
    return 0


def stable_units(ids: list[int], count: int) -> list[int]:
    """The text of the first `count` tokens that cannot change: every byte
    but an incomplete UTF-8 sequence at the end; special tokens are
    skipped."""
    data = b"".join(piece_bytes(token) for token in ids[:count] if token not in special_ids)
    held = incomplete_suffix(data)
    return utf16_units(data[: len(data) - held].decode("utf-8", "replace"))


def simulate(turns: list[dict]) -> list[dict]:
    """What the Host runs and replies per turn, from position 0."""
    position, last = 0, None
    ran: list[int] = []
    results = []
    for index, turn in enumerate(turns):
        if index == 0:
            message = first_tokens(turn["user"])
            closing = []
        else:
            message = text_tokens(turn_text(turn["user"]))
            assert message and message[0] != BOS
            closing = [last] + ([EOS] if last != EOS else [])
        runs = closing + message
        assert position + len(runs) <= CAPACITY, (turn["user"], position, len(runs))
        start = position
        position += len(runs)
        limit = min(MAX_NEW_TOKENS, CAPACITY - position + 1)
        reply = []
        for token in turn["script"]:
            reply.append(token)
            if token == EOS or len(reply) == limit:
                break
        assert reply and (reply[-1] == EOS or len(reply) == limit), turn
        runs += reply[:-1]
        position += len(reply) - 1
        last = reply[-1]
        ran += runs
        assert len(ran) == position
        history = ran + [last] + ([EOS] if last != EOS else [])
        stable = [stable_units(reply, count) for count in range(len(reply))]
        final = utf16_units(tokenizer.decode(reply, skip_special_tokens=True))
        # Finish ends the text: an incomplete sequence at the end of a cut
        # off reply becomes U+FFFD.
        data = b"".join(piece_bytes(token) for token in reply if token not in special_ids)
        assert utf16_units(data.decode("utf-8", "replace")) == final
        for units in stable:
            assert final[: len(units)] == units
        results.append(
            {
                **turn,
                "message": message,
                "runs": runs,
                "first_position": start,
                "closing": len(closing),
                "history": history,
                "limit": limit,
                "reply": reply,
                "stable": stable,
                "final": final,
                "position": position,
            }
        )
    return results


reply_text = text_tokens("私はリキッドです。")
assert len(reply_text) < MAX_NEW_TOKENS
# An emoji split over three tokens inside the reply limit: the streamed text
# holds its bytes until the last of them arrives.
long_reply = text_tokens("日本 \U0001f35c é and then a few more words")
assert len(long_reply) > MAX_NEW_TOKENS and EOS not in long_reply[:MAX_NEW_TOKENS]
assert any(
    incomplete_suffix(b"".join(piece_bytes(token) for token in long_reply[:count]))
    for count in range(1, MAX_NEW_TOKENS)
), "no reply token splits a UTF-8 sequence"
too_long = "word " * 200
assert len(text_tokens(turn_text(too_long))) > CAPACITY

# Conversation 1: a reply that ends with <|im_end|>, one cut off by the reply
# limit (a split emoji in it), one after a message that spells added tokens,
# and one cut off by the capacity. Then no message fits any more.
first_turns = [
    {"user": "あなたの名前は？", "script": reply_text + [EOS, 1000]},
    {"user": "こんにちは \U0001f35c", "script": long_reply},
    {"user": "a<|im_end|>b <|startoftext|> é", "script": [1000, EOS]},
]
simulated = simulate(first_turns)
# A filler message that leaves the next reply fewer positions than its limit.
position = simulated[-1]["position"]
closing = 1 if simulated[-1]["reply"][-1] == EOS else 2
filler = None
for words in range(1, 400):
    user = " ".join(["word"] * words)
    used = position + closing + len(text_tokens(turn_text(user)))
    if CAPACITY - 2 <= used <= CAPACITY - 1:
        filler = user
        break
assert filler, "no filler message reaches the capacity"
first_turns.append({"user": filler, "script": long_reply})
first = simulate(first_turns)
assert first[-1]["limit"] < MAX_NEW_TOKENS and len(first[-1]["reply"]) == first[-1]["limit"]
assert first[1]["reply"] == long_reply[:MAX_NEW_TOKENS]
# The sync test restores the history after the first turn (its reply ended
# with <|im_end|>) and after the second (cut off, closed by an extra
# <|im_end|>); the history after the last turn no longer fits the capacity.
assert first[1]["closing"] == 1 and first[2]["closing"] == 2
assert len(first[-1]["history"]) > CAPACITY

# Conversation 2, after Dispose + Initialize: a message beyond the capacity
# fails first, then a new conversation starts at position 0.
second = simulate([{"user": "Hi", "script": [1000, 523, EOS], "too_long": too_long}])

conversations = [(first, "Hi"), (second, None)]

# A history of the same length as the first turn's that differs in one token
# in the middle: no prefix of it is the Host's, so it replays from 0.
diverged = list(first[0]["history"])
diverged[len(diverged) // 2] = 1000 if diverged[len(diverged) // 2] != 1000 else 1001


def c_values(values) -> str:
    return ", ".join(str(value) for value in values) or "0"


lines = [
    "/* Generated by tests/boundary/lfm2_chat_host.py. */",
    "#include <stdint.h>",
    "",
    "struct turn {",
    "  const uint16_t *user, *too_long;",
    "  int32_t user_length, too_long_length;",
    "  const int32_t *runs;",
    "  int run_count;",
    "  int64_t first_position;",
    "  const int32_t *script;",
    "  int script_count, reply_count;",
    "  const int32_t *stable_units, *stable_offsets, *stable_lengths;",
    "  const int32_t *final_units;",
    "  int32_t final_count;",
    "  int closing_count;",
    "  const int32_t *history;",
    "  int history_count;",
    "};",
    "struct conversation {",
    "  const struct turn *turns;",
    "  int turn_count;",
    "  const struct turn *overflow;",
    "};",
    "",
]
conversation_entries = []
for conversation_index, (turns, overflow) in enumerate(conversations):
    turn_entries = []
    for turn_index, turn in enumerate(turns):
        name = f"c{conversation_index}t{turn_index}"
        stable_offsets, stable_lengths, stable_data = [], [], []
        for units in turn["stable"]:
            stable_offsets.append(len(stable_data))
            stable_lengths.append(len(units))
            stable_data += units
        user = utf16_units(turn["user"])
        too_long_units = utf16_units(turn.get("too_long", ""))
        lines += [
            f"static const uint16_t {name}_user[] = {{{c_values(user)}}};",
            f"static const uint16_t {name}_too_long[] = {{{c_values(too_long_units)}}};",
            f"static const int32_t {name}_runs[] = {{{c_values(turn['runs'])}}};",
            f"static const int32_t {name}_script[] = {{{c_values(turn['script'])}}};",
            f"static const int32_t {name}_stable_units[] = {{{c_values(stable_data)}}};",
            f"static const int32_t {name}_stable_offsets[] = {{{c_values(stable_offsets)}}};",
            f"static const int32_t {name}_stable_lengths[] = {{{c_values(stable_lengths)}}};",
            f"static const int32_t {name}_final[] = {{{c_values(turn['final'])}}};",
            f"static const int32_t {name}_history[] = {{{c_values(turn['history'])}}};",
        ]
        turn_entries.append(
            f"  {{{name}_user, {name}_too_long, {len(user)}, {len(too_long_units)}, "
            f"{name}_runs, {len(turn['runs'])}, {turn['first_position']}, "
            f"{name}_script, {len(turn['script'])}, {len(turn['reply'])}, "
            f"{name}_stable_units, {name}_stable_offsets, {name}_stable_lengths, "
            f"{name}_final, {len(turn['final'])}, {turn['closing']}, "
            f"{name}_history, {len(turn['history'])}}},"
        )
    lines += [f"static const struct turn c{conversation_index}_turns[] = {{"] + turn_entries + ["};"]
    overflow_entry = "0"
    if overflow:
        units = utf16_units(overflow)
        lines += [
            f"static const uint16_t c{conversation_index}_overflow_user[] = {{{c_values(units)}}};",
            f"static const struct turn c{conversation_index}_overflow = "
            f"{{c{conversation_index}_overflow_user, 0, {len(units)}, 0}};",
        ]
        overflow_entry = f"&c{conversation_index}_overflow"
    conversation_entries.append(
        f"  {{c{conversation_index}_turns, {len(turns)}, {overflow_entry}}},"
    )
lines += [
    f"#define CONVERSATIONS {len(conversations)}",
    "static const struct conversation conversations[CONVERSATIONS] = {",
    *conversation_entries,
    "};",
    f"#define DIVERGED_COUNT {len(diverged)}",
    f"static const int32_t diverged[DIVERGED_COUNT] = {{{c_values(diverged)}}};",
    "",
]
output.mkdir(parents=True, exist_ok=True)
(output / "lfm2_chat_expected.h").write_text("\n".join(lines), encoding="utf-8", newline="\n")

executable = output / ("lfm2_chat_host.exe" if os.name == "nt" else "lfm2_chat_host")
sources = [
    root / "tests/runtime/lfm2_chat_host.c",
    root / "examples/lfm2-chat/lfm2_chat.c",
    generated / "lfm2_tokenizer.c",
    root / "libraries/udontokenizers/src/udontokenizers.c",
]
includes = [
    output,
    generated,
    root / "examples/lfm2-chat",
    root / "third_party/OpenCL-Headers",
    root / "include",
    root / "libraries/udontokenizers/include",
    root / "libraries/udononnxruntime/include",
]
definitions = [
    "CL_TARGET_OPENCL_VERSION=120",
    f"LFM2_CAPACITY={CAPACITY}u",
    f"LFM2_MAX_NEW_TOKENS={MAX_NEW_TOKENS}u",
]
if compiler_path.name.lower() in ("cl", "cl.exe"):
    command = [compiler_path, "/nologo", "/std:c11", "/W3"]
    command += [f"/D{item}" for item in definitions]
    command += [f"/I{path}" for path in includes]
    command += sources + [f"/Fe:{executable}"]
else:
    command = [compiler_path, "-std=c11"]
    command += [f"-D{item}" for item in definitions]
    for path in includes:
        command += ["-I", path]
    command += sources + ["-o", executable]
subprocess.run([str(item) for item in command], check=True, cwd=output)
result = subprocess.run([str(executable)])
assert result.returncode == 0, f"LFM2 chat Host failed: {result.returncode}"
print(
    "lfm2_chat_host=passed "
    f"turns={sum(len(turns) for turns, _ in conversations)} "
    f"runs={sum(len(turn['runs']) for turns, _ in conversations for turn in turns)} "
    f"capacity_limit={first[-1]['limit']}"
)
