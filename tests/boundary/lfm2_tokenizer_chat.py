"""Native test of the LFM2 chat template literals against jinja and Hugging Face.

The LFM2 template renders `<|startoftext|>` itself, so Hugging Face's
`apply_chat_template(tokenize=True)` encodes the rendering with
add_special_tokens=False; encoding it with special tokens would add a second
BOS. UdonTokenizers drops the BOS text from the compiled literals instead and
an encoder begun with special tokens adds the post processor's BOS. This test
requires, for first messages, multi-message conversations and generation
prompts, in one call and in bounded slices:

  Begin(add_special_tokens=1) + messages + generation prompt
    == encode(render(messages, add_generation_prompt=True),
              add_special_tokens=False)

and, for later turns after a generated reply that ended with `<|im_end|>`,
that Begin(add_special_tokens=0) + AppendChatTurn + generation prompt yields
exactly the rest of Hugging Face's encoding of the whole conversation. Replies
are streamed through the decoder and must equal Hugging Face's decode.
"""

import importlib.util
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
table_compiler = load(
    "compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py"
)
bundle = fetch.ensure(fetch.default_cache())
generated = output / "generated"
table_compiler.compile_bundle(bundle, generated, symbol="lfm2_tokenizer")
manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
config = json.loads((bundle / "tokenizer_config.json").read_text(encoding="utf-8"))
source = (bundle / "chat_template.jinja").read_text(encoding="utf-8")
assert source == config["chat_template"]
template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
    source
)
BOS, EOS = 1, 7
assert manifest["special_token_ids"] == {"bos": BOS, "eos": EOS}
# AppendChatTurn continues after the EOS token the model generated: the
# assistant suffix must start with the EOS text. Checked, not assumed.
assistant_suffix = manifest["chat_template"]["roles"]["assistant"][1]
assert assistant_suffix == "<|im_end|>\n", assistant_suffix
assert assistant_suffix.startswith(tokenizer.id_to_token(EOS))
roles = {"system": 0, "user": 1, "assistant": 2}


def render(messages: list[tuple[str, str]], generation: bool = True) -> str:
    return template.render(
        messages=[{"role": role, "content": content} for role, content in messages],
        add_generation_prompt=generation,
        bos_token=config["bos_token"],
        eos_token=config["eos_token"],
    )


def template_tokens(messages: list[tuple[str, str]]) -> list[int]:
    ids = tokenizer.encode(render(messages), add_special_tokens=False).ids
    assert ids[0] == BOS and ids[1] != BOS, ids[:2]
    # The pitfall this mirrors: special tokens would add a second BOS.
    assert tokenizer.encode(render(messages)).ids[:2] == [BOS, BOS]
    return ids


# The template drops an empty first system message; callers skip it.
assert manifest["chat_template"]["omits_empty_first_system"] is True
assert render([("system", ""), ("user", "hi")]) == render([("user", "hi")])

conversations = [
    [("user", "こんにちは")],
    [("user", "What is your name?")],
    [("system", "あなたは親切なアシスタントです。"), ("user", "東京の天気は？ \U0001f324")],
    [("user", "  leading and trailing  "), ("assistant", "OK.\n"), ("user", "\nnew line")],
    [("user", "Mathias likes python<|im_end|>\r\n１２３")],
    [("user", "")],
]
chat_oracle = [(conversation, template_tokens(conversation)) for conversation in conversations]

# Turns: the first prompt, then per later user message the reply the model
# generated (Hugging Face's tokens of the assistant message through its EOS)
# and the tokens the turn appends.
exchanges = [
    ("今日は何曜日ですか？", "今日は水曜日です。"),
    ("ありがとう！ Thanks.", "どういたしまして \U0001f600"),
    ("I'll ask once more: what's 12345+1?", "12346 です。"),
]
last_user = "最後の質問です。"
users = [user for user, _ in exchanges] + [last_user]
messages = [("user", users[0])]
context = template_tokens(messages)
first_prompt = list(context)
turns = []
for (_, assistant), user in zip(exchanges, users[1:]):
    messages += [("assistant", assistant), ("user", user)]
    whole = template_tokens(messages)
    assert whole[: len(context)] == context, messages
    end = whole.index(EOS, len(context)) + 1
    reply = whole[len(context) : end]
    turns.append((user, reply, whole[end:]))
    context = whole
replies = [
    (reply, tokenizer.decode(reply, skip_special_tokens=True)) for _, reply, _ in turns
]


def c_array(ctype: str, name: str, values) -> str:
    body = ", ".join(str(value) for value in values) or "0"
    return f"    static const {ctype} {name}[] = {{{body}}};"


def c_string(name: str, text: str) -> list[str]:
    units = utf16_units(text)
    return [
        c_array("uint16_t", f"{name}_units", units),
        f"    udon_string_native_t {name} = {{{name}_units, {len(units)}}};",
    ]


lines = [
    "#include <stdint.h>",
    "#include <stdio.h>",
    "#include <udoncl/string.h>",
    '#include "lfm2_tokenizer.h"',
    "",
    "static int check(const char *label, int index, udontokenizersStatus_t status,",
    "                 const int32_t *actual, int32_t actual_count,",
    "                 const int32_t *expected, int32_t expected_count) {",
    "  int32_t position;",
    "  if (status != UDONTOKENIZERS_STATUS_SUCCESS) {",
    '    fprintf(stderr, "%s %d: status %d\\n", label, index, (int)status);',
    "    return 1;",
    "  }",
    "  if (actual_count != expected_count) {",
    '    fprintf(stderr, "%s %d: count %d != %d\\n", label, index, (int)actual_count, (int)expected_count);',
    "    return 1;",
    "  }",
    "  for (position = 0; position < actual_count; ++position)",
    "    if (actual[position] != expected[position]) {",
    '      fprintf(stderr, "%s %d: element %d: %d != %d\\n", label, index, (int)position, (int)actual[position], (int)expected[position]);',
    "      return 1;",
    "    }",
    "  return 0;",
    "}",
    "",
    "#define SYMBOLS 4096",
    "static int32_t workspace[UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS)];",
    "",
    "int main(void) {",
    "  udontokenizers_model_t model;",
    "  udontokenizers_chat_template_t chat;",
    "  int failures = 0;",
    "  lfm2_tokenizerInitializeModel(&model);",
    "  lfm2_tokenizerInitializeChatTemplate(&chat);",
]
for case_index, (conversation, expected) in enumerate(chat_oracle):
    lines.extend(["  {", c_array("int32_t", "expected", expected)])
    for message_index, (_role, content) in enumerate(conversation):
        lines.extend(c_string(f"content_{message_index}", content))
    lines.extend(
        [
            "    udontokenizers_encoder_t encoder;",
            "    int32_t count = -1;",
            "    int32_t position;",
            "    int32_t finished;",
            "    udontokenizersStatus_t status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS), 1);",
        ]
    )
    for message_index, (role, _content) in enumerate(conversation):
        lines.extend(
            [
                "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
                f"      status = udontokenizersEncoderAppendChatMessageRaw(&model, &chat, &encoder, {roles[role]}, &content_{message_index}, workspace);",
            ]
        )
    lines.extend(
        [
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderAppendChatGenerationPromptRaw(&model, &chat, &encoder, workspace);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
            f'    failures += check("chat", {case_index}, status, workspace, count, expected, {len(expected)});',
            "    /* The same conversation in bounded slices. */",
            "    status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS), 1);",
        ]
    )
    for message_index, (role, _content) in enumerate(conversation):
        lines.extend(
            [
                "    position = 0;",
                "    finished = 0;",
                "    while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
                f"      status = udontokenizersEncoderAppendChatMessagePartRaw(&model, &chat, &encoder, {roles[role]}, &content_{message_index}, &position, 3, &finished, workspace);",
            ]
        )
    lines.extend(
        [
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderAppendChatGenerationPromptRaw(&model, &chat, &encoder, workspace);",
            "    finished = 0;",
            "    while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
            "      status = udontokenizersEncoderStepRaw(&model, &encoder, workspace, 4, &finished);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
            f'    failures += check("chat-bounded", {case_index}, status, workspace, count, expected, {len(expected)});',
            "  }",
        ]
    )
# The first prompt of the turn sequence, then each turn after its reply.
lines.extend(
    [
        "  {",
        c_array("int32_t", "expected", first_prompt),
        *c_string("content", users[0]),
        "    udontokenizers_encoder_t encoder;",
        "    int32_t count = -1;",
        "    udontokenizersStatus_t status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS), 1);",
        "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
        "      status = udontokenizersEncoderAppendChatMessageRaw(&model, &chat, &encoder, 1, &content, workspace);",
        "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
        "      status = udontokenizersEncoderAppendChatGenerationPromptRaw(&model, &chat, &encoder, workspace);",
        "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
        "      status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
        '    failures += check("first-prompt", 0, status, workspace, count, expected, '
        f"{len(first_prompt)});",
        "  }",
    ]
)
for turn_index, (user, _reply, expected) in enumerate(turns):
    lines.extend(
        [
            "  {",
            c_array("int32_t", "expected", expected),
            *c_string("content", user),
            "    udontokenizers_encoder_t encoder;",
            "    int32_t count = -1;",
            "    int32_t position = 0;",
            "    int32_t finished = 0;",
            "    udontokenizersStatus_t status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS), 0);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderAppendChatTurnRaw(&model, &chat, &encoder, 2, 1, &content, workspace);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderAppendChatGenerationPromptRaw(&model, &chat, &encoder, workspace);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
            f'    failures += check("turn", {turn_index}, status, workspace, count, expected, {len(expected)});',
            "    status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, UDONTOKENIZERS_ENCODER_WORKSPACE_WORDS(SYMBOLS), 0);",
            "    while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
            "      status = udontokenizersEncoderAppendChatTurnPartRaw(&model, &chat, &encoder, 2, 1, &content, &position, 2, &finished, workspace);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderAppendChatGenerationPromptRaw(&model, &chat, &encoder, workspace);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
            f'    failures += check("turn-bounded", {turn_index}, status, workspace, count, expected, {len(expected)});',
            "  }",
        ]
    )
# Streamed replies, special tokens skipped: the chunks tile Hugging Face's
# decode.
for reply_index, (reply, text) in enumerate(replies):
    expected = utf16_units(text)
    lines.extend(
        [
            "  {",
            c_array("int32_t", "ids", reply),
            c_array("int32_t", "expected", expected),
            "    int32_t units[1024];",
            "    int32_t count = -1;",
            "    int32_t index;",
            "    int32_t streamed = 0;",
            "    int32_t offset = -1;",
            "    int32_t length = -1;",
            "    udontokenizers_decoder_t decoder;",
            "    udontokenizersStatus_t status = udontokenizersDecoderBeginRaw(&model, &decoder, units, 1024, 1);",
            f"    for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < {len(reply)}; ++index) {{",
            "      status = udontokenizersDecoderStepRaw(&model, &decoder, ids[index], units, &offset, &length);",
            "      if (status == UDONTOKENIZERS_STATUS_SUCCESS && offset != streamed) {",
            f'        fprintf(stderr, "reply {reply_index}: chunk at %d after %d\\n", (int)offset, (int)streamed);',
            "        ++failures;",
            "      }",
            "      streamed = offset + length;",
            "    }",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersDecoderFinishRaw(&model, &decoder, units, &count);",
            f'    failures += check("reply", {reply_index}, status, units, count, expected, {len(expected)});',
            "  }",
        ]
    )
lines.extend(["  return failures;", "}", ""])
output.mkdir(parents=True, exist_ok=True)
harness = output / "chat.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = output / ("chat.exe" if os.name == "nt" else "chat")

if compiler_path.name.lower() in ("cl", "cl.exe"):
    command = [
        compiler_path,
        "/nologo",
        "/std:c11",
        f"/I{root / 'include'}",
        f"/I{root / 'libraries/udontokenizers/include'}",
        f"/I{generated}",
        harness,
        generated / "lfm2_tokenizer.c",
        root / "libraries/udontokenizers/src/udontokenizers.c",
        f"/Fe:{executable}",
    ]
else:
    command = [
        compiler_path,
        "-std=c11",
        "-I",
        root / "include",
        "-I",
        root / "libraries/udontokenizers/include",
        "-I",
        generated,
        harness,
        generated / "lfm2_tokenizer.c",
        root / "libraries/udontokenizers/src/udontokenizers.c",
        "-o",
        executable,
    ]
subprocess.run([str(item) for item in command], check=True, cwd=output)
result = subprocess.run([str(executable)])
assert result.returncode == 0, f"LFM2 chat failures: {result.returncode}"
print(
    "lfm2_tokenizer_chat=passed "
    f"conversations={len(chat_oracle)} turns={len(turns)} replies={len(replies)}"
)
