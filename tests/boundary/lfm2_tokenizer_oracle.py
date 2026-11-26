"""Native oracle test of the LFM2 ByteLevel tokenizer against Hugging Face.

The tables are compiled from the pinned LFM2.5-1.2B-JP tokenizer and linked
with udontokenizers.c into a C harness generated here. It compares:

- udontokenizersPreTokenizeRaw with the pinned `pre_tokenize_str` on an
  edge-case corpus and seeded random text;
- one-shot and bounded encoding with `Tokenizer.encode` (BOS included);
- one-shot and streamed decoding with `Tokenizer.decode`. After every
  streamed token the final text is the text of all bytes so far except an
  incomplete UTF-8 sequence at the end, which is held until it completes or
  turns out invalid.
"""

import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys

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


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


fetch = load("fetch_lfm2_tokenizer", root / "scripts/fetch_lfm2_tokenizer.py")
table_compiler = load(
    "compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py"
)
bundle = fetch.ensure(fetch.default_cache())
generated = output / "generated"
table_compiler.compile_bundle(bundle, generated, symbol="lfm2_tokenizer")
tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
MAX_SYMBOLS = 32_767

# Pre-tokenizer: piece starts in UTF-16 code units. Hugging Face reports
# offsets in code points.
split_cases = [
    "",
    "Hello world",
    "I'm here, you're there. They'll say we've done it'S 'Re 'LL 'd",
    "'ſ 'ſa 'Ŀl 'ﬆ 'x ''s '",
    "日本語のテキスト、ですね。カタカナー ｶﾀｶﾅ",
    "１２３４５ 123456 ①②③④ ²³ ٣٤٥",
    "\U00020bb7野家 \U0002a6b2 a\U00020bb7",
    "emoji \U0001f600\U0001f35c! a\U0001f600b \U0001f1ef\U0001f1f5",
    "U+0085[\u0085]x\u0085\u0085y \u0085z",
    "line sep para   a",
    "ideographic　space　　日本 　!",
    "a\r\nb\r\n\r\nc\n\n\n d \r \n  e",
    "trailing spaces   ",
    "   leading",
    " ! ?? !!a \t!\t\ta  \n!  \n\n",
    "x y  z ᠎ ​  ",
    "é ́abc",
    "!!!a ...b ,,,1 ''s",
    "\n",
    "  ",
    " ",
    "\t",
    "a'",
    "'re",
    "'R",
]
generator = random.Random(20261126)
alphabet = list("aZsStTrReEvVmMlLdD'  \t\n\r0123456789!?.,-") + [
    "あ", "ア", "漢", "１", "①", " ", "　", "\u0085", "²", "、", "。",
    "ー", "́", "\U00020bb7", "\U0001f600", "ſ", "K", " ", " ",
    "\x0b", "\x0c", "᠎", "\U0001f1ef",
]
for _ in range(400):
    split_cases.append(
        "".join(generator.choice(alphabet) for _ in range(generator.randrange(1, 40)))
    )
split_oracle = []
for text in split_cases:
    starts = []
    characters_to_units = [0]
    for character in text:
        characters_to_units.append(characters_to_units[-1] + utf16_length(character))
    for _piece, (begin, _end) in tokenizer.pre_tokenizer.pre_tokenize_str(text):
        starts.append(characters_to_units[begin])
    split_oracle.append((utf16_units(text), starts))

# Encoding, with the post processor's BOS.
cases = [
    "",
    "Hello",
    "こんにちは、今日はいい天気ですね。ラーメン\U0001f35cを食べに行きませんか？",
    "<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n",
    "<|startoftext|><|im_start|>system\nあなたは親切なアシスタントです。<|im_end|>\n",
    # Added tokens inside text, normalized ones too, and near misses.
    "Mathias wrote python code: pythonic Mathiasson <|im_end|>x<|im_end",
    "<|tool_call_start|>[f(x)]<|tool_call_end|> <|tool_list_start|>",
    "I'm here, you're there. They'll say we've done it'S",
    "１２３４５ 123456 ①②③ \U00020bb7野家 é",
    "a\r\nb\r\n\r\nc\n\n\n d \r \n  e   ",
    "ideographic　space\u0085next line",
    "Please explain in simple terms how a transformer language model turns a "
    "user's question into an answer, and why the tokenizer matters for speed "
    "and quality in a virtual world.",
    "東京特許許可局 ｶﾀｶﾅ ①②③ ∀x∈ℝ \U0001f600\U0001f600\U0001f600",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa   the the the thethethe "
    "ababababab ....... !!!!!!!! \t\r\n",
]
for length in (300, 1500):
    cases.append(
        "".join(
            generator.choice("etaoin shrdlu,.THEand\n日本語é\U0001f35c'<|im_end|>")
            for _ in range(length)
        )
    )
# Near the encoder's symbol cap: BOS plus 3-byte characters.
cases.append("日本語のテキスト。" * ((MAX_SYMBOLS - 1) // 27))
oracle = [(utf16_units(text), tokenizer.encode(text).ids) for text in cases]
assert sum(len(text.encode("utf-8")) for text in cases[-1:]) + 1 <= MAX_SYMBOLS
too_long = utf16_units("あ" * (MAX_SYMBOLS // 3 + 1))

# Decoding: ordinary and Japanese text, byte-level tokens that split UTF-8
# sequences, invalid and truncated sequences, and special tokens kept or
# skipped (Hugging Face joins the bytes around a skipped token).
vocabulary = tokenizer.get_vocab()
alphabet = table_compiler._byte_level_alphabet()
byte = {value: vocabulary[alphabet[value]] for value in range(256)}
special_ids = {
    token["id"]
    for token in json.loads((generated / "manifest.json").read_text(encoding="utf-8"))[
        "added_tokens"
    ]
    if token["special"]
}
decode_cases = [tokenizer.encode(text).ids for text in cases[:14]]
decode_cases += [
    [byte[0xE3]],
    [byte[0xE3], byte[0x81]],
    [byte[0xE3], byte[0x81], byte[0x82]],
    [byte[0xE3], 7, byte[0x81], byte[0x82]],
    [byte[0xE3], 1, byte[0x81], 7, byte[0x82], 2],
    [byte[0xF0], byte[0x9F], byte[0x8D], byte[0x9C], 7, byte[0xC3]],
    [byte[0xE0], byte[0x80], byte[0x80], byte[0xED], byte[0xA0], byte[0x80]],
    [byte[0xC0], byte[0xAF], byte[0xFF], byte[0x80], byte[0xF4], byte[0x90]],
    [byte[0xF0], byte[0x9F], byte[0x41]],
    [byte[0xE3], byte[0xE3], byte[0x81], byte[0x82]],
    [10, 64011, 64014, 11, 7],
    [],
    [7],
]
vocabulary_size = tokenizer.get_vocab_size()
multibyte = [
    token_id
    for piece, token_id in sorted(vocabulary.items(), key=lambda item: item[1])
    if token_id not in special_ids and any(ord(character) >= 0x80 for character in piece)
][:4000]
for _ in range(80):
    ids = []
    for _ in range(generator.randrange(1, 20)):
        kind = generator.randrange(10)
        if kind < 4:
            ids.append(byte[generator.choice([0x20, 0x41, 0xC3, 0xA9, 0xE3, 0x81, 0x82, 0xF0, 0x9F, 0x8D, 0x9C, 0xFF, 0xED, 0xA0, 0x80])])
        elif kind < 5:
            ids.append(generator.choice([1, 2, 6, 7, 10, 64011]))
        elif kind < 8:
            ids.append(generator.choice(multibyte))
        else:
            ids.append(generator.randrange(vocabulary_size))
    decode_cases.append(ids)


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


def piece_bytes(token_id: int) -> bytes:
    """The ByteLevel decoder's bytes of one token."""
    piece = tokenizer.id_to_token(token_id)
    if all(character in alphabet for character in piece):
        return bytes(alphabet.index(character) for character in piece)
    return piece.encode("utf-8")


decode_oracle = []
for ids in decode_cases:
    for skip in (True, False):
        expected = tokenizer.decode(ids, skip_special_tokens=skip)
        # The final text after each token: the bytes so far without a
        # trailing incomplete sequence, with each maximal invalid subsequence
        # replaced (Python's "replace" follows the same Unicode practice as
        # Rust's from_utf8_lossy).
        data = b""
        stream_lengths = []
        for token_id in ids:
            if not (skip and token_id in special_ids):
                data += piece_bytes(token_id)
            held = incomplete_suffix(data)
            stream_lengths.append(
                utf16_length(data[: len(data) - held].decode("utf-8", "replace"))
            )
        assert data.decode("utf-8", "replace") == expected, (ids, skip)
        decode_oracle.append((ids, skip, utf16_units(expected), stream_lengths))


def c_array(ctype: str, name: str, values) -> str:
    body = ", ".join(str(value) for value in values) or "0"
    return f"    static const {ctype} {name}[] = {{{body}}};"


lines = [
    "#include <stdint.h>",
    "#include <stdio.h>",
    "#include <udoncl/array.h>",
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
    "static int32_t workspace[LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS];",
    "static int32_t values[LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS];",
    "",
    "int main(void) {",
    "  udontokenizers_model_t model;",
    "  int failures = 0;",
    "  lfm2_tokenizerInitializeModel(&model);",
]
for case_index, (units, expected) in enumerate(split_oracle):
    lines.extend(
        [
            "  {",
            c_array("uint16_t", "input", units),
            c_array("int32_t", "expected", expected),
            f"    udon_string_native_t string = {{input, {len(units)}}};",
            "    int32_t count = -1;",
            "    udontokenizersStatus_t status = udontokenizersPreTokenizeRaw(&model, &string, values, LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS, &count);",
            f'    failures += check("pre-tokenize", {case_index}, status, values, count, expected, {len(expected)});',
            "  }",
        ]
    )
for case_index, (units, expected) in enumerate(oracle):
    lines.extend(
        [
            "  {",
            c_array("uint16_t", "input", units),
            c_array("int32_t", "expected", expected),
            f"    udon_string_native_t string = {{input, {len(units)}}};",
            "    udon_int32_array_native_t output = {values, LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS};",
            "    udontokenizers_encoder_t encoder;",
            "    int32_t count = -1;",
            "    int32_t position = 0;",
            "    int32_t finished = 0;",
            "    int32_t slice;",
            "    udontokenizersStatus_t status = udontokenizersEncode(&model, &string, &output, LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS, &count, workspace, LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS);",
            f'    failures += check("encode", {case_index}, status, values, count, expected, {len(expected)});',
            "    /* Bounded work: the pre-tokenizer continues across every slice. */",
            "    for (slice = 1; slice <= 7; slice += 6) {",
            "      position = 0;",
            "      finished = 0;",
            "      status = udontokenizersEncoderBeginRaw(&model, &encoder, workspace, LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS, 1);",
            "      while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
            "        status = udontokenizersEncoderAppendPartRaw(&model, &encoder, &string, &position, slice, &finished, workspace);",
            "      finished = 0;",
            "      while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)",
            "        status = udontokenizersEncoderStepRaw(&model, &encoder, workspace, 5, &finished);",
            "      if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "        status = udontokenizersEncoderFinishRaw(&model, &encoder, workspace, &count);",
            f'      failures += check("encode-bounded", {case_index} * 10 + slice, status, workspace, count, expected, {len(expected)});',
            "    }",
            "  }",
        ]
    )
lines.extend(
    [
        "  {",
        "    /* One symbol past the cap, even with a larger workspace. */",
        c_array("uint16_t", "input", too_long),
        f"    udon_string_native_t string = {{input, {len(too_long)}}};",
        "    udon_int32_array_native_t output = {values, LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS};",
        "    int32_t count = -1;",
        "    udontokenizersStatus_t status = udontokenizersEncode(&model, &string, &output, LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS, &count, workspace, LFM2_TOKENIZER_ENCODER_WORKSPACE_WORDS);",
        "    if (status != UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL) {",
        '      fprintf(stderr, "over-capacity: status %d\\n", (int)status);',
        "      ++failures;",
        "    }",
        "  }",
    ]
)
for case_index, (ids, skip, expected, stream_lengths) in enumerate(decode_oracle):
    lines.extend(
        [
            "  {",
            c_array("int32_t", "ids", ids),
            c_array("int32_t", "expected", expected),
            c_array("int32_t", "stream_lengths", stream_lengths),
            "    static int32_t units[1024];",
            "    int32_t count = -1;",
            "    int32_t index;",
            "    int32_t streamed = 0;",
            "    int32_t offset = -1;",
            "    int32_t length = -1;",
            "    udontokenizers_decoder_t decoder;",
            f"    udontokenizersStatus_t status = udontokenizersDecoderBeginRaw(&model, &decoder, units, 1024, {int(skip)});",
            f"    for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < {len(ids)}; ++index)",
            "      status = udontokenizersDecoderAppendRaw(&model, &decoder, ids[index], units);",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersDecoderFinishRaw(&model, &decoder, units, &count);",
            f'    failures += check("decode", {case_index}, status, units, count, expected, {len(expected)});',
            "    /* Streamed: the chunks tile the text, and after every token",
            "     * exactly the bytes before a trailing incomplete sequence are",
            "     * final. */",
            f"    status = udontokenizersDecoderBeginRaw(&model, &decoder, units, 1024, {int(skip)});",
            f"    for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < {len(ids)}; ++index) {{",
            "      status = udontokenizersDecoderStepRaw(&model, &decoder, ids[index], units, &offset, &length);",
            "      if (status != UDONTOKENIZERS_STATUS_SUCCESS)",
            "        break;",
            "      if (offset != streamed || offset + length != stream_lengths[index]) {",
            f'        fprintf(stderr, "decode-stream {case_index}: token %d chunk %d+%d after %d, want %d\\n", (int)index, (int)offset, (int)length, (int)streamed, (int)stream_lengths[index]);',
            "        ++failures;",
            "      }",
            "      streamed = offset + length;",
            f'      failures += check("decode-stream-prefix", {case_index}, status, units, streamed, expected, streamed);',
            "    }",
            "    if (status == UDONTOKENIZERS_STATUS_SUCCESS)",
            "      status = udontokenizersDecoderFinishRaw(&model, &decoder, units, &count);",
            f'    failures += check("decode-stream", {case_index}, status, units, count, expected, {len(expected)});',
            "  }",
        ]
    )
lines.extend(["  return failures;", "}", ""])
output.mkdir(parents=True, exist_ok=True)
harness = output / "oracle.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = output / ("oracle.exe" if os.name == "nt" else "oracle")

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
assert result.returncode == 0, f"LFM2 tokenizer oracle failures: {result.returncode}"
print(
    "lfm2_tokenizer_oracle=passed "
    f"pre_tokenize={len(split_oracle)} encode={len(oracle)} decode={len(decode_oracle)}"
)
