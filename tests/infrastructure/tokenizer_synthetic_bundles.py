"""Synthetic Hugging Face tokenizer bundles for component oracle tests.

Each bundle is a small ByteLevel BPE `tokenizer.json` with a
`tokenizer_config.json` that the table compiler accepts and that Hugging
Face `tokenizers` loads, so one component (normalizer, pre-tokenizer, ...)
can be compared with the reference in isolation. The vocabulary is the 256
ByteLevel characters (IDs 0-255), the added tokens `<s>` (256, special),
`</s>` (257, special) and `hello` (258, normalized), and three merges:
`h e`, `l l` and `he ll` (259-261). With `end_of_word`, the model's
end_of_word_suffix is `</w>`: each ByteLevel character followed by `</w>`
is a token (262-517), and the merges `l o</w>` and `hell o</w>` follow.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct


GPT4_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
ISOLATED_PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": GPT4_SPLIT}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}
# The word split of the CLIP tokenizer: whitespace is removed and every
# other character belongs to a piece.
WORDS_SPLIT = r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"


def words_pre_tokenizer(use_regex=None) -> dict:
    """Sequence[Split(WORDS_SPLIT, Removed, invert), ByteLevel]; use_regex
    None leaves the ByteLevel option out, as the CLIP tokenizer does."""
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True}
    if use_regex is not None:
        byte_level["use_regex"] = use_regex
    return {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": WORDS_SPLIT}, "behavior": "Removed", "invert": True},
            byte_level,
        ],
    }


NFC = {"type": "NFC"}
WHITESPACE = {"type": "Replace", "pattern": {"Regex": "\\s+"}, "content": " "}
LOWERCASE = {"type": "Lowercase"}


def byte_level_alphabet() -> list[str]:
    printable = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    characters = []
    extra = 0
    for value in range(256):
        if value in printable:
            characters.append(chr(value))
        else:
            characters.append(chr(256 + extra))
            extra += 1
    return characters


def write_bundle(
    directory: Path,
    *,
    normalizer=None,
    pre_tokenizer=ISOLATED_PRE_TOKENIZER,
    model_options=None,
    post_processor=None,
    end_of_word=False,
) -> Path:
    alphabet = byte_level_alphabet()
    vocab = {character: index for index, character in enumerate(alphabet)}
    vocab.update({"<s>": 256, "</s>": 257, "hello": 258, "he": 259, "ll": 260, "hell": 261})
    merges = ["h e", "l l", "he ll"]
    if end_of_word:
        vocab.update({character + "</w>": 262 + index for index, character in enumerate(alphabet)})
        vocab.update({"lo</w>": 518, "hello</w>": 519})
        merges += ["l o</w>", "hell o</w>"]
    added = [
        {"id": 256, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": 257, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": 258, "content": "hello", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": True, "special": False},
    ]
    if post_processor is None:
        post_processor = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [256], "tokens": ["<s>"]}},
        }
    model = {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": "" if end_of_word else None,
        "end_of_word_suffix": "</w>" if end_of_word else None,
        "fuse_unk": False,
        "byte_fallback": False,
        "ignore_merges": False,
        "vocab": vocab,
        "merges": merges,
    }
    model.update(model_options or {})
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": post_processor,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": model,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8"
    )
    return directory


def utf16_units(text: str) -> list[int]:
    encoded = text.encode("utf-16-le", "surrogatepass")
    return [int.from_bytes(encoded[index : index + 2], "little") for index in range(0, len(encoded), 2)]


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


class CaseWriter:
    """Little-endian int32 records that a generated C harness reads back."""

    def __init__(self):
        self.words: list[int] = []

    def word(self, value: int) -> None:
        self.words.append(value)

    def sequence(self, values) -> None:
        values = list(values)
        self.words.append(len(values))
        self.words.extend(values)

    def write(self, path: Path) -> None:
        path.write_bytes(struct.pack(f"<{len(self.words)}i", *self.words))


# C helpers of a harness that reads a CaseWriter file.
HARNESS_PRELUDE = r"""
#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <udoncl/array.h>
#include <udoncl/string.h>
#include <udontokenizers.h>

static int32_t *case_words;
static long case_count;
static long case_position;

static int load_cases(const char *path) {
  FILE *file = fopen(path, "rb");
  long size;
  if (!file)
    return 0;
  fseek(file, 0, SEEK_END);
  size = ftell(file);
  fseek(file, 0, SEEK_SET);
  case_words = (int32_t *)malloc((size_t)size + 4);
  case_count = size / 4;
  if (!case_words || fread(case_words, 4, (size_t)case_count, file) != (size_t)case_count) {
    fclose(file);
    return 0;
  }
  fclose(file);
  return 1;
}

static int32_t next_word(void) {
  if (case_position >= case_count) {
    fprintf(stderr, "case file ended early\n");
    exit(2);
  }
  return case_words[case_position++];
}

/* A sequence's length; *values points at its elements. */
static int32_t next_sequence(const int32_t **values) {
  int32_t length = next_word();
  *values = case_words + case_position;
  case_position += length;
  return length;
}

static int compare(const char *label, long index, udontokenizersStatus_t status,
                   const int32_t *actual, int32_t actual_count,
                   const int32_t *expected, int32_t expected_count) {
  int32_t position;
  if (status != UDONTOKENIZERS_STATUS_SUCCESS) {
    fprintf(stderr, "%s %ld: status %d\n", label, index, (int)status);
    return 1;
  }
  if (actual_count != expected_count) {
    fprintf(stderr, "%s %ld: count %d != %d\n", label, index, (int)actual_count,
            (int)expected_count);
    return 1;
  }
  for (position = 0; position < actual_count; ++position)
    if (actual[position] != expected[position]) {
      fprintf(stderr, "%s %ld: element %d: %d != %d\n", label, index,
              (int)position, (int)actual[position], (int)expected[position]);
      return 1;
    }
  return 0;
}

/* Copies int32 code units into a native string buffer. */
static udon_string_native_t make_string(uint16_t *buffer, const int32_t *units,
                                        int32_t length) {
  udon_string_native_t string;
  int32_t index;
  for (index = 0; index < length; ++index)
    buffer[index] = (uint16_t)units[index];
  string.data = buffer;
  string.length = length;
  return string;
}
"""


def compile_harness(compiler_path: Path, root: Path, output: Path, sources, includes) -> Path:
    import os
    import subprocess

    executable = output / ("harness.exe" if os.name == "nt" else "harness")
    common = [root / "include", root / "libraries/udontokenizers/include", *includes]
    if compiler_path.name.lower() in ("cl", "cl.exe"):
        command = [compiler_path, "/nologo", "/std:c11", "/O2"]
        command += [f"/I{item}" for item in common]
        command += [*sources, root / "libraries/udontokenizers/src/udontokenizers.c", f"/Fe:{executable}"]
    else:
        command = [compiler_path, "-std=c11", "-O2"]
        for item in common:
            command += ["-I", item]
        command += [*sources, root / "libraries/udontokenizers/src/udontokenizers.c", "-o", executable]
    subprocess.run([str(item) for item in command], check=True, cwd=output)
    return executable


def write_encode_cases(cases: CaseWriter, reference, texts) -> None:
    """The cases ENCODE_HARNESS reads for one model: each text's UTF-16 code
    units and its Hugging Face token IDs with and without special tokens."""
    cases.word(len(texts))
    for text in texts:
        cases.sequence(utf16_units(text))
        cases.sequence(reference.encode(text, add_special_tokens=True).ids)
        cases.sequence(reference.encode(text, add_special_tokens=False).ids)


# C functions of a harness that encodes each case of write_encode_cases
# whole (udontokenizersEncodeRaw, or Begin/Append/Finish without special
# tokens) and in bounded slices (one code unit per Append, one unit of work
# per Step) and compares the IDs. Needs WORDS, workspace, ids and text.
ENCODE_HARNESS = r"""
static udontokenizersStatus_t encode_sliced(const udontokenizers_model_t *model,
                                            udon_string_t string, int32_t special,
                                            int32_t *count) {
  udontokenizers_encoder_t encoder;
  int32_t position = 0;
  int32_t finished = 0;
  int32_t index;
  udontokenizersStatus_t status =
      udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, special);
  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)
    status = udontokenizersEncoderAppendPartRaw(model, &encoder, string, &position, 1,
                                                &finished, workspace);
  finished = 0;
  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)
    status = udontokenizersEncoderStepRaw(model, &encoder, workspace, 1, &finished);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, count);
  for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < *count; ++index)
    ids[index] = workspace[index];
  return status;
}

static udontokenizersStatus_t encode_whole(const udontokenizers_model_t *model,
                                           udon_string_t string, int32_t special,
                                           int32_t *count) {
  udontokenizers_encoder_t encoder;
  int32_t index;
  udontokenizersStatus_t status;
  if (special)
    return udontokenizersEncodeRaw(model, string, ids, WORDS, count, workspace, WORDS);
  status = udontokenizersEncoderBeginRaw(model, &encoder, workspace, WORDS, 0);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderAppendRaw(model, &encoder, string, workspace);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, count);
  for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS && index < *count; ++index)
    ids[index] = workspace[index];
  return status;
}

static int check_encode(const udontokenizers_model_t *model, const char *label) {
  int failures = 0;
  int32_t cases = next_word();
  int32_t index;
  for (index = 0; index < cases; ++index) {
    const int32_t *input;
    const int32_t *expected[2];
    int32_t length = next_sequence(&input);
    int32_t expected_count[2];
    int32_t special;
    udon_string_native_t string = make_string(text, input, length);
    expected_count[1] = next_sequence(&expected[1]);
    expected_count[0] = next_sequence(&expected[0]);
    for (special = 0; special < 2; ++special) {
      int32_t count = -1;
      udontokenizersStatus_t status = encode_whole(model, &string, special, &count);
      if (compare(label, index * 4 + special, status, ids, count, expected[special],
                  expected_count[special]))
        ++failures;
      count = -1;
      status = encode_sliced(model, &string, special, &count);
      if (compare(label, index * 4 + 2 + special, status, ids, count, expected[special],
                  expected_count[special]))
        ++failures;
    }
  }
  return failures;
}
"""
