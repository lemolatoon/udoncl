"""Native oracle test of the CLIP ViT-L/14 tokenizer against Hugging Face.

The tables are compiled from the pinned CLIP tokenizer (the tokenizer of
the Stable Diffusion 1.5 text encoder; scripts/fetch_clip_tokenizer.py) and
linked with udontokenizers.c into a generated C harness, which compares the
token IDs with `Tokenizer.encode` with and without special tokens, whole and
in bounded slices, on prompts with punctuation, numbers, contractions,
accents, other scripts, emoji, whitespace runs, the special tokens in the
text, the empty string and text far over 77 tokens, and on seeded random
text. It also checks the generated manifest: the CLIP normalizer, the word
Split, the `</w>` suffix and `<|endoftext|>` after the text.
"""

import importlib.util
import json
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


bundles = load("tokenizer_synthetic_bundles", root / "tests/infrastructure/tokenizer_synthetic_bundles.py")
fetch = load("fetch_clip_tokenizer", root / "scripts/fetch_clip_tokenizer.py")
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
bundle = fetch.ensure(fetch.default_cache())
generated = output / "generated"
manifest = json.loads(
    table_compiler.compile_bundle(bundle, generated / "clip", symbol="clip_tokenizer").read_text(
        encoding="utf-8"
    )
)
reference = Tokenizer.from_file(str(bundle / "tokenizer.json"))
assert manifest["mode"] == "byte_level", manifest["mode"]
assert manifest["vocab_count"] == 49408, manifest["vocab_count"]
assert manifest["merge_count"] == 48894, manifest["merge_count"]
assert manifest["end_of_word_suffix"] == "</w>", manifest["end_of_word_suffix"]
assert manifest["special_token_ids"] == {"bos": 49406, "eos": 49407}, manifest["special_token_ids"]
assert manifest["special_suffix_token_ids"] == [49407], manifest["special_suffix_token_ids"]
assert manifest["pre_tokenizer"]["removes_whitespace"] is True, manifest["pre_tokenizer"]
assert manifest["normalizer"]["nfc"] and manifest["normalizer"]["lowercase"], manifest["normalizer"]
assert manifest["normalizer"]["whitespace"] == " ", manifest["normalizer"]

edge_cases = [
    "",
    " ",
    "\t\n \u3000",
    "a photograph of an astronaut riding a horse",
    "A photograph of an astronaut riding a horse",
    "a photo of a cat",
    "masterpiece, best quality, 1girl, solo, looking at viewer, (smile:1.2), [blue sky]",
    "An oil painting of a lighthouse at sunset; highly detailed, 8k, trending on ArtStation!!!",
    "it's a dog's life, they're here, we've gone, I'm done, you'll see, he'd go, don't",
    "IT'S A DOG'S LIFE, THEY'RE HERE",
    "3.14159 2024-12-03 100,000 1st 2nd 3rd 42km/h #1 @home $5 50%",
    "caf\u00e9 cre\u0300me br\u00fbl\u00e9e na\u00efve \u00c5ngstr\u00f6m \u212bngstr\u00f6m \u0130stanbul stra\u00dfe",
    "\u65e5\u672c\u306e\u5bcc\u58eb\u5c71 \ud55c\uad6d\uc5b4 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u05e2\u05d1\u05e8\u05d9\u05ea \u0939\u093f\u0928\u094d\u0926\u0940",
    "\U0001f600\U0001f680\U0001f469\u200d\U0001f4bb \U0001f1ef\U0001f1f5 \u2764\ufe0f",
    "<|startoftext|>a cat<|endoftext|>",
    "<|STARTOFTEXT|> <|endoftext|><|endoftext|> <|startoftext|",
    "multiple   spaces\tand\ttabs\nand\nnewlines\r\n end ",
    "hyphen-ated words, under_scores, slashes/and\\back, quotes \"x\" 'y' `z`",
    "\u2018curly\u2019 \u201cquotes\u201d \u2014 dashes \u2013 ellipsis\u2026",
    " ".join(["a beautiful landscape with mountains and rivers"] * 40),
    "x" * 300,
    "supercalifragilisticexpialidocious pneumonoultramicroscopicsilicovolcanoconiosis",
]
words = [
    "a", "the", "photo", "of", "cat", "dog", "astronaut", "riding", "horse", "painting",
    "highly", "detailed", "4k", "8k", "masterpiece", "best", "quality", "portrait", "landscape",
    "Sunset", "NEON", "cyberpunk", "it's", "they're", "don't", "(", ")", "[", "]", ",", ".", "!",
    ":1.2", "--", "...", "caf\u00e9", "e\u0301", "\u65e5\u672c", "\U0001f600", "\u00df", "\u0130",
    "<|endoftext|>", "<|startoftext|>", "123", "0.5", "\u00bd", "\u2167", "\t", "\n",
]
generator = random.Random(20261208)
random_cases = [
    " ".join(generator.choice(words) for _ in range(generator.randrange(1, 40)))
    for _ in range(3000)
]
printable = [chr(value) for value in range(0x20, 0x7F)]
random_cases += [
    "".join(generator.choice(printable) for _ in range(generator.randrange(1, 60)))
    for _ in range(1500)
]
texts = edge_cases + random_cases

cases = bundles.CaseWriter()
bundles.write_encode_cases(cases, reference, texts)
output.mkdir(parents=True, exist_ok=True)
case_path = output / "cases.bin"
cases.write(case_path)

lines = [
    bundles.HARNESS_PRELUDE,
    '#include "clip/clip_tokenizer.h"',
    "#define WORDS (6 << 12)",
    "static int32_t workspace[WORDS];",
    "static int32_t ids[WORDS];",
    "static uint16_t text[WORDS];",
    bundles.ENCODE_HARNESS,
    "int main(int argc, char **argv) {",
    "  udontokenizers_model_t model;",
    "  int failures;",
    "  if (argc < 2 || !load_cases(argv[1])) {",
    '    fprintf(stderr, "cannot read the cases\\n");',
    "    return 2;",
    "  }",
    "  clip_tokenizerInitializeModel(&model);",
    '  failures = check_encode(&model, "clip");',
    "  return failures > 100 ? 100 : failures;",
    "}",
    "",
]
harness = output / "harness.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = bundles.compile_harness(
    compiler_path, root, output, [harness, generated / "clip" / "clip_tokenizer.c"], [generated]
)
result = subprocess.run([str(executable), str(case_path)])
assert result.returncode == 0, f"CLIP tokenizer oracle failures: {result.returncode}"
longest = max(len(reference.encode(text).ids) for text in texts)
print(f"clip_tokenizer_oracle=passed texts={len(texts)} longest={longest}")
