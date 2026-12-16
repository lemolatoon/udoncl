"""Native oracle test of the UdonTokenizers post processor.

Synthetic ByteLevel bundles (tokenizer_synthetic_bundles.py) declare post
processors that add special tokens around the text: TemplateProcessing
`[<s>] $A [</s>]` and `[<s>] $A [</s>] [</s>]`, and RobertaProcessing with
cls `<s>` and sep `</s>` (the post processor of CLIP) on a bundle shaped
like CLIP (word Split, the CLIP normalizer, an end_of_word_suffix). Their
tables are compiled and linked with udontokenizers.c into a generated C
harness, which compares the token IDs with Hugging Face `Tokenizer.encode`
with and without special tokens, whole and in bounded slices. The table
compiler must reject other post processor shapes.
"""

import importlib.util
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
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
CLIP_NORMALIZER = {"type": "Sequence", "normalizers": [bundles.NFC, bundles.WHITESPACE, bundles.LOWERCASE]}
SPECIAL_TOKENS = {
    "<s>": {"id": "<s>", "ids": [256], "tokens": ["<s>"]},
    "</s>": {"id": "</s>", "ids": [257], "tokens": ["</s>"]},
}


def special(name: str) -> dict:
    return {"SpecialToken": {"id": name, "type_id": 0}}


SEQUENCE_A = {"Sequence": {"id": "A", "type_id": 0}}
SEQUENCE_B = {"Sequence": {"id": "B", "type_id": 1}}


def template(single: list) -> dict:
    return {
        "type": "TemplateProcessing",
        "single": single,
        "pair": single + [SEQUENCE_B, special("</s>")],
        "special_tokens": SPECIAL_TOKENS,
    }


def roberta(sep_id: int = 257) -> dict:
    return {
        "type": "RobertaProcessing",
        "sep": ["</s>", sep_id],
        "cls": ["<s>", 256],
        "trim_offsets": False,
        "add_prefix_space": False,
    }


VARIANTS = {
    "template_eos": dict(post_processor=template([special("<s>"), SEQUENCE_A, special("</s>")])),
    "template_two": dict(
        post_processor=template([special("<s>"), SEQUENCE_A, special("</s>"), special("</s>")])
    ),
    "roberta_clip": dict(
        post_processor=roberta(),
        pre_tokenizer=bundles.words_pre_tokenizer(None),
        normalizer=CLIP_NORMALIZER,
        end_of_word=True,
    ),
}

# The compiler refuses what UdonTokenizers does not implement.
for index, processor in enumerate((
    template([SEQUENCE_A, special("</s>")]),
    template([special("<s>"), special("<s>"), SEQUENCE_A]),
    template([special("<s>"), SEQUENCE_A, SEQUENCE_B]),
    template([special("<s>"), SEQUENCE_A, special("</s>"), SEQUENCE_A]),
    roberta(sep_id=258),
    {"type": "BertProcessing", "sep": ["</s>", 257], "cls": ["<s>", 256]},
)):
    directory = bundles.write_bundle(output / "rejected" / str(index), post_processor=processor)
    try:
        table_compiler.compile_bundle(directory, output / "rejected-tables", symbol="rejected")
    except ValueError as error:
        assert "post processor" in str(error), error
    else:
        raise AssertionError(f"accepted unsupported post processor {processor}")

edge_cases = [
    "",
    " ",
    "hello",
    "Hello, World! It's a photograph of an astronaut riding a horse.",
    "<s>hello</s>",
    "</s>",
    "  lo  hello  l  ",
    "\u00e9t\u00e9 \U0001f600 \u65e5\u672c",
]
fragments = ["hello", "lo", "l", " ", "  ", "<s>", "</s>", "HELLO", "'s", "!", "1", "\u00e9", "\n"]
generator = random.Random(20261207)
texts = edge_cases + [
    "".join(generator.choice(fragments) for _ in range(generator.randrange(1, 9)))
    for _ in range(1500)
]

cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, options in VARIANTS.items():
    symbol = f"post_processor_{name}"
    directory = bundles.write_bundle(output / "bundles" / name, **options)
    table_compiler.compile_bundle(directory, generated / name, symbol=symbol)
    symbols.append((symbol, name))
    bundles.write_encode_cases(cases, Tokenizer.from_file(str(directory / "tokenizer.json")), texts)
output.mkdir(parents=True, exist_ok=True)
case_path = output / "cases.bin"
cases.write(case_path)

lines = [bundles.HARNESS_PRELUDE]
lines += [f'#include "{name}/{symbol}.h"' for symbol, name in symbols]
lines += [
    "#define WORDS (6 << 10)",
    "static int32_t workspace[WORDS];",
    "static int32_t ids[WORDS];",
    "static uint16_t text[WORDS];",
    bundles.ENCODE_HARNESS,
    "int main(int argc, char **argv) {",
    "  udontokenizers_model_t model;",
    "  int failures = 0;",
    "  if (argc < 2 || !load_cases(argv[1])) {",
    '    fprintf(stderr, "cannot read the cases\\n");',
    "    return 2;",
    "  }",
]
for symbol, name in symbols:
    lines += [
        f"  {symbol}InitializeModel(&model);",
        f'  failures += check_encode(&model, "{name}");',
    ]
lines += [
    "  {",
    "    /* The special tokens after the text must fit the workspace too. */",
    "    static const uint16_t letters[] = {0x61, 0x62};",
    "    udon_string_native_t string = {letters, 2};",
    "    int32_t count = -1;",
    "    if (udontokenizersEncodeRaw(&model, &string, ids, WORDS, &count, workspace, 18) !=",
    "        UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL)",
    "      ++failures;",
    "    if (udontokenizersEncodeRaw(&model, &string, ids, WORDS, &count, workspace, 24) !=",
    "            UDONTOKENIZERS_STATUS_SUCCESS || count != 4)",
    "      ++failures;",
    "  }",
    "  return failures > 100 ? 100 : failures;",
    "}",
    "",
]
harness = output / "harness.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = bundles.compile_harness(
    compiler_path, root, output, [harness, *(generated / name / f"{symbol}.c" for symbol, name in symbols)],
    [generated],
)
result = subprocess.run([str(executable), str(case_path)])
assert result.returncode == 0, f"post processor oracle failures: {result.returncode}"
print(f"udontokenizers_post_processor_oracle=passed models={len(symbols)} texts={len(texts)}")
