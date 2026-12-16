"""Native oracle test of the BPE end_of_word_suffix in UdonTokenizers.

Synthetic ByteLevel bundles (tokenizer_synthetic_bundles.py, end_of_word)
declare a BPE model whose end_of_word_suffix is `</w>` with an empty
continuing_subword_prefix, as the CLIP tokenizer does: the last character
of every pre-tokenizer piece is the token of that character followed by
`</w>`, and merges may join such tokens. Their tables are compiled and
linked with udontokenizers.c into a generated C harness, which compares the
token IDs with Hugging Face `Tokenizer.encode`, whole and in bounded slices,
after the GPT-4-style Split and after the word Split with and without the
CLIP normalizer. The table compiler must reject a suffix that some byte
lacks and a non-empty continuing_subword_prefix.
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
table_compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
CLIP_NORMALIZER = {"type": "Sequence", "normalizers": [bundles.NFC, bundles.WHITESPACE, bundles.LOWERCASE]}
VARIANTS = {
    "isolated": (bundles.ISOLATED_PRE_TOKENIZER, None),
    "words": (bundles.words_pre_tokenizer(None), None),
    "words_clip": (bundles.words_pre_tokenizer(None), CLIP_NORMALIZER),
}


def rejected(directory: Path, edit) -> None:
    bundles.write_bundle(directory, pre_tokenizer=bundles.words_pre_tokenizer(None), end_of_word=True)
    path = directory / "tokenizer.json"
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    edit(tokenizer)
    path.write_text(json.dumps(tokenizer, ensure_ascii=False), encoding="utf-8")
    try:
        table_compiler.compile_bundle(directory, output / "rejected-tables", symbol="rejected")
    except ValueError as error:
        assert "BPE" in str(error) or "suffix" in str(error), error
    else:
        raise AssertionError(f"accepted {directory.name}")


def drop_suffix_token(tokenizer):
    vocab = tokenizer["model"]["vocab"]
    vocab["a<missing>"] = vocab.pop("a</w>")


def prefix(tokenizer):
    tokenizer["model"]["continuing_subword_prefix"] = "##"


rejected(output / "rejected-missing", drop_suffix_token)
rejected(output / "rejected-prefix", prefix)

edge_cases = [
    "",
    "hello",
    "hello hello hellohello",
    "lo l o lol lolo",
    "HELLO Hello h e l l o",
    "he'll hello's hell.",
    "a b c 1 2 3 ! ? ...",
    "A photograph of an astronaut riding a horse",
    "<s>hello</s> <s> hello </s>",
    "\u00e9t\u00e9 \u65e5\u672c \U0001f600 e\u0301",
    "  leading and trailing  ",
]
fragments = ["hello", "hell", "lo", "l", "o", "he", " ", "  ", "\n", "'s", "'ll", "!", "1",
             "\u00e9", "\U0001f600", "<s>", "</s>", "HELLO", "ab"]
generator = random.Random(20261206)
texts = edge_cases + [
    "".join(generator.choice(fragments) for _ in range(generator.randrange(1, 10)))
    for _ in range(2000)
]

cases = bundles.CaseWriter()
symbols = []
generated = output / "generated"
for name, (pre_tokenizer, normalizer) in VARIANTS.items():
    symbol = f"end_of_word_{name}"
    directory = bundles.write_bundle(
        output / "bundles" / name, normalizer=normalizer, pre_tokenizer=pre_tokenizer, end_of_word=True
    )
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
lines += ["  return failures > 100 ? 100 : failures;", "}", ""]
harness = output / "harness.c"
harness.write_text("\n".join(lines), encoding="utf-8", newline="\n")
executable = bundles.compile_harness(
    compiler_path, root, output, [harness, *(generated / name / f"{symbol}.c" for symbol, name in symbols)],
    [generated],
)
result = subprocess.run([str(executable), str(case_path)])
assert result.returncode == 0, f"end-of-word oracle failures: {result.returncode}"
print(f"udontokenizers_end_of_word_oracle=passed models={len(symbols)} texts={len(texts)}")
