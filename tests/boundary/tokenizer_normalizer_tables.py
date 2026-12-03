"""The recorded normalizer tables equal a fresh probe of Hugging Face.

The table compiler embeds the Unicode data of the normalizers it accepts
(NFC, a whitespace Replace and Lowercase): canonical decompositions,
canonical combining classes, primary compositions, lowercase mappings and
the code points of the regex class \\s. They were recorded by probing the
pinned `tokenizers` release, whose normalization data is older than Python's
`unicodedata`. This test probes it again and requires the recording to be
exactly the same. It also checks the compiler's reference normalization,
which the C runtime implements, against `normalize_str` on every code point
alone and on seeded random text.
"""

import importlib.util
from pathlib import Path
import random
import sys

import tokenizers
from tokenizers import Regex, normalizers


root = Path(sys.argv[1]).resolve()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
recorded = compiler.load_normalizer_tables()
assert recorded["tokenizers"] == tokenizers.__version__, (
    recorded["tokenizers"],
    tokenizers.__version__,
)
probed = compiler.probe_normalizer_tables()
for key in ("decompositions", "classes", "compositions", "lowercase", "whitespace"):
    assert probed[key] == recorded[key], f"recorded {key} differ from the probe"

# \s of the Replace normalizer is the split classes' space and newline.
split = compiler.load_split_classes()
spaces = []
for index, (start, value) in enumerate(split["ranges"]):
    end = split["ranges"][index + 1][0] if index + 1 < len(split["ranges"]) else 0x110000
    if compiler.SPLIT_CLASSES[value] in ("space", "newline"):
        spaces.extend(range(start, end))
assert spaces == recorded["whitespace"], "\\s differs from the split classes"

STEPS = {
    "nfc": normalizers.NFC(),
    "whitespace": normalizers.Replace(Regex(r"\s+"), " "),
    "lowercase": normalizers.Lowercase(),
}
COMBINATIONS = (
    ("nfc",),
    ("whitespace",),
    ("lowercase",),
    ("nfc", "whitespace", "lowercase"),
)
tables = compiler.NormalizerTables(recorded)


def reference(steps, text):
    return compiler.normalize_text(
        tables, text, nfc="nfc" in steps, whitespace=" " if "whitespace" in steps else None,
        lowercase="lowercase" in steps,
    )


def oracle(steps, text):
    return normalizers.Sequence([STEPS[step] for step in steps]).normalize_str(text)


checked = 0
for steps in COMBINATIONS:
    for code_point in range(0x110000):
        if 0xD800 <= code_point <= 0xDFFF:
            continue
        character = chr(code_point)
        assert reference(steps, character) == oracle(steps, character), (steps, hex(code_point))
        checked += 1

# Random text over the code points the tables touch, ASCII, spaces and
# Hangul jamo and syllables.
pool = sorted(
    {code_point for code_point, _ in recorded["decompositions"]}
    | {code_point for code_point, _ in recorded["classes"]}
    | {value for triple in recorded["compositions"] for value in triple}
    | {code_point for code_point, _ in recorded["lowercase"]}
    | set(recorded["whitespace"])
    | set(range(0x41, 0x5B))
    | {0x1100, 0x1112, 0x1161, 0x1175, 0x11A7, 0x11A8, 0x11C2, 0xAC00, 0xAC01, 0xD7A3}
)
generator = random.Random(20261203)
for steps in COMBINATIONS:
    for _ in range(40000):
        text = "".join(
            chr(generator.choice(pool)) for _ in range(generator.randrange(1, 9))
        )
        assert reference(steps, text) == oracle(steps, text), (steps, [hex(ord(c)) for c in text])
        checked += 1
print(
    "tokenizer_normalizer_tables=passed "
    f"decompositions={len(recorded['decompositions'])} classes={len(recorded['classes'])} "
    f"compositions={len(recorded['compositions'])} lowercase={len(recorded['lowercase'])} "
    f"whitespace={len(recorded['whitespace'])} checked={checked}"
)
