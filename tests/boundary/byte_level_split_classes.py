"""The recorded ByteLevel split classes equal a fresh probe of Hugging Face.

The table compiler embeds per-code-point classes and contraction case folds
for the one Split regex it accepts. They were recorded by probing the pinned
`tokenizers` release (Oniguruma, Unicode 16.0); this test probes it again and
requires the recording to be exactly the same.
"""

import importlib.util
from pathlib import Path
import sys

import tokenizers


root = Path(sys.argv[1]).resolve()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")
recorded = compiler.load_split_classes()
assert recorded["tokenizers"] == tokenizers.__version__, (
    recorded["tokenizers"],
    tokenizers.__version__,
)
assert recorded["pattern"] == compiler.BYTE_LEVEL_SPLIT_PATTERN
probed = compiler.probe_split_classes()
assert probed["ranges"] == recorded["ranges"], "split class ranges differ"
assert probed["folds"] == recorded["folds"], "contraction folds differ"
# Spot checks of the classes the scanner depends on.
classes = compiler.SPLIT_CLASSES


def class_of(code_point: int) -> str:
    current = None
    for start, value in recorded["ranges"]:
        if start > code_point:
            break
        current = value
    return classes[current]


for code_point, expected in (
    (0x0A, "newline"),
    (0x0D, "newline"),
    (0x09, "space"),
    (0x20, "space"),
    (0x85, "space"),
    (0x2028, "space"),
    (0x3000, "space"),
    (0x41, "letter"),
    (0x3042, "letter"),
    (0x30FC, "letter"),
    (0x20BB7, "letter"),
    (0xFF11, "number"),
    (0x00B2, "number"),
    (0x27, "other"),
    (0x3001, "other"),
    (0x1F600, "other"),
):
    assert class_of(code_point) == expected, (hex(code_point), class_of(code_point))
assert [0x17F, 1] in recorded["folds"]
print(
    "byte_level_split_classes=passed "
    f"ranges={len(recorded['ranges'])} folds={len(recorded['folds'])}"
)
