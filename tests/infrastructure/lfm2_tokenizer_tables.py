import importlib.util
import json
from pathlib import Path
import sys


root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = load("fetch_lfm2_tokenizer", root / "scripts/fetch_lfm2_tokenizer.py")
compiler = load("compile_tokenizer_tables", root / "scripts/compile_tokenizer_tables.py")

bundle = fetch.ensure(fetch.default_cache())
first = output / "first"
second = output / "second"
compiler.compile_bundle(bundle, first, symbol="lfm2_tokenizer")
compiler.compile_bundle(bundle, second, symbol="lfm2_tokenizer")

for name in ("lfm2_tokenizer.h", "lfm2_tokenizer.c", "manifest.json"):
    assert (first / name).read_bytes() == (second / name).read_bytes(), name

manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
assert manifest["mode"] == "byte_level"
assert manifest["vocab_count"] == 64_400
assert manifest["merge_count"] == 63_683
assert manifest["byte_token_count"] == 256
assert manifest["special_token_ids"] == {"bos": 1, "eos": 7}
assert len(manifest["added_tokens"]) == 507
normalized = sorted(
    (token["id"], token["content"]) for token in manifest["added_tokens"] if token["normalized"]
)
assert normalized == [(64011, "Mathias"), (64014, "python")], normalized
assert sorted(
    token["id"] for token in manifest["added_tokens"] if not token["special"]
) == [10, 11, 64011, 64014]
assert manifest["pre_tokenizer"]["class_range_count"] == 1_613
assert manifest["pre_tokenizer"]["fold_count"] == 17
# 63,683 merge ranks take 16 bits of the 31-bit merge queue key, which caps one
# encode at 2^15 - 1 pre-merge symbols regardless of the context capacity.
assert manifest["max_encoder_symbols"] == 32_767
assert manifest["chat_template"] == {
    "bos": True,
    "omits_empty_first_system": True,
    "roles": {
        role: [f"<|im_start|>{role}\n", "<|im_end|>\n"]
        for role in ("system", "user", "assistant")
    },
    "generation_prompt": "<|im_start|>assistant\n",
}, manifest["chat_template"]
header = (first / "lfm2_tokenizer.h").read_text(encoding="utf-8")
assert "#define LFM2_TOKENIZER_VOCAB_COUNT 64400\n" in header
assert "#define LFM2_TOKENIZER_MAX_ENCODER_SYMBOLS 32767\n" in header
print(
    "lfm2_tokenizer_tables=passed "
    f"vocab={manifest['vocab_count']} merges={manifest['merge_count']} "
    f"class_ranges={manifest['pre_tokenizer']['class_range_count']}"
)
