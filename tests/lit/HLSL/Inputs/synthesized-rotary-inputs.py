"""Create variants of the rotary package inputs for lit."""

import json
from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
valid = {
    "schema_version": 1,
    "profile": "gather-f32",
    "kernel": "synthesized_rotary",
    "kernel_id": 300,
    "words": 131072,
    "global_size": [8192, 16, 1],
    "local_size": [1, 1, 1],
    "global_offset": [0, 0, 0],
    "input_words": [256, 64, 64],
    "argument_bounds": [{"index": 4, "min": 0, "max": 256}],
}
variants = {
    "ok": {},
    "grid": {"words": 65536, "global_size": [8192, 8, 1]},
    "pitch": {"input_words": [256, 64, 32]},
    "bounds": {"argument_bounds": [{"index": 4, "min": 0, "max": 512}]},
    "name": {"kernel": "missing"},
    "forged": {"argument_bounds": [{"index": 4, "min": 0, "max": 257}]},
}
for name, options in variants.items():
    (output / (name + ".json")).write_text(json.dumps(valid | options),
                                           encoding="utf-8")
(output / "forged.mlir").write_text(
    source.read_text(encoding="utf-8")
    .replace("max = 256 : i32", "max = 257 : i32")
    .replace("vrc.profile", "vrc.gather_proven, vrc.profile"),
    encoding="utf-8",
)
