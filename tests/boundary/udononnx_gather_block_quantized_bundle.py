"""Lower the GatherBlockQuantized kernel to a Unity Device bundle.

udononnx_gather_block_quantized_q4 reads one index, one packed data word,
one zero point word and one scale per output word. The bundle must be
accepted for the library capacities and the LFM2 embedding, emit exactly
those Loads, and be rejected when a declared input capacity cannot hold the
proven index range.
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


compiler, clang, output = sys.argv[1:]
output = Path(output)
output.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2]
device_ir = output / "reindex.ll"


def run(command, expect_success=True):
    result = subprocess.run(
        [str(value) for value in command],
        text=True,
        capture_output=True,
        timeout=300,
    )
    if expect_success:
        assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result


run(
    [
        clang,
        "-target",
        "spir-unknown-unknown",
        "-x",
        "cl",
        "-cl-std=CL1.2",
        "-cl-kernel-arg-info",
        "-O0",
        "-Xclang",
        "-disable-O0-optnone",
        "-fomit-frame-pointer",
        "-ffp-contract=off",
        "-S",
        "-emit-llvm",
        root / "libraries/udononnxoperators/device/reindex.cl",
        "-o",
        device_ir,
    ]
)


def config(words, columns, rows, input_words):
    return {
        "schema_version": 1,
        "profile": "gather-f32",
        "words": 16384,
        "kernel": "udononnx_gather_block_quantized_q4",
        "kernel_id": 251,
        "input_words": input_words,
        "argument_bounds": [
            {"index": 5, "min": 1, "max": words},
            {"index": 6, "min": 32, "max": columns},
            {"index": 7, "min": 1, "max": rows},
        ],
        "argument_kinds": ["buffer"] * 5 + ["i32"] * 3,
        "global_size": [16384, 1, 1],
        "local_size": [1, 1, 1],
        "global_offset": [0, 0, 0],
    }


def lower(name, kernel_config, expect_success=True):
    config_path = output / f"{name}.json"
    config_path.write_text(json.dumps(kernel_config), encoding="utf-8")
    bundle = output / name
    if bundle.exists():
        shutil.rmtree(bundle)
    result = run(
        [compiler, "--emit-native-device-bundle", config_path, "--device-llvm", device_ir, "-o", bundle],
        expect_success,
    )
    return bundle, result


def capacities(words, columns, rows):
    blocks = columns // 32
    return [2 * words // 32, rows * columns // 8, rows * blocks, (rows * ((blocks + 1) // 2) + 3) // 4]


accepted = []
# The library contract (DescribeUnityDeviceKernels) and the LFM2 embedding
# (65536 rows of 2048 columns, one token).
for name, (words, columns, rows) in {"library": (16384, 8192, 65536), "lfm2": (2048, 2048, 65536)}.items():
    bundle, _ = lower(name, config(words, columns, rows, capacities(words, columns, rows)))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    kernel = manifest["device"]["kernels"][0]
    assert kernel["name"] == "udononnx_gather_block_quantized_q4"
    assert [argument["access"] for argument in kernel["args"][:5]] == ["read"] * 4 + ["write"]
    hlsl = (bundle / "kernels/kernel_251.hlsl").read_text(encoding="utf-8")
    loads = len(re.findall(r"[.]Load[(]", hlsl))
    assert loads == 5, loads
    accepted.append(f"{name}:loads={loads}")

# A packed table one word short of rows * columns / 8 must be rejected.
short = capacities(2048, 2048, 65536)
short[1] -= 1
_, rejected = lower("short-data", config(2048, 2048, 65536, short), False)
assert rejected.returncode != 0, rejected.stdout
assert "buffer index bounds are not proven within the declared extent for argument 1" in rejected.stderr, rejected.stderr
print("gather_block_quantized_bundle=" + " ".join(accepted) + " short_data=rejected")
