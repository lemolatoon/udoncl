"""Lower the wide and deep strided-batched SGEMM variants to Unity bundles.

udonblas_arena_sgemm_strided_batched_wide launches 8192 x 128 words and
udonblas_arena_sgemm_strided_batched_deep reduces K <= 32768 in 512 rolled
chunks of 64 lanes. Both must be accepted for their library contracts (the
attention of a 32768-token context), emit the loops and Loads of the large
kernel whose body they share, and be rejected when an operand texture is
too small for the proven index range.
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
device_ir = output / "arena_sgemm.ll"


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
        root / "libraries/udonblas/device/arena_sgemm.cl",
        "-o",
        device_ir,
    ]
)


def config(kernel, kernel_id, rows, outputs, k, input_words):
    return {
        "schema_version": 1,
        "profile": "gather-f32",
        "words": 8192 * rows,
        "kernel": kernel,
        "kernel_id": kernel_id,
        "input_words": input_words,
        "argument_bounds": [
            {"index": 3, "min": 1, "max": outputs},
            {"index": 4, "min": 1, "max": outputs},
            {"index": 5, "min": 1, "max": k},
            {"index": 6, "min": 0, "max": 67108864},
            {"index": 7, "min": 0, "max": 67108864},
            {"index": 8, "min": 1, "max": outputs},
            {"index": 9, "min": 1, "max": outputs},
            {"index": 10, "min": 0, "max": 1},
            {"index": 11, "min": 0, "max": 1},
        ],
        "argument_kinds": ["buffer"] * 3 + ["i32"] * 9 + ["f32"],
        "global_size": [8192, rows, 1],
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


accepted = []
shapes = {}
# The library contracts of DescribeUnityDeviceKernels (ids 249, 252 and
# 253); the variants keep the large kernel's loops and Loads.
for name, kernel, kernel_id, rows, outputs, k in [
    ("large", "udonblas_arena_sgemm_strided_batched_large", 249, 16, 131072, 8192),
    ("wide", "udonblas_arena_sgemm_strided_batched_wide", 252, 128, 1048576, 8192),
    ("deep", "udonblas_arena_sgemm_strided_batched_deep", 253, 16, 131072, 32768),
]:
    bundle, _ = lower(name, config(kernel, kernel_id, rows, outputs, k, [67108864, 67108864]))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    device_kernel = manifest["device"]["kernels"][0]
    assert device_kernel["name"] == kernel
    assert device_kernel["global_size"] == [8192, rows, 1]
    hlsl = (bundle / f"kernels/kernel_{kernel_id}.hlsl").read_text(encoding="utf-8")
    shape = (hlsl.count("[loop]"), hlsl.count("[unroll]"), len(re.findall(r"[.]Load[(]", hlsl)))
    shapes[name] = shape
    assert shape == shapes["large"], (name, shape, shapes["large"])
    accepted.append(f"{name}:loops={shape[0]},loads={shape[2]}")

# An operand texture smaller than the proven address range is rejected.
_, rejected = lower(
    "short-deep",
    config("udonblas_arena_sgemm_strided_batched_deep", 253, 16, 131072, 32768, [67108864, 65536]),
    False,
)
assert rejected.returncode != 0, rejected.stdout
assert "buffer index bounds are not proven within the declared extent for argument 1" in rejected.stderr, rejected.stderr
print("arena_sgemm_variants_bundle=" + " ".join(accepted) + " short_operand=rejected")
