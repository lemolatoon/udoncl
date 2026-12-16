"""Generate an image with the native SD 1.5 pipeline on the GPU.

usage: python examples/sd/native_pipeline/run_pipeline.py --build-dir BUILD
           --example-dir EXAMPLE --output OUT [--seed 42] [--steps 20]
           [--prompt TEXT] [--timeout-hours 4]
           [--texel-format rgba32_float]

BUILD supplies the compiler, pinned LLVM and the Native runtime. EXAMPLE is
an examples/sd build tree configured with the VAE, UNet, text encoder and
CLIP tokenizer, whose existing ONNX models are reused.

The ordinary SD Host C and all three models compile together into one
Native artifact under OUT. Clang AOT links it to the file I/O main. The
Device kernels run on the D3D11 hardware adapter
(UDONCL_NATIVE_D3D11_DEVICE is "hardware" or "hardware:NAME"). PROMPT must
be ASCII. OUT receives the pipeline's binary outputs and image.png.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.native_aot import NativeAOT, SUFFIX, hardware_device, read_cmake_cache  # noqa: E402

DEFAULT_PROMPT = "a photograph of an astronaut riding a horse"


def write_png(path, image):
    """Writes the NCHW float `image` (1 x 3 x H x W in [-1, 1], a NumPy
    array) as an 8-bit RGB PNG of (x + 1) / 2 clamped to [0, 1]."""
    import numpy as np

    pixels = np.clip((image[0].transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)
    pixels = np.round(pixels * 255.0).astype(np.uint8)
    height, width, _ = pixels.shape
    rows = b"".join(b"\0" + pixels[row].tobytes() for row in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--example-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--timeout-hours", type=float, default=4.0)
    parser.add_argument("--texel-format", choices=("rgba32_float", "rgba8_unorm"), default="rgba32_float")
    args = parser.parse_args()

    if not args.prompt.isascii() or "\0" in args.prompt or len(args.prompt) > 1024:
        parser.error("the prompt must be up to 1024 ASCII characters")
    if not 1 <= args.steps <= 50:
        parser.error("--steps must be between 1 and 50")
    if not math.isfinite(args.timeout_hours) or args.timeout_hours <= 0:
        parser.error("--timeout-hours must be positive and finite")
    output = args.output.resolve()
    source = Path(__file__).resolve().parent
    start = time.monotonic()
    try:
        native = NativeAOT(args.build_dir, args.timeout_hours * 3600, device=hardware_device())
        example = args.example_dir.resolve()
        tokenizer = read_cmake_cache(example).get("UDONCL_SD_TOKENIZER_DIRECTORY")
        tokenizer = tokenizer or native.cache.get("UDONCL_SD_TOKENIZER_DIRECTORY")
        if not tokenizer or not (Path(tokenizer) / "tokenizer.json").is_file():
            raise ValueError("configure the example with UDONCL_SD_TOKENIZER_DIRECTORY")
        build = output / "native-build"
        native.configure(
            source, build, f"-DUDONCL_SD_MODEL_DIRECTORY={example}",
            f"-DUDONCL_SD_TOKENIZER_DIRECTORY={tokenizer}",
            f"-DUDONCL_SD_NATIVE_TEXEL_FORMAT={args.texel_format}",
            f"-DUDONLIBC_LINK_LIBRARY={native.build / 'libraries/udonlibc/udonlibc.mlirbc'}",
        )
        artifact = native.build_target(build, "sd-pipeline-native")
        program = native.link(
            artifact, source / "sd_pipeline_main.c", output / f"sd-pipeline-native{SUFFIX}",
            includes=(ROOT / "libraries/udononnxruntime/include", ROOT / "third_party/OpenCL-Headers"),
        )
        native.run_logged(
            [program, artifact, output, args.seed, args.steps, args.prompt],
            output / "pipeline.log",
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"run_pipeline.py: {error}\n")
    import numpy as np

    image = np.fromfile(output / "image.bin", np.float32).reshape(1, 3, 512, 512)
    if not np.isfinite(image).all():
        sys.exit("the image is not finite")
    write_png(output / "image.png", image)
    print(f"image {output / 'image.png'} written at {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
