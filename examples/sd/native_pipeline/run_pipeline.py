"""Generate an image with the native SD 1.5 pipeline on the GPU.

usage: python examples/sd/native_pipeline/run_pipeline.py --build-dir BUILD
           --example-dir EXAMPLE --output OUT [--seed 42] [--steps 20]
           [--prompt TEXT] [--timeout-hours 4]
           [--texel-format rgba32_float]

BUILD is the UdonCL build tree configured with
UDONCL_SD_TOKENIZER_DIRECTORY, which builds tests/sd-pipeline-native (the
Host C of sd_pipeline.c with the UdonONNX runtime, natively). EXAMPLE is an
examples/sd build tree configured with the VAE, UNet and text encoder
weights and the tokenizer, whose ONNX Host library sd_pipeline_models holds
the three models (text_encoder, unet, vae). The prompt must be the
tokenizer's ASCII.

The generated Create and Run of each model become model files
(tests/boundary/onnx_native_models.py) and sd-pipeline-native runs the
pipeline on them: the synthesized and the library kernels of the models
draw on the native D3D11 renderer of the hardware adapter
(UDONCL_NATIVE_D3D11_DEVICE is "hardware" or "hardware:NAME"; WARP is
refused as in run_native.py) from the HLSL their Unity build gets, in the
texel format of the SD Unity libraries (rgba32_float, examples/sd) unless
--texel-format names another; with UDONCL_NATIVE_LIBRARY_GPU=0 the library
kernels run as their CPU builds. OUT receives the model files, the
program's outputs (sd_pipeline_main.c) and image.png: (x + 1) / 2 of the
decoded image, clamped to [0, 1] and rounded to 8 bits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/boundary"))

MODELS = (
    ("text_encoder", "sd_text_encoder.onnx"),
    ("unet", "sd_unet.onnx"),
    ("vae", "sd_vae_decoder.onnx"),
)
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

    from onnx_native_harness import Harness, hardware_device
    from onnx_native_models import write_model

    try:
        device = hardware_device()
    except RuntimeError as error:
        parser.exit(2, f"run_pipeline.py: {error}\n")
    if not args.prompt.isascii():
        parser.error("the prompt must be ASCII")
    build = args.build_dir.resolve()
    suffix = ".exe" if sys.platform == "win32" else ""
    program = build / f"tests/sd-pipeline-native{suffix}"
    if not program.is_file():
        parser.error(f"{program} is missing: configure the build with UDONCL_SD_TOKENIZER_DIRECTORY")
    library = args.example_dir.resolve() / "udoncl-onnx/sd_pipeline_models"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    harness = Harness(
        build / f"tools/vrccl/udonclc{suffix}",
        build / f"tools/vrc-opt/udoncl-opt{suffix}",
        build / f"tools/onnx-frontend/udoncl-onnx-frontend{suffix}",
        build / f"tests/onnx-host-trace{suffix}",
        output,
        device=device,
        texel_format=args.texel_format,
    )
    start = time.time()
    files = []
    for index, (name, onnx_name) in enumerate(MODELS):
        path = output / f"{name}.model"
        commands = write_model(
            harness,
            name,
            library / name / "host.mlir",
            library / name / "static-tensors",
            args.example_dir.resolve() / onnx_name,
            (index + 1) << 24,
            path,
        )
        print(f"{name}: {commands} Run commands, recorded at {time.time() - start:.1f} s", flush=True)
        files.append(path)
    command = [str(program), *map(str, files), str(output), str(args.seed), str(args.steps), args.prompt]
    with open(output / "pipeline.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=harness.environment
        )
        try:
            deadline = time.time() + args.timeout_hours * 3600
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if time.time() > deadline:
                    raise subprocess.TimeoutExpired(command, args.timeout_hours * 3600)
            status = process.wait(timeout=max(1.0, deadline - time.time()))
        except BaseException:
            process.kill()
            process.wait()
            raise
    if status != 0:
        sys.exit(f"sd-pipeline-native exited with {status}")
    import numpy as np

    image = np.fromfile(output / "image.bin", np.float32).reshape(1, 3, 512, 512)
    if not np.isfinite(image).all():
        sys.exit("the image is not finite")
    write_png(output / "image.png", image)
    print(f"image {output / 'image.png'} written at {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
