"""Run the native SD 1.5 pipeline's computation in ONNX Runtime and compare.

usage: python examples/sd/native_pipeline/reference.py --example-dir EXAMPLE
           --native NATIVE --output OUT [--steps 20] [--teacher-steps 3]
           [--threads 8]

NATIVE is the output directory of run_pipeline.py. The reference runs the
same three ONNX graphs of EXAMPLE (sd_text_encoder.onnx, sd_unet.onnx,
sd_vae_decoder.onnx, with their int4 and int8 weights) in ONNX Runtime
without graph optimizations, on the token IDs and the unscaled initial noise
the native pipeline wrote, and the EulerDiscreteScheduler, the guidance and
the decoding in NumPy as diffusers computes them (diffusers itself is not
needed; with torch importable the training sigmas are torch's float32 ones,
as diffusers computes them, otherwise NumPy's).

It writes OUT/image.png and OUT/metrics.json and prints:
- the token IDs against transformers' CLIPTokenizer of the tokenizer files,
  when transformers is importable and --tokenizer is given;
- the hidden states, the schedule and the initial latent against the
  native ones;
- per step, the native latent against the reference latent (both
  trajectories run freely), and for the first --teacher-steps steps the
  UNet's guided noise on the native latent against the native one
  (teacher-forced: the error of one step alone);
- the final latent, and the images (native, reference, and the native
  final latent decoded by ONNX Runtime) as max and mean absolute error and
  PSNR of the 8-bit images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import write_png  # noqa: E402

BATCH = 2
LATENT = (1, 4, 64, 64)
GUIDANCE_SCALE = 7.5
VAE_SCALING_FACTOR = 0.18215


def training_sigmas():
    """((1 - alphas_cumprod) / alphas_cumprod) ** 0.5 of SD 1.5's
    scaled_linear betas, float32 as diffusers computes them."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float32) ** 2
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        return (((1 - alphas_cumprod) / alphas_cumprod) ** 0.5).numpy(), "torch"
    betas = np.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=np.float32) ** 2
    alphas_cumprod = np.cumprod(1.0 - betas, dtype=np.float32)
    return ((1 - alphas_cumprod) / alphas_cumprod) ** 0.5, "numpy"


def schedule(steps):
    """EulerDiscreteScheduler.set_timesteps with "leading" spacing and
    steps_offset 1: the timesteps, the sigmas (float32, a final 0) and
    init_noise_sigma."""
    sigmas, source = training_sigmas()
    ratio = 1000 // steps
    timesteps = (np.arange(0, steps) * ratio).round()[::-1].copy().astype(np.float32) + 1
    chosen = np.interp(timesteps, np.arange(0, len(sigmas)), sigmas)
    chosen = np.concatenate([chosen, [0.0]]).astype(np.float32)
    init_noise_sigma = np.float32((chosen.max() ** 2 + 1) ** 0.5)
    return timesteps, chosen, init_noise_sigma, source


def compare(got, want):
    error = np.abs(got.astype(np.float64) - want.astype(np.float64))
    return {
        "max_abs": float(error.max()),
        "mean_abs": float(error.mean()),
        "max_abs_want": float(np.abs(want).max()),
    }


def psnr(got, want):
    error = np.mean((got.astype(np.float64) - want.astype(np.float64)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255.0**2 / error))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example-dir", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--teacher-steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompt", default="a photograph of an astronaut riding a horse")
    args = parser.parse_args()
    import onnxruntime as ort

    native = args.native.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    start = time.time()

    def report(key, value):
        metrics[key] = value
        print(key, json.dumps(value), f"({time.time() - start:.0f} s)", flush=True)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = args.threads

    def session(name):
        return ort.InferenceSession(
            str(args.example_dir.resolve() / name), options, providers=["CPUExecutionProvider"]
        )

    ids = np.fromfile(native / "token_ids.bin", np.int64).reshape(BATCH, 77)
    if args.tokenizer:
        try:
            from transformers import CLIPTokenizerFast
        except ImportError:
            CLIPTokenizerFast = None
        if CLIPTokenizerFast is not None:
            tokenizer = CLIPTokenizerFast.from_pretrained(str(args.tokenizer))
            want = tokenizer(
                ["", args.prompt], padding="max_length", max_length=77, truncation=True, return_tensors="np"
            ).input_ids
            report("token_ids_equal_transformers", bool((want == ids).all()))
    text_encoder = session("sd_text_encoder.onnx")
    (context,) = text_encoder.run(None, {"input_ids": ids})
    del text_encoder
    native_context = np.fromfile(native / "hidden_states.bin", np.float32).reshape(context.shape)
    report("hidden_states", compare(native_context, context))

    timesteps, sigmas, init_noise_sigma, source = schedule(args.steps)
    native_schedule = (native / "schedule.txt").read_text().split("\n")
    native_sigmas = np.array([float.fromhex(line.split()[1]) for line in native_schedule[: args.steps]], np.float32)
    native_timesteps = np.array([float(line.split()[0]) for line in native_schedule[: args.steps]], np.float32)
    native_init = np.float32(float.fromhex(native_schedule[args.steps].split()[1]))
    report(
        "schedule",
        {
            "sigma_source": source,
            "timesteps_equal": bool((native_timesteps == timesteps).all()),
            "sigmas_max_abs": float(np.abs(native_sigmas - sigmas[: args.steps]).max()),
            "sigmas_max_rel": float((np.abs(native_sigmas - sigmas[: args.steps]) / sigmas[: args.steps]).max()),
            "init_noise_sigma": [float(native_init), float(init_noise_sigma)],
        },
    )

    noise = np.fromfile(native / "noise.bin", np.float32).reshape(LATENT)
    latents = (noise * init_noise_sigma).astype(np.float32)
    report(
        "initial_latent",
        compare(np.fromfile(native / "latent_00.bin", np.float32).reshape(LATENT), latents),
    )
    report(
        "initial_noise_stats",
        {"mean": float(noise.mean()), "std": float(noise.std()), "first": noise.ravel()[:4].tolist()},
    )

    unet = session("sd_unet.onnx")

    def guided(latent, step):
        sigma = sigmas[step]
        scaled = (latent / ((sigma**2 + 1) ** 0.5)).astype(np.float32)
        (prediction,) = unet.run(
            None,
            {
                "sample": np.concatenate([scaled] * BATCH),
                "timestep": np.array([timesteps[step]], np.float32),
                "encoder_hidden_states": context,
            },
        )
        unconditional, conditional = prediction[0:1], prediction[1:2]
        return prediction, unconditional + np.float32(GUIDANCE_SCALE) * (conditional - unconditional)

    def euler(latent, eps, step):
        sigma = sigmas[step]
        original = latent - sigma * eps
        derivative = (latent - original) / sigma
        return (latent + derivative * (sigmas[step + 1] - sigma)).astype(np.float32)

    steps = []
    for step in range(args.steps):
        prediction, eps = guided(latents, step)
        record = {}
        native_prediction = np.fromfile(native / f"noise_pred_{step:02d}.bin", np.float32).reshape(prediction.shape)
        if step == 0:
            record["unet_output_same_input"] = compare(native_prediction, prediction)
        if step < args.teacher_steps:
            native_latent = np.fromfile(native / f"latent_{step:02d}.bin", np.float32).reshape(LATENT)
            teacher_prediction, teacher_eps = guided(native_latent, step)
            record["teacher_unet_output"] = compare(native_prediction, teacher_prediction)
            native_eps = native_prediction[0:1] + np.float32(GUIDANCE_SCALE) * (
                native_prediction[1:2] - native_prediction[0:1]
            )
            record["teacher_guided_noise"] = compare(native_eps, teacher_eps)
        latents = euler(latents, eps, step)
        np.save(output / f"latent_{step + 1:02d}.npy", latents)
        native_latent = np.fromfile(native / f"latent_{step + 1:02d}.bin", np.float32).reshape(LATENT)
        record["latent"] = compare(native_latent, latents)
        steps.append(record)
        report(f"step_{step + 1:02d}", record)
    del unet
    metrics["steps"] = steps

    vae = session("sd_vae_decoder.onnx")
    (image,) = vae.run(None, {"latent": (latents / np.float32(VAE_SCALING_FACTOR)).astype(np.float32)})
    native_latent = np.fromfile(native / f"latent_{args.steps:02d}.bin", np.float32).reshape(LATENT)
    (teacher_image,) = vae.run(None, {"latent": (native_latent / np.float32(VAE_SCALING_FACTOR)).astype(np.float32)})
    native_image = np.fromfile(native / "image.bin", np.float32).reshape(image.shape)
    np.save(output / "image.npy", image)
    reference_pixels = write_png(output / "image.png", image)
    native_pixels = write_png(output / "native_image_rewritten.png", native_image)
    teacher_pixels = write_png(output / "native_latent_decoded_by_ort.png", teacher_image)
    report("final_latent", compare(native_latent, latents))
    report(
        "image",
        dict(compare(native_image, image), psnr_8bit=psnr(native_pixels, reference_pixels)),
    )
    report(
        "image_teacher_vae",
        dict(compare(native_image, teacher_image), psnr_8bit=psnr(native_pixels, teacher_pixels)),
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"reference {output / 'image.png'} written at {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
