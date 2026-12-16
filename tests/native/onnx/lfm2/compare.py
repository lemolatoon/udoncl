"""Compare every logit of 28 compiled LFM2 chat steps with ONNX Runtime.

The installed-model inputs are the usual pinned checkpoint and tokenizer. The
capturing Host compiles the actual example's token runner and greedy Device
selector from SPIR32, and Clang links its Native artifact for file I/O. Run this
opt-in check on hardware with enough space for the full model and shader cache.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts import fetch_lfm2_onnx, fetch_lfm2_tokenizer
from scripts.native_aot import NativeAOT, SUFFIX

PROMPT = [1, 6, 6423, 708, 55217, 1262, 3939, 1425, 7, 708, 6, 64015, 708]
REPLY = [55217, 1262, 3939, 1425, 8668, 5710, 30480, 27269, 12080, 2513, 4778,
         19854, 1190, 14836, 1687, 10391]
VOCAB = 65536
LOGIT_TOLERANCE = 1e-3


def ort_logits(model, sequence, external_data=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    if external_data is not None:
        options.add_session_config_entry(
            "session.model_external_initializers_file_folder_path", str(external_data)
        )
    reference = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    state = {}
    for item in reference.get_inputs():
        if item.name.startswith("past_conv"):
            state[item.name] = np.zeros((1, 2048, 3), np.float32)
        elif item.name.startswith("past_key_values"):
            state[item.name] = np.zeros((1, 8, 0, 64), np.float32)
    names = [item.name for item in reference.get_outputs()]
    rows = []
    for step, token in enumerate(sequence):
        feed = dict(state)
        feed["input_ids"] = np.array([[token]], np.int64)
        feed["attention_mask"] = np.ones((1, step + 1), np.int64)
        feed["position_ids"] = np.array([[step]], np.int64)
        results = dict(zip(names, reference.run(names, feed)))
        for name in state:
            state[name] = results[
                name.replace("past_conv", "present_conv") if name.startswith("past_conv")
                else name.replace("past_key_values", "present")
            ]
        rows.append(results["logits"][0, -1])
    return np.stack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-cache", type=Path, default=fetch_lfm2_onnx.default_cache())
    parser.add_argument("--tokenizer-cache", type=Path, default=fetch_lfm2_tokenizer.default_cache())
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--triton-argmax-mlir", type=Path)
    parser.add_argument("--rms-norm-device-variant", type=Path, nargs=2)
    parser.add_argument("--capacity", type=int, default=32768)
    args = parser.parse_args()
    if args.capacity < len(PROMPT + REPLY) or args.capacity > 32768:
        parser.error("capacity must hold all 29 tokens and be at most 32768")
    sequence = PROMPT + REPLY[:-1]
    started = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_path = fetch_lfm2_onnx.ensure(args.model_cache, offline=args.offline)
    tokenizer = fetch_lfm2_tokenizer.ensure(args.tokenizer_cache, offline=args.offline)
    device = args.device or ("hardware" if sys.platform == "win32" else None)
    native_aot = NativeAOT(args.build, 2400, device=device)
    build = output / "build"
    variants = {
        "UDONCL_LFM2_TRITON_ARGMAX_MLIR": "",
        "UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR": "",
        "UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR": "",
    }
    if args.triton_argmax_mlir:
        variants["UDONCL_LFM2_TRITON_ARGMAX_MLIR"] = args.triton_argmax_mlir.resolve()
    if args.rms_norm_device_variant:
        reduce, finalize = args.rms_norm_device_variant
        variants["UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR"] = reduce.resolve()
        variants["UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR"] = finalize.resolve()
    native_aot.configure(
        ROOT / "examples/lfm2-chat", build,
        f"-DUDONCL_LFM2_ONNX_MODEL={model_path.resolve()}",
        f"-DUDONCL_LFM2_TOKENIZER_DIRECTORY={tokenizer.resolve()}",
        f"-DUDONCL_LFM2_CONTEXT_CAPACITY={args.capacity}",
        f"-DUDONCL_LFM2_MAX_NEW_TOKENS={min(32, args.capacity)}",
        f"-D_UDONCL_LFM2_LOGIT_HOST={Path(__file__).resolve().with_name('host.c')}",
        *(f"-D{name}={value}" for name, value in variants.items()),
    )
    artifact = native_aot.build_target(build, "lfm2-chat")
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    pairs = manifest["onnx_binding"]["in_place_concats"]
    if len(pairs) != 12 or any(pair["axis"] != 2 for pair in pairs):
        raise RuntimeError(f"unexpected in-place KV bindings {pairs}")
    shaders = (artifact / "kernels").glob("*.hlsl")
    if not any("discard;" in shader.read_text(encoding="utf-8") for shader in shaders):
        raise RuntimeError("no partial-write shader for the in-place KV caches")
    executable = native_aot.link(
        artifact, Path(__file__).with_name("main.c"), output / f"lfm2-logits{SUFFIX}",
    )
    prompts = output / "tokens.bin"
    result = output / "logits.bin"
    np.asarray([
        (token, int(step >= len(PROMPT)),
         REPLY[step + 1 - len(PROMPT)] if step >= len(PROMPT) - 1 else -1)
        for step, token in enumerate(sequence)
    ], dtype="<i4").tofile(prompts)
    native_aot.run_logged([executable, artifact, prompts, result], output / "native.log")
    native = np.fromfile(result, dtype="<f4")
    if native.size != len(sequence) * VOCAB or not np.isfinite(native).all():
        raise RuntimeError(f"bad Native logits length or values ({native.size})")
    native = native.reshape(len(sequence), VOCAB)
    compare_logits(native, model_path, sequence, started)


def compare_logits(native, model_path, sequence, started):
    shipped = ort_logits(str(model_path), sequence)
    full = onnx.load(str(model_path), load_external_data=False)
    for node in full.graph.node:
        if node.op_type == "MatMulNBits":
            for attribute in node.attribute:
                if attribute.name == "accuracy_level":
                    attribute.i = 0
    floating = ort_logits(full.SerializeToString(), sequence, model_path.resolve().parent)
    del full

    first = len(PROMPT) - 1
    for name, logits_ in (("native", native), ("ort-acc4", shipped), ("ort-fp32", floating)):
        if not np.isfinite(logits_).all():
            raise RuntimeError(f"{name} contains nonfinite logits")
        tokens = np.argmax(logits_[first:], axis=-1).tolist()
        if tokens != REPLY:
            raise RuntimeError(f"{name} selected {tokens}, expected {REPLY}")
    to_float = np.abs(native - floating).max(axis=-1)
    to_shipped = np.abs(native - shipped).max(axis=-1)
    float_to_shipped = np.abs(floating - shipped).max(axis=-1)
    margins = [float(np.sort(row)[-1] - np.sort(row)[-2]) for row in native[first:]]
    print("max |native - ORT fp32| per run: " + " ".join(f"{value:.3g}" for value in to_float))
    print("max |native - ORT acc4| per run: " + " ".join(f"{value:.3g}" for value in to_shipped))
    print("max |ORT fp32 - ORT acc4| per run: " + " ".join(f"{value:.3g}" for value in float_to_shipped))
    print(f"smallest top-2 margin of the reply: {min(margins):.3g}")
    if to_float.max() > LOGIT_TOLERANCE:
        raise RuntimeError(f"maximum error {to_float.max()} exceeds {LOGIT_TOLERANCE}")
    print(
        f"lfm2_real_onnx=passed runs={len(sequence)} reply_tokens={len(REPLY)} "
        f"max_logit_error_fp32={to_float.max():.3g} max_logit_error_acc4={to_shipped.max():.3g} "
        f"seconds={time.perf_counter() - started:.0f}"
    )


if __name__ == '__main__':
    main()
