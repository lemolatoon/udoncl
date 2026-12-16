"""Run the C Host SD pipeline with small ONNX graphs and real tensor dimensions."""

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__" and os.environ.get("UDONCL_RUN_SD_PIPELINE_NATIVE") != "1":
    print("Set UDONCL_RUN_SD_PIPELINE_NATIVE=1 to run the SD pipeline on D3D11 hardware.")
    sys.exit(77)

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper, save

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts import fetch_clip_tokenizer  # noqa: E402
from scripts.native_aot import NativeAOT  # noqa: E402

PROMPT = "a photograph of an astronaut riding a horse"


def make_fixture(root):
    def tensor(name, shape, data_type=TensorProto.FLOAT):
        return helper.make_tensor_value_info(name, data_type, shape)

    def initializer(name, values):
        return numpy_helper.from_array(np.asarray(values), name)

    def write(filename, nodes, inputs, outputs, initializers=()):
        graph = helper.make_graph(nodes, filename, inputs, outputs, initializers)
        model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
        checker.check_model(model)
        save(model, root / filename)

    node = helper.make_node
    # Expand consumes the Cast temporary owned by the text encoder itself.
    write(
        "sd_text_encoder.onnx",
        [node("Cast", ["input_ids"], ["f"], to=TensorProto.FLOAT),
         node("Unsqueeze", ["f", "axis"], ["col"]),
         node("Expand", ["col", "shape"], ["last_hidden_state"])],
        [tensor("input_ids", [2, 77], TensorProto.INT64)],
        [tensor("last_hidden_state", [2, 77, 768])],
        [initializer("axis", [2]), initializer("shape", [2, 77, 768])],
    )
    write(
        "sd_unet.onnx",
        [node("Add", ["sample", "timestep"], ["out"])],
        [tensor("sample", [2, 4, 64, 64]), tensor("timestep", [1]),
         tensor("encoder_hidden_states", [2, 77, 768])],
        [tensor("out", [2, 4, 64, 64])],
    )
    write(
        "sd_vae_decoder.onnx",
        [node("Slice", ["latent", "starts", "ends", "axes"], ["rgb"]),
         node("Resize", ["rgb", "", "scales"], ["sample"], mode="nearest",
              coordinate_transformation_mode="asymmetric", nearest_mode="floor")],
        [tensor("latent", [1, 4, 64, 64])], [tensor("sample", [1, 3, 512, 512])],
        [initializer("starts", [0]), initializer("ends", [3]), initializer("axes", [1]),
         initializer("scales", np.array([1, 1, 8, 8], np.float32))],
    )


def check_outputs(native, reference):
    expected = [[49406, 49407], [49406, 320, 8853, 539, 550, 18376, 6765, 320, 4558, 49407]]
    tokens = np.fromfile(native / "token_ids.bin", dtype="<i8").reshape(2, 77)
    np.testing.assert_array_equal(tokens, [row + [49407] * (77 - len(row)) for row in expected])
    image = np.fromfile(native / "image.bin", dtype="<f4").reshape(1, 3, 512, 512)
    np.testing.assert_array_equal(image, np.load(reference / "image.npy"))
    metrics = json.loads((reference / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["schedule"]["timesteps_equal"], metrics["schedule"]
    assert metrics["schedule"]["sigmas_max_abs"] == 0.0, metrics["schedule"]
    assert metrics["schedule"]["init_noise_sigma"][0] == metrics["schedule"]["init_noise_sigma"][1]
    assert all(metrics[name]["max_abs"] == 0.0 for name in
               ("hidden_states", "initial_latent", "final_latent", "image", "image_teacher_vae")), metrics
    assert all(step["max_abs"] == 0.0 for step in metrics["step_01"].values()), metrics["step_01"]
    assert (native / "image.png").read_bytes() == (reference / "image.png").read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer-cache", type=Path, default=fetch_clip_tokenizer.default_cache())
    args = parser.parse_args()
    output = args.output.resolve()
    models, native, reference = (output / directory for directory in ("sdk-fixture", "run", "reference"))
    models.mkdir(parents=True, exist_ok=True)
    tokenizer = fetch_clip_tokenizer.ensure(args.tokenizer_cache, offline=True).resolve()
    (models / "CMakeCache.txt").write_text(f"UDONCL_SD_TOKENIZER_DIRECTORY:PATH={tokenizer}\n", encoding="utf-8")
    make_fixture(models)
    commands = ROOT / "examples/sd/native_pipeline"
    aot = NativeAOT(args.build, 900)
    aot.run_logged(
        [sys.executable, commands / "run_pipeline.py", "--build-dir", args.build,
         "--example-dir", models, "--output", native, "--steps", 1, "--prompt", PROMPT],
        output / "cli.log",
    )
    aot.run_logged(
        [sys.executable, commands / "reference.py", "--example-dir", models,
         "--native", native, "--output", reference, "--steps", 1, "--teacher-steps", 1],
        output / "reference.log",
    )
    check_outputs(native, reference)
    return 0


if __name__ == "__main__":
    sys.exit(main())
