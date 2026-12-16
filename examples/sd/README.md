# SD 1.5 VAE decoder

The Stable Diffusion 1.5 VAE decoder (diffusers' `AutoencoderKL.decode`:
`post_quant_conv` and the `Decoder`) in a VRChat world, written as one Host
C file (`sd_vae.c`). UdonCL compiles the decoder graph and the Host into one
Unity library whose U# binding is `UdonclSdVaeBinding`; every operator runs
on the Device.

## Build

Download and verify the pinned weights, then configure this directory like
any UdonCL CMake project:

```sh
python scripts/fetch_sd15_vae.py
cmake -S examples/sd -B build-sd -G Ninja \
  -DCMAKE_PREFIX_PATH=<UdonCL SDK> \
  -DUDONCL_SD_VAE_WEIGHTS=<diffusion_pytorch_model.safetensors>
cmake --build build-sd --target sd-vae
```

The fetch script prints the path of the fp32 VAE weights of
`stable-diffusion-v1-5/stable-diffusion-v1-5` (pinned revision and SHA-256).
At configure time `generate_vae_onnx.py` writes the decoder graph from them
(opset 17, the operators PyTorch's export uses, without torch) and the fixed
latent the Host writes (`sd_latent.h`). By default every convolution and
linear weight is stored as int8 with one float32 scale per output channel
and read through an ONNX `DequantizeLinear`, as a weight-only QDQ export
does: the artifact keeps the 49.5 million weights as bytes, and each run
dequantizes them on the Device into the float32 weights the convolutions
read. The artifact is
`build-sd/udoncl/sd-vae/artifact`; import it with **Tools > udoncl > Import
Artifacts...**, which installs the program under
`Assets/udoncl-generated/sd_vae`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `UDONCL_SD_VAE_WEIGHTS` | (required) | The VAE safetensors file |
| `UDONCL_SD_LATENT_SIDE` | 64 | Latent extent; the image side is eight times larger |
| `UDONCL_SD_VAE_WEIGHT_TYPE` | `int8` | Stored type of the convolution and linear weights: `int8` (symmetric per output channel) or `float32` |

## Use

| Export | Meaning |
| --- | --- |
| `initialize` | Creates the session, binds `latent` and `sample`, and writes the fixed latent |
| `run` | Decodes `latent` into `sample`; returns once the run is enqueued |
| `dispose` | Releases the session and the buffers |

`latent` is `1 x 4 x side x side`: the latent already divided by the scaling
factor 0.18215, as diffusers passes it to `vae.decode`. The fixed latent is
N(0, 1) samples of a seeded splitmix64 stream (see `generate_vae_onnx.py`);
`TryWriteLatent` replaces it before `run`. `sample` is the NCHW image
`1 x 3 x 8 side x 8 side` in [-1, 1]. Read it with `StartReadSample`, or show
it with a material of `display.shader` whose `_Sample` is
`GetSampleTexture()`: the shader maps each channel to (x + 1) / 2.

`GetSampleTexture()` is `SampleTextureWidth` texels wide with four words per
texel, so word `w` is component `w % 4` of texel `w / 4`; the shader reads
the width from the texture. At 512 x 512 the largest activation (256
channels after the last upsampling) is 67108864 words; the weights are 49.5
million bytes as int8 and 49.5 million words as float32.

## UNet step

With `-DUDONCL_SD_UNET_WEIGHTS=<diffusion_pytorch_model.fp16.safetensors>`
(`python scripts/fetch_sd15_weights.py unet`) the project also builds
`sd-unet`: one denoising step of the SD 1.5 UNet in `sd_unet.c`, whose U#
binding is `UdonclSdUnetBinding` (program `sd_unet`).
`generate_unet_onnx.py` writes the UNet graph at configure time from the
fp16 weights (the operators of PyTorch's opset 17 export, without torch;
it needs NumPy) for batch 2 (the conditional and unconditional halves of
classifier-free guidance) at `UDONCL_SD_LATENT_SIDE`.
`UDONCL_SD_UNET_WEIGHT_TYPE` stores its convolution and linear weights as
`int4` by default: signed int4 (opset 21) with one float32 scale per block
of 32 input channels, read through a blocked `DequantizeLinear`, except
conv_in and conv_out, which stay int8 per output channel; about 0.54 GB
instead of 0.86 GB as int8 (`int8`) or 3.4 GB as `float32`.

| Export | Meaning |
| --- | --- |
| `initialize` | Creates the session, binds `sample`, `timestep`, `context` and `noise`, and writes the fixed inputs |
| `run` | Predicts the noise of the bound inputs; returns once the run is enqueued |
| `dispose` | Releases the session and the buffers |

`sample` is `2 x 4 x side x side`, `timestep` one word (981 after
initialize), `context` the encoder hidden states `2 x 77 x 768`, and
`noise` the predicted noise of the shape of `sample`. The fixed inputs
continue the latent stream of the VAE example (`sd_unet_inputs.h`).
Self-attention at a 64 x 64 latent has scores of 268435456 words; the
compiler computes them in chunks of four (batch, head) pairs, each one
Device buffer.

## Text encoder

With `-DUDONCL_SD_TEXT_ENCODER_WEIGHTS=<model.fp16.safetensors>`
(`python scripts/fetch_sd15_weights.py text_encoder`) and
`-DUDONCL_SD_TOKENIZER_DIRECTORY=<CLIP tokenizer>`
(`python scripts/fetch_clip_tokenizer.py`) the project also builds
`sd-text-encoder`: the CLIP ViT-L/14 text encoder in `sd_text_encoder.c`,
whose U# binding is `UdonclSdTextEncoderBinding` (program
`sd_text_encoder`). The Host tokenizes the empty prompt and
`UDONCL_SD_PROMPT` with the CLIP tokenizer of UdonTokenizers, compiled from
the tokenizer files (`clip_tokenizer.h`), as diffusers does: BOS, the text,
EOS, truncated and padded with the pad token to 77 tokens. The encoder
returns `last_hidden_state` for both, the `context` of the UNet step.
`generate_text_encoder_onnx.py` writes transformers' `CLIPTextModel` at
configure time (NumPy only); `UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE` stores its
linear weights as `int4` by default (blocks of 32 input channels, as the
UNet's), `int8` or `float32`. The embeddings and LayerNorm parameters stay
float32.

| Export | Meaning |
| --- | --- |
| `initialize` | Creates the session, binds `input_ids` and `hidden_states`, and begins tokenizing |
| `tokenize` | Does a bounded slice of tokenizer work on the Host; returns 1 while work is pending, 0 once the token IDs are ready, or -status |
| `run` | Uploads the token IDs to `input_ids` and encodes them; returns once the run is enqueued |
| `read_token_ids` | Copies the 2 x 77 token IDs to an `int[]`; returns their number or -status |
| `dispose` | Releases the session and the buffers |

`input_ids` is int64 `2 x 77` (row 0 the empty prompt, row 1 the prompt)
and `hidden_states` float32 `2 x 77 x 768`.

## Native runs

The optional `SdVaeTest.DecodesTheFullPinnedImage` Native test runs the
original VAE C Host and decodes the fixed 64×64 latent. It compares all
512×512 image channels with CPU ONNX Runtime and checks that the synchronous
and asynchronous outputs are bitwise identical. With
`UDONCL_ENABLE_NATIVE_ONNX_TESTS=ON`, these commands run the test on the Windows
hardware adapter.

```powershell
python scripts/fetch_sd15_vae.py
cmake --build build/udoncl --target native-onnx-test
$env:UDONCL_RUN_SD_VAE_NATIVE = '1'
$env:UDONCL_NATIVE_D3D11_DEVICE = 'hardware'
ctest --test-dir build/udoncl --output-on-failure -R SdVaeTest.DecodesTheFullPinnedImage
```

`run_native.py` compiles a generated or exported model with the tools of a
build tree and runs it once natively against a NumPy reference (for
example ONNX Runtime's output):

```text
python examples/sd/run_native.py unet.onnx --build-dir build --output out     --input sample=sample.npy --input timestep=timestep.npy     --input encoder_hidden_states=context.npy --reference ort.npy
```

A full-width model at its real size does not finish on the WARP software
device that CTest uses, so this runner always takes the hardware D3D11
adapter (`UDONCL_NATIVE_D3D11_DEVICE=hardware`; `hardware:NAME` picks an
adapter by name). It refuses WARP and fails, rather than falling back,
when no hardware adapter exists. The SD tests in CTest need no GPU.

## Native pipeline

`native_pipeline/` runs the whole pipeline natively on the GPU: diffusers'
StableDiffusionPipeline with EulerDiscreteScheduler (scaled_linear betas,
"leading" spacing, steps_offset 1), 20 steps and classifier-free guidance
at 7.5 by default. The Native runner links the text encoder, UNet and VAE
as three UdonONNX sessions in one SDK artifact. The Host tokenizes the empty prompt and the
prompt with UdonTokenizers, draws the initial latent with
`udonatenNormal_` (PyTorch's CUDA generator, seed 42 by default), runs the
scheduler and the guidance in float arithmetic and decodes latent /
0.18215.

Configure the example build with `UDONCL_SD_TOKENIZER_DIRECTORY` and
build its ONNX models before running the pipeline. `run_pipeline.py` builds
one Native artifact containing the ordinary C Host and all three models,
using the SDK and compiler from `--build-dir`. Clang links the compiled
Host to the native executable, which runs on the hardware D3D11 adapter
and writes the scheduler results and `image.png` to `--output`.
`reference.py` runs the same graphs in ONNX Runtime and the scheduler in
NumPy on the program's token IDs and
initial noise and compares every step:

```text
python examples/sd/native_pipeline/run_pipeline.py --build-dir build \
    --example-dir build-sd --output out/native
python examples/sd/native_pipeline/reference.py --example-dir build-sd \
    --native out/native --output out/reference
```

The opt-in `sd-native-pipeline-smoke` regression generates three small ONNX
graphs with the example's actual tensor shapes. It compares one complete
pipeline step and its decoded image with ONNX Runtime and NumPy. On Windows
with the Native compiler and runtime built, run it on D3D11 hardware with
these commands.

```powershell
python scripts/fetch_clip_tokenizer.py
$env:UDONCL_RUN_SD_PIPELINE_NATIVE = '1'
ctest --preset udoncl -R '^sd-native-pipeline-smoke$'
```
