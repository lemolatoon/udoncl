# LFM2 chat

A chat with LiquidAI's LFM2.5-1.2B-JP-202606 (the q4 ONNX export) in a
VRChat world, with one Host C file (`lfm2_chat.c`) and a greedy token selector
in either OpenCL C (`argmax.cl`) or Triton (`argmax.py`). UdonCL compiles the
ONNX model, the ByteLevel tokenizer
and the Host into one Unity library whose U# binding is
`UdonclLfm2ChatBinding`. Its exports and their status semantics are those of
the [TinyLlama Chat fixture](../../tests/infrastructure/fixtures/tinyllama-chat/README.md),
so a U# behaviour drives it the same way.

## Build

Download and verify the pinned model and tokenizer, then configure this
directory like any UdonCL CMake project:

```sh
python scripts/fetch_lfm2_onnx.py
python scripts/fetch_lfm2_tokenizer.py
cmake -S examples/lfm2-chat -B build-lfm2 -G Ninja \
  -DCMAKE_PREFIX_PATH=<UdonCL SDK> \
  -DUDONCL_LFM2_ONNX_MODEL=<model_q4.onnx> \
  -DUDONCL_LFM2_TOKENIZER_DIRECTORY=<tokenizer directory>
cmake --build build-lfm2 --target lfm2-chat
```

The fetch scripts print the paths; `model_q4.onnx_data` stays next to
`model_q4.onnx`. The artifact is `build-lfm2/udoncl/lfm2-chat/artifact`;
import it with **Tools > udoncl > Import Artifacts...**, which installs the
program under `Assets/udoncl-generated/lfm2_chat`. The **LFM2 Chat**
Package Sample (`Lfm2Chat`) chats through it, one conversation shared by the
players of an instance.

Two cache variables shape the artifact:

| Variable | Default | Meaning |
| --- | --- | --- |
| `UDONCL_LFM2_CONTEXT_CAPACITY` | 32768 | Tokens one conversation holds (2 to 32768) |
| `UDONCL_LFM2_MAX_NEW_TOKENS` | 32 | Most tokens of one reply |

The capacity bounds the model's past (`DIMENSION_BOUNDS
past_sequence_length=<capacity - 1>`, with `DIMENSION_ALIASES
total_sequence_length=past_sequence_length+1` for the attention mask and the
presents) and is compiled into the Host as `LFM2_CAPACITY`. LFM2.5-1.2B was
trained on 32768 positions. At the full capacity the KV cache takes 768 MiB
of VRAM (6 attention layers, K and V, 64 MiB each).

### Triton device kernels

The build uses a [Triton-enabled UdonCL SDK](../../scripts/triton/README.md)
and Ninja. Set `UDONCL_SDK` to the installed compiler component and
`UDONCL_LLVM` to the pinned LLVM SDK directory. The Host and ONNX build
requires Python 3.12 or later. The Triton frontend uses a separate Python
environment with Triton 3.9.0. Run these commands from the repository root.

```sh
python3 -m venv "$PWD/.deps/lfm2-triton-python"
triton_python="$PWD/.deps/lfm2-triton-python/bin/python"
"$triton_python" -m pip install triton==3.9.0
model=$(python3 scripts/fetch_lfm2_onnx.py)
tokenizer=$(python3 scripts/fetch_lfm2_tokenizer.py)
cmake -S examples/lfm2-chat -B build-lfm2-triton -G Ninja \
  -DCMAKE_PREFIX_PATH="$UDONCL_SDK" \
  -DUDONCL_CLANG_EXECUTABLE="$UDONCL_LLVM/bin/clang" \
  -DUDONCL_LLVM_LINK_EXECUTABLE="$UDONCL_LLVM/bin/llvm-link" \
  -DUDONCL_LFM2_ONNX_MODEL="$model" \
  -DUDONCL_LFM2_TOKENIZER_DIRECTORY="$tokenizer" \
  -DUDONCL_TRITON_PYTHON_EXECUTABLE="$triton_python" \
  -DUDONCL_LFM2_TRITON=ON
cmake --build build-lfm2-triton --target lfm2-chat
python3 scripts/validate_lfm2_chat_artifact.py \
  build-lfm2-triton/udoncl/lfm2-chat/artifact --triton-argmax --triton-rms-norm
```

For a Windows SDK, create the Triton Python environment in WSL. In PowerShell,
set `UDONCL_SDK` and `UDONCL_LLVM` as environment variables with Windows paths
and set `$tritonPython` to the interpreter's absolute path in WSL. This
example uses an Ubuntu distribution and already cached model assets.

```powershell
$model = python scripts/fetch_lfm2_onnx.py --offline
$tokenizer = python scripts/fetch_lfm2_tokenizer.py --offline
cmake -S examples/lfm2-chat -B build-lfm2-triton -G Ninja `
  "-DCMAKE_PREFIX_PATH=$env:UDONCL_SDK" `
  "-DUDONCL_CLANG_EXECUTABLE=$env:UDONCL_LLVM/bin/clang.exe" `
  "-DUDONCL_LLVM_LINK_EXECUTABLE=$env:UDONCL_LLVM/bin/llvm-link.exe" `
  "-DUDONCL_LFM2_ONNX_MODEL=$model" `
  "-DUDONCL_LFM2_TOKENIZER_DIRECTORY=$tokenizer" `
  '-DUDONCL_TRITON_WSL_DISTRIBUTION=Ubuntu' `
  "-DUDONCL_TRITON_PYTHON_EXECUTABLE=$tritonPython" `
  '-DUDONCL_LFM2_TRITON=ON'
cmake --build build-lfm2-triton --target lfm2-chat
```

CMake exports and lowers the two RMSNorm kernels while configuring the model
and builds the greedy token selector with the chat artifact.

#### Pre-lowered device MLIR

The Host runs ArgMax on the model's current logits to select every reply token.
The Triton kernel scans the tokenizer's 64,400 scores, skips the model's padding,
and keeps the lowest token ID on a tie. To supply pre-lowered kernels, export
TTIR with the pinned Triton Python frontend and lower it with the SDK.

```sh
python scripts/triton/export_ttir.py examples/lfm2-chat/argmax.py \
  --kernel-name lfm2_argmax_triton --signature '*fp32,*i32' \
  --num-warps 1 --output argmax.ttir
udoncl-opt argmax.ttir \
  '--vrc-lower-triton-to-gather=buffer-sizes=65536,1 program-grid=1,1,1' \
  --canonicalize -o argmax.mlir
```

Add `-DUDONCL_LFM2_TRITON_ARGMAX_MLIR=<absolute path to argmax.mlir>` to the
example's CMake configure command. The existing Host dispatch uses that compiled
kernel on the same Device buffers as the model.

For the pinned two-turn Unity gate, pass `--lfm2-triton-argmax-mlir argmax.mlir`
to `scripts/tinyllama_gates.py build --targets lfm2-chat`, then run the usual
`lfm2chat` gate with the resulting build directory.

To validate all three Python-built kernels with the same two-turn gate, reuse
the generated Device MLIR from `build-lfm2-triton`. The gate builds the
committed example and validates it against the pinned conversation oracle.
Use separate output directories for the build and isolated Unity run.

```sh
python scripts/tinyllama_gates.py build --commit HEAD \
  --out build/lfm2-triton-gate --targets lfm2-chat \
  --lfm2-triton-argmax-mlir build-lfm2-triton/udoncl-triton/lfm2_argmax/device.mlir \
  --lfm2-triton-rms-norm-mlir \
    build-lfm2-triton/udoncl-triton/lfm2_rms_norm_reduce/device.mlir \
    build-lfm2-triton/udoncl-triton/lfm2_rms_norm_finalize/device.mlir
python scripts/tinyllama_gates.py run --artifacts build/lfm2-triton-gate \
  --gates lfm2chat --out build/lfm2-triton-gate-run
```

The optional Triton RMSNorm variant implements the weighted, 2,048-element
hidden-state normalization inside the model. Its reduction writes 32 partial
sums of squares, and its finalization writes the normalized row using the
model's weights and epsilon. Build both kernels from `rms_norm.py` using the
same export and lowering commands as above with these arguments.

| Kernel | Triton signature | Buffer sizes | Program grid |
| --- | --- | --- | --- |
| `rms_norm_square_sum` | `*fp32,*fp32,64` | `2048,32` | `32,1,1` |
| `rms_norm_weighted` | `*fp32,*fp32,*fp32,*fp32,fp32,2048,32` | `2048,32,2048,2048` | `2048,1,1` |

Set `UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR` and
`UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR` to the resulting MLIR files. The
compiler selects this pair for compatible private single-row normalizations.

## Exports

| C export | U# method | What it does |
| --- | --- | --- |
| `initialize()` | `StartInitialize` | Creates the OpenCL objects, the model session and the ArgMax kernel, and starts a new conversation |
| `begin_message(text)` | `TryBeginMessage(text)` | Starts tokenizing the next user message |
| `continue_message()` | `TryContinueMessage` | Tokenizes a bounded slice: 1 while work is pending, 0 once the message is ready, -status on failure |
| `generate()` | `StartGenerate` | Runs the message one token per run, then replies greedily until `<\|im_end\|>` or the reply limit |
| `read_streamed_text(destination, offset)` | `TryReadStreamedText` | Copies the reply text that is final so far (UTF-16 code units, one per `int`); also while `Generate` runs |
| `read_generated_tokens(destination)` | `TryReadGeneratedTokens` | Copies the token IDs of the last reply |
| `read_conversation_tokens(destination)` | `TryReadConversationTokens` | Copies the committed history of the conversation; returns its length or -status |
| `restore_conversation(tokens, count)` | `StartRestoreConversation` | Continues the conversation from a committed history, one token per run; `count` 0 starts a new one |
| `dispose()` | `TryDispose` | Releases everything; `Initialize` may run again |

The exports return a `udononnxStatus_t` (0 is success), except where the
table says otherwise.

## How it works

- **One token per run.** The model is specialized to `batch_size=1` and
  `sequence_length=1`; every `udononnxRun` computes one position `t` from
  `input_ids`, `position_ids` and an all-ones `attention_mask` of `t + 1`
  positions. The message runs token by token, then the reply: the ArgMax
  kernel selects the next token from the logits, the Host reads that one
  word back and runs it at the next position. There is no batched prefill.
- **Two kinds of layers.** Of the 16 layers, 6 (2, 5, 8, 10, 12, 14) are
  attention layers and 10 are short-convolution layers.
- **KV cache in place.** Each attention layer keeps its K and V in one
  buffer of the whole capacity. A run binds the past at `t` rows and the
  present at `t + 1` rows of the same buffer, so it writes only its own row
  (in-place Concat).
- **Conv state copied.** Each conv layer's state (`[1, 2048, 3]`, the last
  three positions of its channels) has a `past_conv` and a `present_conv`
  buffer, bound once in `Initialize`. After every run the Host copies the
  present into the past with `clEnqueueCopyBuffer` (24 KiB per layer).
  Swapping the two buffers instead would rebind 20 tensors per run for no
  gain; the copy keeps every conv binding fixed. `Initialize` zeroes the
  past.
- **Greedy decoding.** The logits are 65536 wide, but the tokenizer has
  64400 token IDs; the ArgMax only considers those, ties to the lowest ID.
- **Chat template.** The first message is BOS (`<|startoftext|>`) followed
  by the template's `<|im_start|>user ... <|im_end|>` turn and the
  `<|im_start|>assistant` generation prompt; there is no system prompt. A
  reply ends with `<|im_end|>` (EOS, ID 7). A later message continues after
  the previous reply: the reply's last token, which no run computed, runs
  first, followed by `<|im_end|>` when the reply was cut off.
- **Conversation sync.** The *committed history* is every token that ran,
  followed by the tokens that close the last reply. `ReadConversationTokens`
  copies it; `RestoreConversation` on another Host rebuilds that Host's
  state from it. Unlike TinyLlama's KV cache, the conv state cannot be
  rewound: a history that starts with every token the Host ran continues
  from there and runs only the rest, and any other history (shorter, or one
  that differs) zeroes the conv state and replays from position 0 (up to
  32768 runs). Only token IDs travel.
- **Text.** The ByteLevel tokenizer tables and the chat template are
  compiled from the tokenizer files at build time (UdonTokenizers). The
  encoder holds the longest text the tokenizer supports (32767 UTF-8 bytes
  and added tokens), independent of the capacity. A long message is spread
  over several `ContinueMessage` calls. The reply is decoded while it is
  generated; `ReadStreamedText` holds back the bytes of a character split
  over several tokens until its last byte arrives.

## Limits

- A message that does not fit the rest of the capacity, or that exceeds the
  encoder's 32767 symbols, fails with `CAPACITY_EXCEEDED` (13) and leaves
  the conversation unchanged; a reply ends early once the capacity is full.
  Its history no longer fits the capacity either: `ReadConversationTokens`
  then fails with `CAPACITY_EXCEEDED`.
- `RestoreConversation` rejects a history beyond the capacity with
  `CAPACITY_EXCEEDED` and a token outside the 64400 token IDs with
  `INVALID_VALUE` (1), leaving the conversation unchanged. A successful
  restore drops a message that was tokenized but not generated, and the last
  reply's text and tokens.
- After a failed `Generate` or `RestoreConversation`, only `Dispose` and
  `Initialize` recover.
- Each graph tensor is bound from one export: the token, its position, the
  logits and the conv state in `initialize`, the mask and the KV cache in
  every run.

## Capture intermediate activations

A Unity exhibit can configure the pinned model with
`-DUDONCL_LFM2_CAPTURE_DISPATCH_SITES="0;87;170;264;358;360"` to add GPU
capture points after the embedding, layers 4, 8, 12, and 16, and final
RMSNorm. These indices refer to the generated per-site materials. Verify
the mapping against the artifact after any model or lowering change. The
default build adds no capture instructions.

The Host exports `__udoncl_capture_dispatch_material` and one
`__udoncl_capture_dispatch_target_<site>` render texture slot per selected
site. Set these to a capture material and separate initialized render
textures before setting `__udoncl_capture_dispatch_enabled` to true. Each
configured site Blits its just-written output through this material before
the next Host operation can reuse the buffer. The supplied shader reads
the dispatch output as `_MainTex`. Disable capture when the snapshots
should be held. This adds no CPU readback.

## Tests

`lfm2-chat-host` (`tests/boundary/lfm2_chat_host.py`) runs `lfm2_chat.c`
natively against a fake OpenCL and UdonONNX session with the real tokenizer
tables and the real ArgMax kernel, and checks every export against Hugging
Face `tokenizers` and the chat template, including the conv state copies,
both restore paths and the ArgMax over the first 64400 logits.
The focused `lfm2-real-onnx-native` test decodes the real q4 graph natively
and compares all logits against CPU ONNX Runtime. Enable it with
`cmake --preset udoncl -DUDONCL_ENABLE_LFM2_LOGIT_ORACLE=ON` and run
`ctest --preset udoncl -R '^lfm2-real-onnx-native$'` after building the
compiler. `lfm2-chat-unity-library`
(`tests/infrastructure/lfm2_chat_unity_library.py`) builds this example against the
installed SDK with the cached model and tokenizer, and fails if the Unity
library stops compiling to Udon assembly; it does not run it.
