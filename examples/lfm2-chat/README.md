# LFM2 chat

A chat with LiquidAI's LFM2.5-1.2B-JP-202606 (the q4 ONNX export) in a
VRChat world, written as one Host C file (`lfm2_chat.c`) and one OpenCL C
kernel (`argmax.cl`). UdonCL compiles the ONNX model, the ByteLevel tokenizer
and the Host into one Unity library whose U# binding is
`UdonclLfm2ChatBinding`. Its exports and their status semantics are those of
the [TinyLlama Chat fixture](../../tests/fixtures/tinyllama-chat/README.md),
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
`lfm2-real-onnx-native` decodes the real q4 graph natively against ONNX
Runtime with the same bindings. `lfm2-chat-unity-library`
(`tests/build/lfm2_chat_unity_library.py`) builds this example against the
installed SDK with the cached model and tokenizer, and fails if the Unity
library stops compiling to Udon assembly; it does not run it.
