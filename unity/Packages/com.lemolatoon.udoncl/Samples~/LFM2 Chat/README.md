# LFM2 Chat

`Lfm2Chat` chats in Japanese with LiquidAI's LFM2.5-1.2B-JP through
`UdonclLfm2ChatBinding`, the generated U# binding of the LFM2 chat example
([`examples/lfm2-chat`](https://github.com/lemolatoon/udoncl/tree/master/examples/lfm2-chat)).
Its one Host C file applies the chat template, tokenizes the messages, runs
the model on the GPU and decodes the reply, which the sample streams to the
Console (and an optional UI **Log Text**) while it is generated. Every player
of an instance shares one conversation.

The binding has the exports of the TinyLlama chat example, so this sample is
the **TinyLlama Chat** sample with the LFM2 binding, a capacity of 32768
tokens and a log that fits VRChat's serialization limit (see below). The
sample follows the lifecycle of every UdonCL example:

- `OnEnable` starts `Initialize` one frame later.
- `Interact` sends **User Text** (see below).
- `OnDisable` calls `TryDispose`, which releases the model; the shared
  conversation stays.

## Sharing the conversation

The behaviour uses `BehaviourSyncMode.Manual` and syncs three fields: the
conversation's committed history (`conversationTokens`, at most 32768 token
IDs, from `TryReadConversationTokens`), its text log (`conversationLog`), and
a `busy` flag. The model state itself (a KV cache of up to 768 MiB and the
conv states) is never synced; the player who sends a message rebuilds it from
the tokens and generates the reply on their own GPU:

1. `Send` (from `Interact`) does nothing while `busy` is set: another player's
   reply is being generated.
2. It takes ownership (`Networking.SetOwner`), sets `busy` and serializes it.
3. `StartRestoreConversation` restores the synced history into this player's
   Host. When the history extends what the Host already ran, only the rest
   runs, so the player who sent the last message restores almost nothing.
   Any other history (a player who never sent one, or one whose Host holds a
   different conversation) replays from the first token, one model run per
   token: up to 32768 runs for a full conversation.
4. `TryBeginMessage`, `TryContinueMessage` once per frame until it returns 0,
   then `StartGenerate`; `TryReadStreamedText` reads the reply while it is
   generated.
5. Once the reply is complete, `TryReadConversationTokens` reads the new
   history. The sample stores it and the extended log, clears `busy` and calls
   `RequestSerialization` once.

The other players never run their Host for a message: `OnDeserialization`
shows the synced log. If the player generating a reply leaves, the next owner
clears `busy` (`OnOwnershipTransferred`); the reply is dropped and the last
synced history stays. A failed step also drops the reply. **Clear** (call
`Clear`, for example from a UI button) syncs an empty history and log, so the
next message starts a new conversation. Alone in an instance, the sample
behaves as a plain chat: every message continues the same conversation.

### Serialization limit

VRChat sends at most 280,496 bytes in one Manual serialization. The tokens
always go complete (4 bytes each, 131,072 bytes for a full conversation), so
before it serializes, the sample drops the oldest text of the log until the
log fits next to them: it counts 3 bytes per UTF-16 code unit (the most one
takes as UTF-8) and keeps 1024 bytes for the rest. A long conversation then
shows only its newest turns, starting at a line; the tokens, and therefore
the model's state, are never cut. `OnPostSerialization` logs an error if a
serialization fails anyway.

A conversation holds 32768 tokens. A message that does not fit fails with
ONNX status 13 (`CAPACITY_EXCEEDED`); a reply that fills the conversation is
shown to its sender but not synced. Clear starts over.

Real multi-player sync is checked by hand only. The automated `lfm2chat` gate
covers the Host side (it reads the history after the first turn, disposes,
initializes and restores it, and the second turn's reply must match the
oracle) and compiles this sample, but no test runs two VRChat clients.

## Setup

The model is too large to ship with the package, so there is no one-click
import. Build the `lfm2-chat` artifact (about 0.8 GB) from the real model and
tokenizer as described in `examples/lfm2-chat/README.md`, then:

1. Import its `artifact` directory with **Tools → udoncl → Import
   Artifacts...** and choose **Add after Compile** to place the
   `UdonclLfm2ChatBinding` prefab in the scene.
2. Add `Lfm2Chat` to a GameObject and assign the `UdonclLfm2ChatBinding`
   scene instance to its **Binding** field. Edit **User Text** as you like,
   and optionally assign a UI `Text` to **Log Text**.
3. Enter Play Mode and interact with the object to send **User Text**; the
   reply is logged to the Console. Interact again to send the next turn of
   the same conversation. To try the sync, build and test the world with two
   clients (**Build & Test** with a client count of 2) and send from either.
