# Changelog

All notable changes to this package are recorded here.

## [0.1.0-beta.1] - Unreleased

### Added

- Unity libraries of several ONNX models: the ONNX Host libraries listed in
  `HOST_LIBRARIES` link into one Host whose sessions are created by model
  name, and the manifest lists every model under `onnx_bindings`.
- `udoncl_add_onnx_host_library` compiles several models given by
  `MODEL <name> <model.onnx>` pairs, each with the dimension options after
  it.
- `udonatenNormal_`, ATen `normal_` with the seed and Philox offset of
  PyTorch's CUDA generator: the same values as `torch.randn` on CUDA for
  tensors of up to 16,384 elements.
- One-click Editor import for the packaged C/OpenCL SAXPY artifact,
  including its generated typed U# binding and a ready-to-run U# controller
  attached to its binding prefab.
- One-click Editor import for the packaged ONNX MNIST artifact built from
  `examples/onnx-mnist`, with a U# controller that classifies a hand-drawn
  digit through the generated binding.
- C and OpenCL SAXPY, ONNX MNIST and TinyLlama Chat Package Samples whose U#
  uses only the public generated bindings; the Editor gate compiles each one
  to an Udon program.
- Manifest-validated public buffer semantics and generated named typed U#
  WriteBuffer/ReadBuffer methods that do not expose physical buffer IDs.
- Deferred scene placement for C/OpenCL binding prefabs after their generated
  U# wrapper finishes compiling.
- Initial VPM prerelease packaging for the UdonCL Unity runtime and artifact
  importer.
- Public Unity assets for UdonBLAS, UdonDNN and UdonATen.
- Transaction-safe artifact import with generated Udon programs, shaders,
  materials, textures, and prefabs.
- Generated U# library-instance lifecycle checks for initialization,
  reentrant-call rejection, and explicit disposal.
- An LFM2 Chat Package Sample (`Lfm2Chat`) that chats with LFM2.5-1.2B-JP
  through the binding of the user-built `examples/lfm2-chat` artifact, with
  the conversation sync of the TinyLlama Chat sample at 32768 tokens. A
  serialization always carries every token; the oldest log text is dropped
  to stay within VRChat's 280,496-byte limit.

- `UdonclHostProgramAsset`, the Udon Assembly program asset type of a Host
  program. Its Inspector shows a summary and draws the read-only source, the
  disassembly and the public variables only on request; a refresh assembles
  with the package's heap-sized assembler. Imports create Host programs of
  this type, and the reload finalizer and the next import convert the stock
  `UdonAssemblyProgramAsset` of an earlier import in place, keeping its GUID.

- Texture accessors of public Device buffers in generated bindings:
  `Get<Name>Texture()` returns the buffer's word-packed `RenderTexture`, with
  the constants `<Name>ElementCount`, `<Name>TextureWidth` and
  `<Name>TextureHeight`. `EnsureDeviceBuffersCreated()` is public in a
  binding with public buffers.
- An editor-only Inspector in every generated `binding.cs`: a Host summary,
  a table of the public Device buffers with their textures, and a **Select
  Host program** button, without the binding's serialized arrays.
- A one-click import of the packaged `examples/water-md` artifact
  (**Tools → udoncl → Examples → Import Water MD**).
- A Water MD Package Sample (`WaterMd`) on that artifact. Players melt an
  ice block of 4096 mW water molecules with their hands; a shader draws the molecules from
  `GetParticlesTexture()` and colours them by `GetOrderTexture()`, and the
  temperature grid and the measured liquid fraction are synced, so a late
  joiner pre-melts the cells that melted before.

### Changed

- A binding prefab keeps its Host program's `UdonBehaviour` on the child
  GameObject `Host` instead of its root, so selecting the root no longer
  draws the Host program source inspector. The binding's `program` field
  still references that behaviour.
- The reload finalizer retries a binding whose U# programs UdonSharp has
  not compiled yet, once a second for up to 120 passes, and then warns
  with the reason for each binding it could not finish. It used to skip such
  a binding until the next assembly reload.
- The TinyLlama Chat Package Sample uses the minimal TinyLlama chat example
  (`examples/tinyllama-chat`, binding `UdonclTinyllamaChatBinding`): `OnEnable`
  starts `Initialize`, `Interact` sends a message (`BeginMessage`,
  `ContinueMessage` once per frame, `StartGenerate`) and streams the reply
  with `ReadStreamedText`, and `OnDisable` calls `TryDispose`.
- Every example Host releases its objects in a `dispose` export
  (`TryDispose`), which replaces `shutdown` (`TryShutdown`), the advanced
  TinyLlama Conversation and Chat artifacts included.
- The packaged ONNX MNIST example binds its `image` and `logits` buffers
  through the UdonONNX session API (`udononnxCreateSession`,
  `udononnxBindInput`, `udononnxBindOutput`, `udononnxRun`,
  `udononnxReleaseSession`), which mirrors the ONNX Runtime C API.
- `udononnxCreateSession(context, queue, model, &session)` takes the name
  the build gives the model (`udoncl_add_onnx_host_library(<target> MODEL
  <name> <model.onnx>)`, or the target name for `MODEL <model.onnx>`), a
  compile-time constant, where ONNX Runtime takes a model path.
- The manifest `onnx_binding` describes bounded dynamic dimensions
  (`DIMENSION_BOUNDS`): a dynamic axis is `-1` in the dimensions, with its
  largest extent in `dimension_bounds` and its name in `dimension_names`,
  and `in_place_concats` lists the graph inputs and outputs that may share
  one buffer. A public buffer's `source` names its ONNX tensors in the
  `onnx_tensors` array, which replaces `onnx_tensor`, since one buffer may
  hold both tensors of an in-place Concat.
- The TinyLlama Chat artifact binds its key/value cache through the UdonONNX
  session API: one position per run on a past bounded by the Context
  Capacity, with each layer's past and present in one buffer, so attention
  loads and arithmetic grow with the conversation instead of always covering
  the whole capacity.

### Removed

- The id-based buffer transfers of generated bindings:
  `TryWrite{Float,Int,Long}Buffer`, `StartRead{Float,Int,Long}Buffer` and the
  `deviceBufferIds` table the binding prefab carried. Each named method
  (`TryWrite<Name>`, `StartRead<Name>`) addresses its buffer directly, and the
  old names stay reserved.

- The ONNX Arena Add, ONNX Tiny Llama and ONNX Llama 3.1 8B Host Package
  Samples and the packaged ONNX Arena Add and Tiny Llama example imports,
  which ran on the legacy Python execution-plan runtime. The ONNX MNIST
  example and the TinyLlama Chat sample use the compiled ONNX path instead.
- The execution-plan ONNX runtime: `UdonOnnxRuntimeBehaviour`,
  `UdonOnnxModelAsset` and its Inspector, the package runtime assembly, and the
  import of `onnx_model` / `onnx_execution_plan` artifacts. ONNX models are
  compiled into ordinary UdonCL libraries with generated U# bindings.
- `VRCWrapperGenerator`, the importer's own U# wrapper generator for artifacts
  without `program.binding_source`. `udonclc` writes `binding.cs` for every
  library it can bind, and the importer now rejects an artifact with exports but
  no `binding_source` and asks for a rebuild with the current `udonclc`.
