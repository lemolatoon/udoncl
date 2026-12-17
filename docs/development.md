# Developing UdonCL

This guide is for people who change UdonCL itself: the compiler, runtime
libraries, Unity package, examples, or tests. The [README](../README.md) covers
the minimal compiler build for users; this file collects the full developer
setup, dependency layout, toolchain details, and the commit validation service.
Repository rules for agents and contributors are in [AGENTS.md](../AGENTS.md).

## Python requirements

Install every pinned Python requirement set before configuring:

```text
python -m pip install -r scripts/requirements-llvm.txt
python -m pip install -r scripts/requirements-onnx.txt
python -m pip install -r scripts/requirements-format.txt
python -m pip install -r scripts/requirements-test.txt
```

## Full toolchain and fixture setup

Install the pinned toolchains and model fixtures before configuring UdonCL:

```text
python scripts/install_llvm.py
python scripts/install_llvm.py --check
python scripts/install_onnx_mlir.py --jobs 2
python scripts/install_onnx_mlir.py --check
python scripts/install_triton.py --jobs 2
python scripts/install_triton.py --check
python scripts/fetch_tinyllama_onnx.py
python scripts/fetch_tinyllama_tokenizer.py
cmake --preset udoncl -DUDONCL_ENABLE_TRITON=ON
python scripts/build.py
ctest --preset udoncl
```

Once installed, subsequent builds only need configure, build, and test.
`make` alone configures and builds the project; `make test` builds and runs all
CTests.

### TinyLlama model and tokenizer fixtures

`python scripts/fetch_tinyllama_onnx.py` downloads the pinned TinyLlama ONNX
model fixture. The TinyLlama tokenizer command
(`python scripts/fetch_tinyllama_tokenizer.py`) verifies and atomically caches
the pinned `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json`, and
`special_tokens_map.json` in `.deps/models`. To inspect the generated C tables
directly:

```text
python scripts/compile_tokenizer_tables.py <printed-tokenizer-directory> --output build/tinyllama-tokenizer-tables
```

Projects normally generate and link those tables through the public
`udontokenizers_add_huggingface_model` CMake API described in the README.

### LFM2.5-1.2B-JP model and tokenizer fixtures

`python scripts/fetch_lfm2_onnx.py` downloads the pinned
`LiquidAI/LFM2.5-1.2B-JP-202606-ONNX` `onnx/model_q4.onnx` graph together with
its `model_q4.onnx_data` external-data file. Both are verified and published
atomically into one `.deps/models/sha256/<graph-sha256>` directory, so the
weights sit next to the graph under the filename it references.
`python scripts/fetch_lfm2_tokenizer.py` caches the pinned `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`, `config.json`, and
`generation_config.json`. Both commands accept `--cache` and `--offline` and
honor `UDONCL_MODEL_CACHE`. See `docs/dependencies.md` for the model license.
The same table compiler handles the LFM2 ByteLevel tokenizer:

```text
python scripts/compile_tokenizer_tables.py <printed-lfm2-tokenizer-directory> --output build/lfm2-tokenizer-tables --symbol lfm2_tokenizer
```

Its Split pre-tokenizer uses `scripts/tokenizer_split_classes.json`, the
per-code-point classes and contraction case folds recorded from the pinned
`tokenizers` release. The `byte-level-split-classes` test probes the
installed `tokenizers` again and fails if they differ; after a deliberate
`tokenizers` upgrade, re-record them with
`python scripts/compile_tokenizer_tables.py --probe-split-classes`.
The same classes drive the word Split of CLIP-style tokenizers
(`'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`, Removed with
invert); the `udontokenizers-words-oracle` test compares its pieces and
token IDs with `tokenizers` on every code point.
Likewise `scripts/tokenizer_normalizer_tables.json` records the Unicode data
of the NFC, `Replace(\s+)` and Lowercase normalizers (canonical
decompositions, combining classes, compositions, lowercase mappings and the
`\s` code points) probed from the pinned `tokenizers`, whose normalization
data is older than Python's `unicodedata`; the `tokenizer-normalizer-tables`
test probes it again and checks the compiler's reference normalization on
every code point, and `--probe-normalizer-tables` re-records it. The
`lfm2-tokenizer-*` and `udontokenizers-cmake-byte-level` tests compare the
generated tables with `tokenizers` and jinja2, like the TinyLlama ones.

The full per-step logit comparison uses the pinned graph and CPU ONNX Runtime.
Enable this focused test when you need to check all 65,536 logits of the
28-token decode against the oracle.

```text
cmake --preset udoncl -DUDONCL_ENABLE_LFM2_LOGIT_ORACLE=ON
python scripts/build.py
ctest --preset udoncl -R '^lfm2-real-onnx-native$'
```

### CLIP ViT-L/14 tokenizer fixture

`python scripts/fetch_clip_tokenizer.py` caches the pinned
`openai/clip-vit-large-patch14` `tokenizer.json`, `tokenizer_config.json` and
`special_tokens_map.json` (the tokenizer of the Stable Diffusion 1.5 text
encoder) together with the `tokenizer/` files of
`stable-diffusion-v1-5/stable-diffusion-v1-5` that the SD 1.5 pipeline loads,
as `sd15_*`. It publishes the bundle only when the SD 1.5 vocabulary, merges,
special tokens, padding token and `model_max_length` equal those of
`tokenizer.json`. It accepts `--cache` and `--offline` and honors
`UDONCL_MODEL_CACHE`.

## Dependency and build directory layout

The repository keeps installed dependencies separate from build products:

- `.deps/llvm23` is the verified LLVM/MLIR/Clang SDK.
- `.deps/onnx-mlir` is the single supported installed ONNX-MLIR SDK prefix.
  It contains headers and libraries for protobuf import, the ONNX dialect, and
  the required upstream ONNX transforms. It contains no UdonCL-specific pass or
  compiler tool. The repository-built internal ONNX frontend owns import,
  shape specialization, upstream transforms, and every UdonCL semantic pass.
- `.deps/onnx-mlir-src` is a disposable checkout managed by the installer.
- `.deps/triton` is the installed Triton dialect SDK. The installer builds it
  against the pinned LLVM SDK and uses `.deps/triton-src` for upstream source.
- `.deps/models` contains checksum-addressed downloaded model fixtures.
- `build/onnx-mlir` contains ONNX-MLIR intermediate build products.
- `build/triton-sdk` contains Triton intermediate build products.
- `build/udoncl` contains UdonCL build and test products.

## ONNX-MLIR SDK prefix

Do not combine tools from older prefixes. In particular,
`.deps/onnx-mlir-complete` is not a supported discovery location. The ONNX-MLIR
installer validates an immutable receipt and does not overwrite an existing
prefix. Rebuild this dependency only when the pinned ONNX-MLIR revision,
upstream compatibility patches, or SDK packaging schema changes. Changes to
repo-owned UdonCL passes require only rebuilding UdonCL. To replace an obsolete
tool-only prefix with the dialect SDK prefix, remove only that installed prefix:

```powershell
Remove-Item -LiteralPath .\.deps\onnx-mlir -Recurse -Force
python scripts/install_onnx_mlir.py --jobs 2
python scripts/install_onnx_mlir.py --check
cmake --fresh --preset udoncl
```

The installer resets its disposable source checkout to the pinned ONNX-MLIR
commit, reapplies the complete locked patch stack, and publishes the three
verified executables together. `--jobs 2` is recommended on developer machines
to bound peak memory use. Use `cmake --fresh --preset udoncl` after replacing a
toolchain so an older CMake program path cannot survive in the cache.

## Prebuilt LLVM SDK

LLVM, MLIR and Clang are pinned together to **23.1.4** (commit recorded in
[cmake/llvm-lock.json](../cmake/llvm-lock.json)).

The prebuilt installer verifies pinned SHA256 checksums and installs into
`.deps/llvm23`; it never builds LLVM. Linux uses the official LLVM SDK archive.
Windows uses the community [Portable MLIR Toolchain](https://github.com/munich-quantum-software/portable-mlir-toolchain/releases/tag/2026.10.28)
Release/noassert SDK and supplements it with only `clang.exe` and Clang resource
files from the official LLVM archive. All LLVM/MLIR headers, libraries and CMake
packages come from the same SDK; official LLVM link libraries are not overlaid.
Download URLs and checksums are recorded in `cmake/llvm-lock.json`.

On Ubuntu, install the SDK's system libraries (the `apt-get` command in the
README prerequisites) before configuring.

### Manual SDKs, separate prefixes, and source builds

Existing SDK directories are never overwritten. A manually installed SDK such as
an older checkout can be checked with `python scripts/install_llvm.py --check`;
to install separately, use `--prefix path/to/new-sdk` and pass that path as
`VRC_LLVM_ROOT`. Repeating an installer-managed installation reuses its receipt.
For macOS, unsupported prebuilt hosts, or a source SDK with assertions, run
`python scripts/build_llvm.py` instead of the two installer commands.
That source build checks out the commit recorded in the lock; it is an explicit
local alternative and is not run by CI.

### CI LLVM SDK cache

CI caches the verified, installed LLVM/MLIR SDK (`.deps/llvm23`) separately for
each OS image and architecture. The key includes the archive lock, installer and
extraction dependency. A cache miss downloads and extracts the locked archives;
CI never falls back to compiling LLVM. Verified SDKs are saved before project
configure/build/tests, so a later project failure does not discard them. Downloaded
archives are removed after installation to save runner disk space. Cache hits
validate required SDK components and the install receipt before configuring.

## LLVM discovery and configuring without presets

CMake automatically prefers the repository-local SDK, including when
configuring without presets:

```text
cmake -S . -B build/udoncl -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/udoncl
ctest --test-dir build/udoncl --output-on-failure
```

Discovery order is an explicit `VRC_LLVM_ROOT`, then `.deps/llvm23`, then system
LLVM (only if the local directory does not exist). LLVM and MLIR are selected
from the same prefix. A local SDK overrides stale `LLVM_DIR` / `MLIR_DIR` cache
entries; an incomplete local SDK fails with a diagnostic instead of falling
back to system packages. Configure output prints both selected package paths.

To use another complete 23.1.4 installation explicitly:

```text
cmake --preset udoncl -DVRC_LLVM_ROOT="path/to/llvm"
cmake --build --preset udoncl
ctest --preset udoncl
```

To return to automatic repository-local discovery, configure with
`-DVRC_LLVM_ROOT:PATH=`. Use `cmake --fresh --preset udoncl` to clear all cached
settings when changing compilers or toolchains (then supply any desired root).
`CMAKE_PREFIX_PATH` alone does not override an available repository-local SDK.
LLVM and MLIR must come from the same build, architecture and C++ runtime.
No system-wide LLVM installation is required. On Windows, use the
DLL MSVC runtime (`/MD`) for both LLVM and this project. Paths with spaces are
supported. Windows native execution is covered by CI and the local Visual
Studio 2026 validation recorded in [validation.md](validation.md).

## Editor setup (clangd)

CMake emits `build/udoncl/compile_commands.json` for clangd. The checked-in
`.clangd` points to that directory on all hosts. Run configure and build once
so TableGen-generated headers also exist. With a custom build directory, set
clangd's `--compile-commands-dir` to that directory. If clangd selects a different
system C++ installation than the build compiler, allow querying the compiler
with `--query-driver=/absolute/path/to/compiler` in your editor's clangd arguments.
For example, this Linux host needs `--query-driver=/usr/bin/c++` to discover GCC
15 headers instead of an incomplete GCC 16 installation. On Windows, launch the
editor from the Developer PowerShell so clangd inherits the MSVC include paths.

## Native fragment execution and build parallelism

The standard preset builds and registers native fragment execution by default.
On Linux this requires Vulkan, Mesa's software renderer and glslang as listed
in the README prerequisites; Windows uses D3D11. `scripts/build.py` remains
available for automation that needs an explicit process-aware parallel job
count. The CMake build preset has no fixed job limit, so direct Ninja builds use
its native parallelism.

## Host/Device boundary bundles

Besides `udoncl_add_unity_library`, the CMake package provides
`udoncl_add_artifact` for compiler development. It compiles every translation
unit of its Host and Device source libraries, links one Host and one Device
LLVM module, and runs `udonclc --emit-llvm-boundary-bundle` with a kernel
config:

```cmake
find_package(UdonCL 0.1 REQUIRED CONFIG)
udoncl_add_host_library(my_host host.c host_helpers.c)
udoncl_add_device_library(my_device kernel.cl device_helpers.cl)
udoncl_add_artifact(my_artifact
  CONFIG kernel.json
  HOST_LIBRARIES my_host
  DEVICE_LIBRARIES my_device)
```

Building `my_artifact` writes an immutable boundary bundle to
`<build>/udoncl/my_artifact/artifact`: `host-device.mlir`, `manifest.json`, and
the generated `kernels/*.hlsl` / `*.shader`. Its manifest has
`ready_for_unity: false`; the bundle is a debug artifact for inspecting the
recovered Host/Device boundary and cannot be imported into Unity. Use
`udoncl_add_unity_library` for importable artifacts. The `hello-artifact`
target of the [SDK test fixture](../tests/infrastructure/fixtures/hello-kernel) builds a
boundary bundle. Its contents are described in
[architecture/compiler-status.md](architecture/compiler-status.md#hostdevice-boundary-bundle)
and [boundary.md](boundary.md).

## Test artifacts

On Windows, activate the MSVC environment in the PowerShell session that runs
CTest. Some tests invoke the configured C and C++ compilers during execution
and need the Visual Studio SDK environment in that session.

```powershell
. .\scripts\activate_msvc.ps1
ctest --preset udoncl
```

The `opencl-frontend-metadata` infrastructure test checks the pinned Clang
and the LLVM importer. It retains IR, metadata, and command logs under
`build/udoncl/tests/opencl`. The `mlir-lit` suite covers individual MLIR
transformations and diagnostics, including LLVM recovery. Compiler
roundtrip outputs are under `build/udoncl/tests/lit`.

To run the complete pass suite after building, use
`ctest --preset udoncl -R '^mlir-lit$' --no-tests=error`.

### Triton tests

Configure with `-DUDONCL_ENABLE_TRITON=ON` to require the native Triton SDK.
Use `-DUDONCL_TRITON_ROOT=<path>` when installing it to a custom prefix.
For an existing build that used a source checkout, clear the old CMake option
after installing the SDK:

```text
cmake --preset udoncl -DUDONCL_ENABLE_TRITON=ON -DUDONCL_TRITON_SOURCE_DIR:PATH=
```

On Linux, install the pinned Triton Python wheel shown in
[Triton Python to TTIR](../scripts/triton/README.md) into the interpreter used
by CMake, then add `-DUDONCL_TEST_TRITON_PYTHON=ON` to run the exporter and the
CMake consumer that builds kernels from Python source. These tests generate
TTIR and Unity-ready artifacts without launching on CUDA.

```text
ctest --preset udoncl -R "^triton-"
```

The Linux and Windows CI builds both require and validate the native SDK.
Linux CI also runs the Python frontend tests.

### Test layers

- **MLIR pass tests** in `tests/lit` use lit and FileCheck to check IR
  transformations and diagnostics.
- **Native Device tests** in `tests/native` use GoogleTest to run compiled Host
  code and Device shaders, then compare readback against independent references.
  OpenCL uses C++ expectations, ONNX uses ONNX Runtime on the CPU, and Triton
  uses its Python CPU interpreter. Tests compare sync and async modes, with
  scheduled mode available for cases that check Device work scheduling.
- **Unity Host tests** import generated artifacts and exercise the Host and
  Device through the SDK Udon VM. The C# tests run in the
  [Unity Editor gate](validation/unity-ci.md).
- **Infrastructure tests** in `tests/infrastructure` cover build, packaging,
  ABI, SDK, validation service, and Python frontend behavior.

### Native ONNX and Triton numerical references

Install the test-only ONNX Runtime CPU SDK and the Python ONNXScript fixture
dependencies into the environment used to configure CMake.

```text
python scripts/install_onnxruntime_test.py
python -m pip install -r scripts/requirements-native-onnx.txt
cmake --preset udoncl -DUDONCL_ENABLE_NATIVE_ONNX_TESTS=ON
python scripts/build.py
ctest --preset udoncl -L onnx
```

The CPU SDK is verified against `cmake/onnxruntime-test-lock.json` and installed
under `.deps/onnxruntime-test`. Run `python scripts/install_onnxruntime_test.py
--check` to verify existing files. Set `UDONCL_ONNXRUNTIME_TEST_ROOT` for an
alternate SDK prefix.

For the Native Triton tests, install the pinned Triton wheel from
[Triton Python to TTIR](../scripts/triton/README.md) and the CPU dependencies from
`scripts/requirements-native-triton-cpu.txt` into one Python environment. Pass
its interpreter as `-DUDONCL_TRITON_PYTHON_EXECUTABLE=<path>` when configuring.
For a Windows build with a Linux Python environment, set
`-DUDONCL_TRITON_WSL_DISTRIBUTION=<distribution>` and pass the interpreter's
absolute path inside that distribution. Run the configured cases with
`ctest --preset udoncl -R '^TritonTest[.]'`.

Each test generates its model or TTIR, compiles the C Host and Device shader,
and runs both Native async-lowering checkpoints with the same inputs. They use
D3D11 WARP on Windows and Vulkan lavapipe on Linux. C++ ONNX Runtime and the CPU
Triton interpreter supply the expected values. Artifacts, tensors and process
logs stay under `build/udoncl/test-output` for each case.

The Triton in-place case executes the generated shader and resident
copy-back directly. The Native Host currently rejects in-place dispatches.
The SDK test continues to check the public launcher and Unity artifact.

Run the OpenCL Native cases with `ctest --preset udoncl -R '^OpenCLTest[.]'`.
The Stable Diffusion commands compile the example's Host C and ONNX graphs into
a Native SDK artifact, link the Host with Clang and run the Device kernels on
the hardware renderer. The [Stable Diffusion example](../examples/sd/README.md)
documents those commands and the opt-in smoke test.

## Commit validation service

Commit validation runs in the background against current tips by exact commit SHA. The
binding procedure for creating, checking, and pushing commits is in
[AGENTS.md](../AGENTS.md); this section explains the setup. The Unity Editor
gate itself is described in [validation/unity-ci.md](validation/unity-ci.md).

The ordinary CTest preset runs the MLIR, Native Device, and infrastructure
checks. The Unity Editor gate runs the Host C semantic cases against the SDK
Udon VM. To build that fixture independently, run
`ctest --preset udoncl -R '^host-semantics-artifact$'` after building the compiler
and libraries. The fixture build publishes its bundle path in
`build/udoncl/tests/host-semantics/artifact-path.txt`.

First create a dedicated Unity 2022.3 template project containing the VRChat
Worlds SDK and Unity for MCP. It must be a real Unity project with
`Packages/manifest.json`; the validation service treats it as read-only and
opens only isolated worker copies. Record the editor and template paths in the
repository-local `.env`:

```dotenv
UNITY_EDITOR_PATH=C:\Program Files\Unity\Hub\Editor\2022.3.22f1\Editor\Unity.exe
UDONCL_UNITY_TEST_PROJECT=C:\path\to\dedicated\udoncl-test
```

Install the tracked Git hooks and per-user coordinator once. The coordinator is
registered through Task Scheduler on Windows and a systemd user service on
Linux. If Task Scheduler registration is denied, Windows automatically installs
a hidden per-user Startup supervisor instead. `--no-system-service` keeps the
manual background process only:

```text
python scripts/precheck_service.py install --jobs 2
python scripts/precheck_service.py status
```

Workers prepare the pinned LLVM, ONNX-MLIR, and Triton SDKs required by
the queued commit before running validation. Each worker slot has its own
persistent Git worktree, Unity project and build/output directories, which are
reset for every commit, so multiple commits can be tested concurrently without
sharing mutable build or Unity state. On Linux the Unity gate uses Vulkan;
Windows uses D3D11.

The pre-commit hook requires a healthy coordinator and performs only the fast
format and whitespace checks. The post-commit hook writes the new SHA to the
SQLite queue and returns immediately:

```text
git add <paths>
git commit -m "describe the change"
python scripts/precheck_status.py --commit HEAD --require-enqueued
```

Workers claim jobs for current tips. These include the coordinator checkout,
local branches with upstreams, and local branches registered by the commit or
push hook. An explicit push of a tag or SHA requests validation for that exact
tip. Another attempt to the same remote ref can supersede the request. A
superseded queued job is recorded as cancelled and can return to the queue if
its SHA becomes a current tip again. Running jobs finish normally.

Among eligible jobs, workers claim the most recently enqueued first by default,
with ties ordered by descending commit SHA. A retry counts as a new enqueue.
Recovery after a worker or coordinator crash keeps the original position.

Successful background jobs are silent. Failed jobs produce a desktop
notification and remain visible in the database:

```text
python scripts/precheck_status.py --outgoing --failures --unreported
python scripts/precheck_service.py retry HEAD
```

Before pushing the current branch, wait for the outgoing tip to pass:

```text
python scripts/precheck_status.py --outgoing --wait --require-passed
git push
```

The pre-push hook checks the exact commit SHA and validation fingerprint for
each updated tip. The tracked `.precheck-baseline` SHA is already accepted.
Ancestor results do not affect a push. For an explicit refspec, the hook prints
the requested SHA if validation is needed. Wait for it with
`precheck_status.py --commit <sha> --wait --require-passed`.

Service administration is cross-platform:

```text
python scripts/precheck_service.py start --jobs 2
python scripts/precheck_service.py set-workers 3
python scripts/precheck_service.py set-queue-order fifo
python scripts/precheck_service.py stop
python scripts/precheck_service.py status
python scripts/precheck_service.py uninstall
```

`--jobs` (default `UDONCL_PRECHECK_JOBS`, else 2) is the number of concurrent
validation workers the coordinator starts with; build parallelism inside a job
is chosen by `scripts/precommit.py`. `set-workers N` stores a worker count in
the queue database that overrides `--jobs`, survives restarts, and is applied
by a running coordinator within a second. Lowering it never interrupts running
jobs: the coordinator stops claiming until fewer than `N` workers remain.
`set-workers 0` pauses claiming, which lets running jobs drain before a
`stop`. `status` reports the effective count as `workers=N` with
`workers_source=set-workers` or `startup`. Raising the count adds worker slots
that are isolated exactly like the existing ones.

`set-queue-order fifo` claims pending tip jobs in the order they were added.
`set-queue-order lifo` restores newest-first, the default before an order is
configured. The setting survives restarts and takes effect on the next claim.
Running jobs keep their slots. An explicit `retry` adds a job at the end of the
FIFO queue. Recovery keeps a job's original position. `status` reports the
order as `queue_order=fifo` or `queue_order=lifo`.

`UDONCL_PRECHECK_CACHE_ROOT` overrides the per-user state directory. Queue
state and structured results live in SQLite; large Unity/MCP/native logs remain
content-hashed files referenced by the database. `scripts/precommit.py` remains
the authoritative full native and Unity gate used internally by commit-snapshot
workers; do not run it synchronously for routine commits.

## Formatting

Formatter versions are pinned in `scripts/requirements-format.txt` and
`.config/dotnet-tools.json`; a different `clang-format` version is rejected.
