# Separate MLIR pass, Native Device E2E, and Unity Host E2E tests

Use three levels of behavioral validation because a correct IR transformation,
a correct Device result, and a correct Unity program establish different
properties. Keep build, packaging, ABI, SDK, validation-service, and Python
frontend checks as infrastructure tests. A regression should identify the
layer responsible while preserving a test that exercises the deployed Host.

## Test levels

- **MLIR pass tests** use lit and FileCheck for IR transformations and expected
  diagnostics.
- **Native Device E2E** uses GoogleTest and the native renderer to execute the
  compiled Host and read back the Device result. OpenCL compares against C++
  expectations. ONNX compares against CPU ONNX Runtime through its official
  C++ API and a pinned test SDK. Triton uses the official Python interpreter
  with `TRITON_INTERPRET=1` and CPU PyTorch inputs. Real CUDA comparison is an
  independent optional test. Cases choose operations and precision contracts
  that the selected reference can evaluate.
- **Unity Host E2E** imports the generated Unity artifact and exercises its
  Host in the SDK Udon VM with Device shaders and readback. Unity-side C# and
  NUnit own the execution and assertions. Python prepares artifacts, launches
  the Editor, and collects the result.

## Native compilation and comparisons

The compiler exposes `--target=native|unity` and
`--native-mode=sync|async|scheduled|all`. Commands without `--target` retain
their existing behavior. Selecting `all` emits the sync, async, and scheduled
variants from a shared frontend. Reuse the Artifact Dialect and keep the
logical public ABI shared. The Native Artifact contains a manifest,
`host.bc`, Device shaders, and immutable data. The Native tests link
`host.bc` ahead of time with Clang at test execution, using a default C `main`
for each source language with a per-case override. A native libc helper object
may be built ahead of the tests. Inputs and outputs pass through files. Both
targets use the same user-authored Host C. Native lowering adapts SPIR32
logical offsets to the native ABI and preserves 32-bit logical pointers.

Share runtime code where the ABI and semantics agree. Preserve Unity's static
resource discovery and late AOT runtime link. Native AOT linking keeps the
test process and its file-based interface explicit and permits removal of the
legacy Python Host interpreter and trace replay once equivalent native cases
cover them.

Each ordinary Native Device E2E case clones the same recovered Host IR for
execution before and after common Async lowering. Both modes start with fresh,
identical inputs and run without Device work scheduling. Each compares its
result to the oracle. Deterministic cases also compare the two results bit for
bit. Async cases exercise real completion events with ready, deferred
(the default), and fixed-seed randomized completion. Scheduler cases opt into
a third, scheduled mode with virtual frames. The comparison contract covers
observable results and statuses, plus virtual-frame expectations for cases
that specify them.

## Runtime fixtures and validation

Each case is an explicit `TEST` or `TEST_F`. Common support lives under
`DeviceTest`, with `OpenCLTest`, `OnnxTest`, and `TritonTest` for source-specific
setup. C++ owns test-local typed tensors, inputs, deterministic seeds, and
tolerances. Seeds can be overridden. Integer and bit-pattern checks are exact.
Floating-point checks use explicit per-case absolute and relative tolerances.
Failures report the shape, index, and maximum error.

Generate source fixtures when the test executes and invoke the compiler as a
subprocess. Use ONNX Script for ordinary graphs, `onnx.helper` when a case
requires an exact graph, and `torch.onnx.export` for tests of that exporter. Triton
source fixtures use `@triton.jit` and the real exporter to produce TTIR. CMake
builds and registers the tests. FetchContent supplies GoogleTest for every
build that enables these tests.
Each case owns `build/test-output/<suite>/<case>`, cleans that directory at
setup, and leaves its output available after execution. Use WARP on Windows
and lavapipe on Linux for routine Native coverage, with hardware GPU runs
available separately.

Organize the test entry points under `tests/lit`, `tests/native/support`,
`tests/native/opencl`, `tests/native/onnx`, `tests/native/triton`, `tests/unity`,
and `tests/infrastructure`. The C# tests remain in the Unity package. GitHub
CI runs the routine suites without Unity. The commit validation gate also runs
the real Unity Editor suite. Large LLM and Stable Diffusion cases keep their
focused workflows. Migrate covered behavior before removing its replaced
Python tests. Remove redundant and unclassified cases. Retain infrastructure
checks for the supported toolchain and package contracts.
