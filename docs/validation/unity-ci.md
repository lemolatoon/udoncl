# Local Unity Editor test gate

The repository's background commit validation service validates current Git
tips. Its workers run the fixed native and Unity gate of
`scripts/precommit.py` against the exact commit SHA in an isolated Git worktree
and Unity project copy. The procedure for creating, checking and pushing
commits is in [AGENTS.md](../../AGENTS.md), and the service setup is in
[development.md](../development.md#commit-validation-service). The repository
does not run Unity through GitHub Actions or GameCI.

`scripts/precommit.py` is the internal worker gate. Do not run it
synchronously for routine commits; run it by hand only to diagnose a failed
background job. The rest of this page describes that gate.

Use a normally closed Unity 2022.3 project containing both the VRChat Worlds
SDK and Unity for MCP. Put the local paths in the repository `.env`:

```text
UNITY_EDITOR_PATH=C:\Program Files\Unity\Hub\Editor\2022.3.22f1\Editor\Unity.exe
UDONCL_UNITY_TEST_PROJECT=C:\path\to\test-project
```

The process environment overrides `.env`, and explicit CLI arguments override
both. To diagnose a failed job by hand, build the compiler tools first,
then run:

```text
git add <intended-files>
python scripts/precommit.py
```

For example on Windows with Unity 2022.3.22f1:

```text
git add <intended-files>
python scripts/precommit.py --unity "C:\Program Files\Unity\Hub\Editor\2022.3.22f1\Editor\Unity.exe" --project "C:\path\to\test-project"
```

The driver fails before generating fixtures or launching Unity unless the test
project declares or embeds `com.coplaydev.unity-mcp`. After Unity starts, it
also verifies that Unity for MCP was resolved into `Packages/packages-lock.json`.
It starts an isolated batchmode Editor and a pinned MCP server, reads the Editor
state resource until compilation and domain reload are complete, and then uses
MCP tools for the test and console checks.

The driver generates fresh lowering output, the Host C semantics bundle, and
the artifacts of the CMake package consumer test, including SAXPY, ONNX MNIST,
the synthetic ONNX transformer and the tokenizer libraries. It stages a Unity
package containing the freshly built SAXPY, MNIST and Water MD examples and runs the complete
`Udoncl.Editor.Tests` EditMode
assembly without a class or method filter. Failed, skipped, or inconclusive
tests fail the command. Newly registered tests therefore join the gate
automatically.

The result verifier separately requires the SDK `IUdonVM` lowering cases and
the Host C cases in `UdonVmLoweringLifecycleTests`. The Host cases exercise
generated programs for integer and floating-point values, control flow,
overlapping memory, typed heaps, managed allocation, and UdonLibC. The gate
also rejects a leaked lowering setup
directory or any path or content change under `Assets/udoncl-generated` and
`Assets/SerializedUdonPrograms` relative to the pre-test baseline.

The command writes evidence under `build/precommit/`, including the MCP test
result JSON, console JSON, Unity/MCP logs, fresh UdonAsm MLIR, and `scalar.uasm`.
It then runs the repository formatter, re-stages only paths that were staged at
startup, and checks formatting and staged Git whitespace. A successful complete
run ends with `precommit=passed`.

## Fixture timing overrides

Set `UDONCL_FIXTURE_TARGET_FRAME_RATE` to a positive frame rate, such as `90`,
to pace a focused TinyLlama fixture run. With the variable unset, the fixture
runs unpaced. It restores the Editor's original frame rate and vSync settings
after the measured interval.

Set `UDONCL_FIXTURE_FRAME_BUDGET_US` or `UDONCL_FIXTURE_FRAME_CONTINUATIONS`
to a value from 0 through 1,000,000 to override the binding's frame budget or
continuation limit. Set `UDONCL_FIXTURE_FRAME_ADAPTIVE` to `0` or `1` to disable
or enable adaptive budgeting. Unset overrides use the artifact's manifest
defaults. Invalid budget overrides fail the fixture. The fixture logs the
effective budget so runs of the same artifact can be compared.
