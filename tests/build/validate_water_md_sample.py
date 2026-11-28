"""Check the Water MD Package Sample against the examples/water-md artifact.

The Package Sample (Samples~/Water MD) drives the generated binding of
examples/water-md, which the package bundles as Editor/Examples/
water-md.zip.bytes. Without Unity this test checks that:

- the bundled archive is the current artifact (the stale check of
  scripts/package_example_artifacts.py), and its binding is the one the
  sample names;
- every binding member the sample calls exists in the generated binding;
- the sample marks a command in flight before it calls Start*, which may
  send the completion event before it returns;
- the shader declares every property the sample sets, and the material
  uses that shader;
- the sample ships the UdonSharp program asset of WaterMd.cs, so
  AddComponent<WaterMd> works right after the sample import;
- the package declares the sample, imports the archive from a menu, imports
  it for the Editor gate and compiles the sample there.

Usage: validate_water_md_sample.py <repository root> <water-md artifact>
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import zipfile


ROOT = Path(sys.argv[1]).resolve()
ARTIFACT = Path(sys.argv[2]).resolve()
PACKAGE = ROOT / "unity/Packages/com.lemolatoon.udoncl"
SAMPLE = PACKAGE / "Samples~/Water MD"
ARCHIVE = PACKAGE / "Editor/Examples/water-md.zip.bytes"
# The script GUID of UdonSharpProgramAsset in com.vrchat.worlds
# (Integrations/UdonSharp/Editor/UdonSharpProgramAsset.cs.meta).
UDONSHARP_PROGRAM_ASSET_SCRIPT = "c333ccfdd0cbdbc4ca30cef2dd6e6b9b"
sys.path.insert(0, str(ROOT / "scripts"))

import package_example_artifacts  # noqa: E402
import validate_vpm_package  # noqa: E402


def check_archive():
    # Raises SystemExit("packaged example is stale ...") unless the archive
    # holds exactly this artifact.
    package_example_artifacts.publish(ARTIFACT, ARCHIVE, "water_md", check=True)
    assert (ARCHIVE.parent / (ARCHIVE.name + ".meta")).is_file()
    with zipfile.ZipFile(ARCHIVE) as bundle:
        program = json.loads(bundle.read("manifest.json").decode("utf-8"))["program"]
        binding = bundle.read(program["binding_source"]).decode("utf-8")
    assert program["name"] == "water_md", program
    assert program["binding_class"] == "UdonclWaterMdBinding", program
    return binding


def check_sample_calls(binding):
    script = (SAMPLE / "WaterMd.cs").read_text(encoding="utf-8")
    assert "public class WaterMd : UdonSharpBehaviour" in script
    assert "private UdonclWaterMdBinding binding;" in script
    assert "using Lemolatoon.Udoncl.Generated;" in script
    members = set(re.findall(r"public (?:const int|[\w\[\]]+) (\w+)\b", binding))
    called = set(re.findall(r"\bbinding\.(\w+)\(", script))
    constants = set(re.findall(r"\bUdonclWaterMdBinding\.(\w+)\b", script))
    missing = sorted((called | constants) - members)
    assert not missing, missing
    # The protocol of examples/water-md/README.md.
    for member in [
        "StartInitialize", "StartStep", "StartSetTemperatureGrid",
        "StartMeasureLiquidFraction", "TryReadLiquidFraction",
        "StartInitializeFromLiquidFraction", "TryDispose", "GetParticlesTexture",
        "GetOrderTexture", "EnsureDeviceBuffersCreated",
    ]:
        assert member in called, member
    assert "StatusBusy" in constants
    # The grid and the fraction reach every player.
    synced = re.findall(r"\[UdonSynced\]\s+private (\S+) (\w+)", script)
    assert ("int[]", "syncedGrid") in synced and ("int[]", "syncedFraction") in synced, synced
    assert "[UdonBehaviourSyncMode(BehaviourSyncMode.Manual)]" in script
    return script


def check_completion_order(script, binding):
    """A Start* method of the binding can run the whole export and send the
    completion event before it returns (DriveAsyncCommands pumps the Host in
    the same Udon event). The sample must therefore mark a command in flight
    before it calls Start*, and must not mark it after the call: a flag set
    after Start* returns would outlive the completion event that cleared it,
    and the sample would never issue another command."""
    # The binding really completes inside Start*: the export method pumps
    # the Host, and the completion sends the receiver's event.
    start = binding[binding.index("public int StartStep("):]
    start = start[:start.index("\n        }\n")]
    assert "DriveAsyncCommands();" in start, start
    complete = binding[binding.index("private void CompleteAsyncExport("):]
    complete = complete[:complete.index("\n        }\n")]
    assert "receiver.SendCustomEvent(completionEvent);" in complete, complete

    lines = script.splitlines()
    starts = [i for i, line in enumerate(lines) if re.search(r"\bbinding\.Start\w+\(", line)]
    assert starts
    for index in starts:
        before = "\n".join(lines[max(0, index - 8):index])
        assert "inFlight = true;" in before, (lines[index], before)
    sets = [i for i, line in enumerate(lines) if "inFlight = true;" in line]
    # Every `inFlight = true;` precedes a Start* call within a few lines.
    for index in sets:
        after = "\n".join(lines[index:index + 8])
        assert re.search(r"\bbinding\.Start\w+\(", after), (index, after)


def check_display(script):
    shader = (SAMPLE / "WaterMdParticles.shader").read_text(encoding="utf-8")
    name = re.search(r'^Shader "([^"]+)"', shader, re.MULTILINE).group(1)
    assert name in script, name
    declared = set(re.findall(r"^\s*(?:\[\w+\]\s*)?(_\w+) \(", shader, re.MULTILINE))
    used = set(re.findall(r'material\.Set\w+\("(_\w+)"', script))
    assert used and used <= declared, sorted(used - declared)
    shader_meta = (SAMPLE / "WaterMdParticles.shader.meta").read_text(encoding="utf-8")
    guid = re.search(r"^guid: (\w+)$", shader_meta, re.MULTILINE).group(1)
    material = (SAMPLE / "WaterMdParticles.mat").read_text(encoding="utf-8")
    assert f"m_Shader: {{fileID: 4800000, guid: {guid}, type: 3}}" in material


def meta_guid(path):
    meta = path.with_name(path.name + ".meta").read_text(encoding="utf-8")
    return re.search(r"^guid: (\w+)$", meta, re.MULTILINE).group(1)


def check_program_asset():
    # UdonSharp needs a program asset whose sourceCsScript is the script to
    # add the behaviour to a GameObject; the sample ships it.
    asset = SAMPLE / "WaterMd.asset"
    assert asset.is_file() and (SAMPLE / "WaterMd.asset.meta").is_file()
    text = asset.read_text(encoding="utf-8")
    assert f"m_Script: {{fileID: 11500000, guid: {UDONSHARP_PROGRAM_ASSET_SCRIPT}, type: 3}}" in text
    script = meta_guid(SAMPLE / "WaterMd.cs")
    assert f"sourceCsScript: {{fileID: 11500000, guid: {script}, type: 3}}" in text, script
    assert re.search(r"^  m_Name: WaterMd$", text, re.MULTILINE), text[:400]
    meta = (SAMPLE / "WaterMd.asset.meta").read_text(encoding="utf-8")
    assert "mainObjectFileID: 11400000" in meta


def check_package():
    assert (PACKAGE / "Samples~/Water MD.meta").is_file()
    for path in SAMPLE.iterdir():
        if path.suffix != ".meta":
            assert (SAMPLE / (path.name + ".meta")).is_file(), path.name
    assert (SAMPLE / "README.md").is_file()
    manifest = json.loads((PACKAGE / "package.json").read_text(encoding="utf-8"))
    assert "Samples~/Water MD" in [sample["path"] for sample in manifest["samples"]]
    assert any(sample[0] == "Water MD" for sample in validate_vpm_package.SAMPLES)
    validate_vpm_package.validate(PACKAGE)
    importer = (PACKAGE / "Editor/UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
    assert '[MenuItem("Tools/udoncl/Examples/Import Water MD")]' in importer
    assert '"water-md.zip.bytes"' in importer
    compilation = (PACKAGE / "Tests/Editor/PackageSampleCompilationTests.cs").read_text(
        encoding="utf-8"
    )
    assert '[TestCase("WaterMd")]' in compilation
    assert '"UdonclWaterMdBinding"' in compilation
    precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
    assert "Assets/udoncl-generated/water_md/Bindings/UdonclWaterMdBinding.cs" in precommit
    assert '"--water-md"' in precommit


def main():
    binding = check_archive()
    script = check_sample_calls(binding)
    check_completion_order(script, binding)
    check_display(script)
    check_program_asset()
    check_package()
    print(f"water_md_sample=valid archive_bytes={ARCHIVE.stat().st_size}")


if __name__ == "__main__":
    main()
