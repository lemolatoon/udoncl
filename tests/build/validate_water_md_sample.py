"""Check the packaged examples/water-md artifact.

The package bundles the artifact of examples/water-md as Editor/Examples/
water-md.zip.bytes. Without Unity this test checks that:

- the bundled archive is the current artifact (the stale check of
  scripts/package_example_artifacts.py), with the binding of water_md;
- the package imports the archive from a menu, and the Editor gate checks
  that it is current.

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


def check_package():
    validate_vpm_package.validate(PACKAGE)
    importer = (PACKAGE / "Editor/UdonclPackagedExampleImporter.cs").read_text(encoding="utf-8")
    assert '[MenuItem("Tools/udoncl/Examples/Import Water MD")]' in importer
    assert '"water-md.zip.bytes"' in importer
    precommit = (ROOT / "scripts/precommit.py").read_text(encoding="utf-8")
    assert '"--water-md"' in precommit


def main():
    check_archive()
    check_package()
    print(f"water_md_sample=valid archive_bytes={ARCHIVE.stat().st_size}")


if __name__ == "__main__":
    main()
