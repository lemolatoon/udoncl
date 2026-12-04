from pathlib import Path
import sys


ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))

import precommit  # noqa: E402


scene = precommit.ENSURE_VALIDATION_SCENE_MENU
standard = precommit.final_preparation_menus(True)
focused = precommit.final_preparation_menus(False)

# The batchmode test runner needs a saved scene in every flow. Focused flows
# skip the standard fixtures but must still save the validation scene last.
assert standard[-1] == scene, standard
assert standard[:-1] == list(precommit.STANDARD_FIXTURE_MENUS), standard
assert focused == [scene], focused
assert standard.count(scene) == 1, standard

package = ROOT / "unity/Packages/com.lemolatoon.udoncl"
package_menus = (package / "Editor/UdonclPackagedExampleImporter.cs").read_text(
    encoding="utf-8"
)
extern_menu = precommit.EXTERN_ASYNC_BUDGET_MENU
extern_menus = (package / "Tests/Editor/ExternAsyncBudgetLifecycleTests.cs").read_text(
    encoding="utf-8"
)
for menu in standard:
    source = extern_menus if menu == extern_menu else package_menus
    assert f'[MenuItem("{menu}")]' in source, menu
# Package Samples compile against the bindings of the imported examples.
samples = "Tools/udoncl/Internal/Prepare Package Sample Validation"
assert standard.index(samples) > standard.index(
    "Tools/udoncl/Internal/Prepare Packaged Example Validation"
), standard
assert standard.count(extern_menu) == 1, standard

# The worker copies these runtime fixtures into its Unity project. Their
# source stays outside the package that the release workflow archives.
fixture = ROOT / precommit.EXTERN_ASYNC_BUDGET_FIXTURE
assert not fixture.is_relative_to(package), fixture
assert not (package / "Tests~/AsyncBudget").exists()
for filename in (
    "AsyncBudgetTestDriver.cs",
    "Provider/AsyncBudgetTestProvider.cs",
    "Provider/Udoncl.AsyncBudgetFixture.asmdef",
    "Provider/Udoncl.AsyncBudgetFixture.asset",
):
    path = fixture / filename
    assert path.is_file() and path.with_name(path.name + ".meta").is_file(), path
assert '"UDONCL_EXTERN_ASYNC_BUDGET_FIXTURE"' in extern_menus

# The gate checks that the imported examples installed the bindings the
# SAXPY and MNIST Package Samples use.
sample_sources = [
    path.read_text(encoding="utf-8")
    for path in (package / "Samples~").rglob("*.cs")
]
for path in precommit.PACKAGED_EXAMPLE_BINDINGS:
    binding = Path(path)
    assert binding.parent.name == "Bindings", path
    assert any(
        f"private {binding.stem} binding;" in source for source in sample_sources
    ), path
print("precommit_unity_menus=passed")
