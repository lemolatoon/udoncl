"""Check deterministic type-local colors for a large fixed literal inventory."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path


optimizer = Path(sys.argv[1])
count = int(sys.argv[2]) if len(sys.argv) > 2 else 40_000
by_type = {
    "SystemBoolean": ["false", "true"],
    "SystemInt32": [f"0x{value:X}" for value in range(count)],
    "SystemInt64": ["0x2", "0x10", "0x3"],
    "SystemSingle": ["0x0", "0x3F800000"],
}
items = [(name, value) for name, values in by_type.items() for value in values]
items.append(("unsupported", "0x1"))
keys = []
uses = []
for index, (physical_type, value) in enumerate(reversed(items)):
    key = f"{physical_type}:{value}"
    supported = physical_type != "unsupported"
    recipes = '["resident_shared"]' if supported else "[]"
    keys.append(
        f'{{key_id = "{key}", physical_type = "{physical_type}", '
        f'value = "{value}", context_free_recipes = {recipes}, '
        f'supported = {str(supported).lower()}}}'
    )
    uses.append(
        f'{{literal_key = "{key}", use_id = "use-{index}", origin = "fixture", '
        'kind = "arith_constant", logical_type = "i32"}'
    )

source = f"""module attributes {{
  vrc.host_literal_inventory_version = 1 : i32,
  vrc.host_literal_use_site_version = 3 : i32,
  vrc.host_literal_keys = [{", ".join(keys)}],
  vrc.host_literal_uses = [{", ".join(uses)}],
  vrc.host_literal_use_sites = [],
  vrc.host_literal_scratch_instances = [],
  vrc.host_literal_consumer_groups = []
}} {{}}
"""
result = subprocess.run(
    [optimizer, "--vrc-allocate-host-literal-storage", "-"],
    input=source,
    text=True,
    capture_output=True,
    timeout=15,
)
assert result.returncode == 0, result.stderr[:4000]
actual = [
    (key, int(color))
    for color, key in re.findall(
        r'{color = (\d+) : i32,[^{}]*key_id = "([^"]+)"', result.stdout
    )
]
expected = [
    (f"{physical_type}:{value}", color)
    for physical_type, values in sorted(by_type.items())
    for color, value in enumerate(sorted(values))
]
assert len(actual) == len(expected), (len(actual), len(expected))
for actual_entry, expected_entry in zip(actual, expected, strict=True):
    assert actual_entry == expected_entry, (actual_entry, expected_entry)
print(f"resident_literal_allocations={len(actual)}")
print(f"output_sha256={hashlib.sha256(result.stdout.encode()).hexdigest()}")
