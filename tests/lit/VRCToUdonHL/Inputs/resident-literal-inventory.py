"""Print an unsorted large Host literal inventory or the expected sorted allocation order."""
import sys

count = 40_000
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
if sys.argv[1:] == ["--checks"]:
    for physical_type, values in sorted(by_type.items()):
        for color, value in enumerate(sorted(values)):
            print(f'CHECK: {{color = {color} : i32,{{{{[^{{}}]*}}}}key_id = "{physical_type}:{value}"')
else:
    print(source, end="")
