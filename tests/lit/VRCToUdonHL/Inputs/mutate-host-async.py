"""Print one invalid input derived from a real Host async pipeline stage."""
import re
import sys


structured_call = (
    "%3 = call @wait_child(%arg0, %arg1) : (!vrc.event, i32) "
    "-> !async.value<i32>"
)
variants = {
    "parallel-call": (
        re.escape(structured_call),
        structured_call + "\n    %parallel = call @wait_child(%arg0, %arg1) "
        ": (!vrc.event, i32) -> !async.value<i32>",
    ),
    "escaping-call": (
        re.escape(structured_call),
        structured_call + "\n    %escaped = builtin.unrealized_conversion_cast "
        "%3 : !async.value<i32> to i32",
    ),
    "stale-discovery": (
        r"priority = ([0-9]+) : i64",
        lambda match: f"priority = {int(match.group(1)) + 1} : i64",
    ),
    "missing-frame-store": ("vrc.async_frame_store", "vrc.removed_async_frame_store"),
    "invalid-recipe": (r'legal_alternatives = \["direct"\]', 'legal_alternatives = ["typed_spill"]'),
    "wrong-frame-index": (
        r"compatibility_index = ([0-9]+) : i32",
        lambda match: f"compatibility_index = {int(match.group(1)) + 1} : i32",
    ),
    "untagged-frame": (r', vrc\.async_persistent_request_id = "[^"]+"', ""),
    "incomplete-receipt": ("vrc.async_persistent_direct_requests", "vrc.removed_async_persistent_direct_requests"),
}
pattern, replace = variants[sys.argv[1]]
output, changes = re.subn(pattern, replace, sys.stdin.read(), count=1)
if changes != 1:
    raise ValueError("the async input no longer contains the field to modify")
sys.stdout.write(output)
