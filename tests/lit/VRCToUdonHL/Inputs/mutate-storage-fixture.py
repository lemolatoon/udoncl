"""Print a Host storage test input with one targeted attribute edit."""
import json
from pathlib import Path
import sys


variants, name = sys.argv[1:]
edits = json.loads(Path(variants).read_text(encoding="utf-8"))[name]
source = sys.stdin.read()
for before, after in edits:
    if before not in source:
        raise ValueError("the Host storage fixture no longer contains the field to edit")
    source = source.replace(before, after, 1)
sys.stdout.write(source)
