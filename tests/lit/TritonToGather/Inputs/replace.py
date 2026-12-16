"""Change a literal in a TTIR fixture for a rejection test."""

from pathlib import Path
import sys


source, before, after = sys.argv[1:]
text = Path(source).read_text(encoding="utf-8")
if before not in text:
    raise SystemExit(f"{source}: fixture does not contain {before!r}")
sys.stdout.write(text.replace(before, after))
