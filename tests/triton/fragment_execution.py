"""Run tools for the remaining standalone Triton fragment checks."""

import subprocess


def run(command, *, expected=0, **kwargs):
    result = subprocess.run([str(part) for part in command], capture_output=True,
                            text=True, timeout=300, **kwargs)
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result
