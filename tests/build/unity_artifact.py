"""Compile Unity test artifacts through the public artifact checkpoints."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def unity_artifact_commands(compiler, output, checkpoints, *frontend_arguments):
    linked = checkpoints / 'linked'
    finalized = checkpoints / 'finalized'
    return (
        [compiler, '--emit-linked-artifact', *frontend_arguments, '-o', linked],
        [compiler, '--finalize-artifact', linked / 'artifact.mlir', '-o', finalized],
        [compiler, '--export-unity-artifact', finalized / 'artifact.mlir', '-o', output],
    )


def compile_unity_artifact(compiler, output, *frontend_arguments):
    """Return the final status and combined diagnostics, including failed stages."""
    stdout = []
    stderr = []
    with TemporaryDirectory(prefix='unity-checkpoints-', dir=output.parent) as temporary:
        for command in unity_artifact_commands(
            compiler, output, Path(temporary), *frontend_arguments
        ):
            result = subprocess.run(command, text=True, capture_output=True)
            stdout.append(result.stdout)
            stderr.append(result.stderr)
            if result.returncode:
                break
    return subprocess.CompletedProcess(
        result.args, result.returncode, ''.join(stdout), ''.join(stderr)
    )
