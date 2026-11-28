"""Native differential execution of one recovered LLVM fixture.

The fixture is recovered to high-level MLIR (vrc-recover-high-level), which
must hold no LLVM memory operation, lowered back to LLVM with upstream MLIR,
and linked with its harness. The harness checks its own reference values; the
original and the recovered program must both pass it and print the same
lines.
"""
from pathlib import Path
import json
import subprocess
import sys

translate, opt, upstream_opt, upstream_translate, clang, output, fixture, harness = sys.argv[1:]
output = Path(output)
output.mkdir(parents=True, exist_ok=True)
fixture = Path(fixture)
commands = []


def run(args, text=None):
    result = subprocess.run([str(a) for a in args], input=text, text=True,
                            capture_output=True, timeout=120)
    commands.append({'argv': [str(a) for a in args], 'returncode': result.returncode,
                     'stderr': result.stderr})
    (output / 'commands.json').write_text(json.dumps(commands, indent=2))
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result.stdout


imported = run([translate, '--import-llvm', fixture])
high = run([opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)', '--verify-each'],
           imported)
for forbidden in ['llvm.alloca ', 'llvm.getelementptr ', 'llvm.load ', 'llvm.store ',
                  'builtin.unrealized_conversion_cast']:
    assert forbidden not in high, forbidden
assert 'memref.load' in high, high
(output / (fixture.stem + '-high.mlir')).write_text(high)
back = run([upstream_opt, '--convert-scf-to-cf', '--expand-strided-metadata',
            '--finalize-memref-to-llvm', '--convert-arith-to-llvm',
            '--convert-cf-to-llvm', '--convert-ub-to-llvm', '--convert-func-to-llvm',
            '--reconcile-unrealized-casts', '--verify-each'], high)
recovered = output / (fixture.stem + '-roundtrip.ll')
recovered.write_text(run([upstream_translate, '--mlir-to-llvmir'], back))

suffix = '.exe' if sys.platform == 'win32' else ''
printed = {}
for name, module in [('original', fixture), ('recovered', recovered)]:
    executable = output / (name + suffix)
    run([clang, harness, module, '-o', executable])
    printed[name] = run([executable.resolve()])
assert printed['original'] == printed['recovered'], printed
print(printed['recovered'], end='')
print(f'{fixture.name}: recovered and original agree on {len(printed["recovered"].splitlines())} lines')
