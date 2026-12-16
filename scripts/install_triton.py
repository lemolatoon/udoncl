"""Install the locked native Triton dialect SDK against an installed LLVM SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'cmake/triton-lock.json'
RECEIPT = '.udoncl-triton-sdk.json'
RECIPE = (
    ROOT / 'cmake/VRCFindLLVM.cmake',
    ROOT / 'cmake/triton/CMakeLists.txt',
    ROOT / 'cmake/triton/sdk/CMakeLists.txt',
    ROOT / 'cmake/triton/sdk/UdonCLTritonConfig.cmake',
)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def source_digest(path):
    # Receipt identity follows the recipe content across Git checkout styles.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def expected_receipt(llvm_root: Path) -> dict:
    """Return the relocatable build identity used in the receipt and cache keys."""
    llvm_root = Path(llvm_root)
    host = platform.system().lower()
    if host not in ('linux', 'windows') or platform.machine().lower() not in ('x86_64', 'amd64'):
        raise RuntimeError('the Triton dialect SDK supports Linux and Windows x64')
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    configs = [llvm_root / f'lib/cmake/{name.lower()}/{name}Config.cmake'
               for name in ('LLVM', 'MLIR')]
    for config in configs:
        if not config.is_file():
            raise RuntimeError(f'install the pinned LLVM/MLIR SDK first: missing {config}')
    return {
        'sdk_version': lock['sdk_version'],
        'version': lock['version'],
        'revision': lock['revision'],
        'platform': host,
        'lock_sha256': source_digest(LOCK),
        'build_recipe_sha256': hashlib.sha256(''.join(map(source_digest, RECIPE)).encode()).hexdigest(),
        'llvm_config_sha256': digest(configs[0]),
        'mlir_config_sha256': digest(configs[1]),
    }


def sdk_contents(prefix, host):
    library = 'TritonIR.lib' if host == 'windows' else 'libTritonIR.a'
    for required in (
        f'lib/{library}',
        'lib/cmake/UdonCLTriton/UdonCLTritonConfig.cmake',
        'lib/cmake/UdonCLTriton/TritonIRTargets.cmake',
        'lib/cmake/UdonCLTriton/TritonIRTargets-release.cmake',
        'include/triton/Dialect/Triton/IR/Dialect.h',
        'include/triton/Dialect/Triton/IR/Dialect.h.inc',
        'share/licenses/UdonCLTriton/LICENSE',
    ):
        if not (prefix / required).is_file():
            raise RuntimeError(f'incomplete Triton SDK: missing {prefix / required}')
    return {path.relative_to(prefix).as_posix(): digest(path)
            for path in sorted(prefix.rglob('*'))
            if path.is_file() and path != prefix / RECEIPT}


def validate(prefix, expected):
    marker = prefix / RECEIPT
    if not marker.is_file():
        raise RuntimeError(f'Triton SDK receipt is missing: {marker}')
    receipt = json.loads(marker.read_text(encoding='utf-8'))
    actual = receipt.pop('files', None)
    if receipt != expected:
        raise RuntimeError(f'Triton SDK receipt at {prefix} does not match the lock, build recipe or LLVM SDK')
    if actual != sdk_contents(prefix, expected['platform']):
        raise RuntimeError(f'Triton SDK contents do not match the receipt at {prefix}')


def publish_directory(staged, destination):
    """Move a fully staged directory into place, or report a competing publisher."""
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, None):
        if destination.is_dir():
            return False
        try:
            staged.rename(destination)
            return True
        except OSError as error:
            if destination.is_dir():
                return False
            # Windows may hold the staged directory open briefly after Git or CMake exits.
            if delay is None or getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def ensure_source(source, lock):
    git_env = dict(os.environ)
    git_env.pop('GIT_CONFIG_COUNT', None)

    def git(*arguments, capture=False):
        return subprocess.run(['git', *arguments], env=git_env, check=True, text=True,
                              capture_output=capture).stdout

    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='triton-source-', dir=source.parent) as scratch:
            checkout = Path(scratch) / 'checkout'
            git('init', checkout)
            git('-C', checkout, 'remote', 'add', 'origin', lock['repository'])
            git('-C', checkout, 'fetch', '--depth=1', 'origin', lock['revision'])
            git('-C', checkout, 'checkout', '--detach', 'FETCH_HEAD')
            publish_directory(checkout, source)
    revision = git('-C', source, 'rev-parse', 'HEAD', capture=True).strip()
    if revision != lock['revision']:
        raise RuntimeError(f'{source} is at {revision}, expected Triton {lock["revision"]}')
    if git('-C', source, 'status', '--porcelain', capture=True).strip():
        raise RuntimeError(f'Triton SDK needs a clean pinned checkout: {source}')


def install(prefix, source, build, llvm_root, jobs, expected):
    if prefix.exists():
        validate(prefix, expected)
        print(f'Using previously verified Triton SDK: {prefix}')
        return

    from msvc_environment import ensure_msvc_environment

    build.mkdir(parents=True, exist_ok=True)
    ensure_msvc_environment(build)
    ensure_source(source, json.loads(LOCK.read_text(encoding='utf-8')))
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='triton-build-', dir=build) as binary:
        with tempfile.TemporaryDirectory(prefix='triton-publish-', dir=prefix.parent) as publication:
            staged = Path(publication) / 'sdk'
            subprocess.run([
                'cmake', '-S', ROOT / 'cmake/triton/sdk', '-B', binary, '-G', 'Ninja',
                '-DCMAKE_BUILD_TYPE=Release', f'-DVRC_LLVM_ROOT={llvm_root}',
                f'-DUDONCL_TRITON_SOURCE_DIR={source.as_posix()}',
            ], check=True)
            subprocess.run(['cmake', '--build', binary, '--target', 'TritonIR',
                            '--parallel', str(jobs)], check=True)
            subprocess.run(['cmake', '--install', binary, '--prefix', staged], check=True)
            receipt = dict(expected, files=sdk_contents(staged, expected['platform']))
            (staged / RECEIPT).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n',
                                          encoding='utf-8')
            if not publish_directory(staged, prefix):
                validate(prefix, expected)
    print(f'Installed Triton SDK: {prefix}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=ROOT / '.deps/triton')
    parser.add_argument('--source-dir', type=Path, default=ROOT / '.deps/triton-src')
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build/triton-sdk')
    parser.add_argument('--llvm-root', type=Path, default=ROOT / '.deps/llvm23')
    parser.add_argument('--jobs', type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument('--check', action='store_true', help='Verify an SDK without building or fetching')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    prefix = args.prefix.resolve()
    llvm = args.llvm_root.resolve()
    try:
        expected = expected_receipt(llvm)
        if args.check:
            validate(prefix, expected)
            print(f'Validated Triton SDK: {prefix}')
        else:
            install(prefix, args.source_dir.resolve(), args.build_dir.resolve(), llvm,
                    args.jobs, expected)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
