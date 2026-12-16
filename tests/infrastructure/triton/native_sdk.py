"""Build the locked SDK and parse upstream TTIR from a relocated install."""

import argparse
import errno
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]


def run(*command, error=None):
    result = subprocess.run(command, text=True, capture_output=True)
    if error:
        assert result.returncode and error in result.stdout + result.stderr, result
    else:
        assert result.returncode == 0, result


def check_source_publication(installer, temporary):
    source = temporary / 'source-retry'
    revision = 'pinned-commit'
    lock = {'repository': 'unused', 'revision': revision}
    rename = Path.rename
    attempts = 0

    def git(command, **options):
        match command[1:]:
            case ['init', checkout]:
                checkout.mkdir()
                (checkout / 'fetched').write_text(revision, encoding='utf-8')
            case ['-C', directory, 'rev-parse', 'HEAD']:
                return subprocess.CompletedProcess(command, 0,
                                                   (directory / 'fetched').read_text(encoding='utf-8'))
        return subprocess.CompletedProcess(command, 0, '')

    def locked_checkout(checkout, destination):
        nonlocal attempts
        assert destination == source
        attempts += 1
        if attempts <= 2:
            error = PermissionError(errno.EACCES, 'Access is denied', str(checkout))
            error.winerror = 5
            raise error
        return rename(checkout, destination)

    with patch.object(installer.subprocess, 'run', side_effect=git):
        with patch.object(Path, 'rename', locked_checkout):
            installer.ensure_source(source, lock)
    assert attempts == 3 and (source / 'fetched').is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llvm-root', type=Path, default=ROOT / '.deps/llvm23')
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--sdk', type=Path, help='Use an existing SDK for the consumer checks')
    args = parser.parse_args()
    llvm = args.llvm_root.resolve()
    sys.path.insert(0, str(ROOT / 'scripts'))
    import install_triton
    from msvc_environment import ensure_msvc_environment

    with tempfile.TemporaryDirectory(prefix='udoncl-triton-sdk-') as directory:
        temp = Path(directory)
        check_source_publication(install_triton, temp)
        ensure_msvc_environment(temp / 'compiler-env')
        (temp / 'CMakeLists.txt').write_text(f'''cmake_minimum_required(VERSION 3.30)
project(triton_sdk_consumer LANGUAGES C CXX)
set(VRC_LLVM_VERSION 23.1.4)
set(RECIPE_ROOT "{ROOT.as_posix()}" CACHE PATH "Triton SDK recipe checkout")
include("${{RECIPE_ROOT}}/cmake/VRCFindLLVM.cmake")
include("${{RECIPE_ROOT}}/cmake/VRCTritonIR.cmake")
if(TEST_TRITON_DISABLED)
  if(TARGET TritonIR)
    message(FATAL_ERROR "Triton IR is present after opting out")
  endif()
  return()
endif()
add_executable(parse main.cpp)
target_compile_features(parse PRIVATE cxx_std_20)
target_link_libraries(parse PRIVATE TritonIR MLIRParser)
''', encoding='utf-8')
        (temp / 'main.cpp').write_text('''#include "triton/Dialect/Triton/IR/Dialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
int main(int argc, char **argv) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::triton::TritonDialect>();
  return argc != 2 || !mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
}
''', encoding='utf-8')
        configure = ('cmake', '-S', temp, '-B', temp / 'consumer', '-G', 'Ninja',
                     '-DCMAKE_BUILD_TYPE=Release', f'-DVRC_LLVM_ROOT={llvm}')
        package = temp / 'sdk'
        run(*configure, '-DUDONCL_ENABLE_TRITON=ON', f'-DUDONCL_TRITON_ROOT={package}',
            error='install_triton.py')
        installer = (sys.executable, ROOT / 'scripts/install_triton.py',
                     f'--llvm-root={llvm}', '--jobs=2')
        if args.sdk:
            shutil.copytree(args.sdk, package)
        else:
            source = args.source_dir or temp / 'source'
            run(*installer, f'--prefix={package}', f'--source-dir={source.resolve()}',
                f'--build-dir={temp / "build"}')
        run(*installer, f'--prefix={package}', f'--source-dir={temp / "unused"}')
        assert not (temp / 'unused').exists()
        moved = temp / '.deps/triton'
        moved.parent.mkdir()
        shutil.move(package, moved)
        run(*installer, f'--prefix={moved}', '--check')
        crlf_checkout = temp / 'crlf-checkout'
        shutil.copytree(ROOT / 'cmake', crlf_checkout / 'cmake')
        (crlf_checkout / 'scripts').mkdir()
        crlf_installer = crlf_checkout / 'scripts/install_triton.py'
        shutil.copyfile(ROOT / 'scripts/install_triton.py', crlf_installer)
        for relative in ('cmake/VRCFindLLVM.cmake', 'cmake/triton-lock.json'):
            text = crlf_checkout / relative
            text.write_bytes(text.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
        run(sys.executable, crlf_installer, f'--llvm-root={llvm}', f'--prefix={moved}', '--check')
        run(*configure, '-DUDONCL_ENABLE_TRITON=AUTO', '-DUDONCL_TRITON_ROOT=',
            f'-DRECIPE_ROOT={crlf_checkout}')
        run('cmake', '--build', temp / 'consumer', '--parallel', '2')
        executable = temp / 'consumer' / ('parse.exe' if sys.platform == 'win32' else 'parse')
        run(executable, ROOT / 'tests/infrastructure/triton/vector_add.ttir')
        run(*configure, '-DUDONCL_ENABLE_TRITON=OFF', '-DTEST_TRITON_DISABLED=ON')
        header = moved / 'include/triton/Dialect/Triton/IR/Dialect.h.inc'
        header.write_text('corrupted SDK', encoding='utf-8')
        run(*installer, f'--prefix={moved}', '--check', error='contents')


if __name__ == '__main__':
    main()
