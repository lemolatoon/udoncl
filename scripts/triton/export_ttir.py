"""Export TTIR text and, optionally, host launch metadata for a Triton kernel.

Install the upstream Triton wheel with `python -m pip install triton==3.9.0`.
Run this script in that environment, for example on Linux or in WSL. The
exporter executes the supplied Python module to find its @triton.jit function.
Triton uses an SM80 frontend configuration and stops after generating TTIR.

Example:
    python scripts/triton/export_ttir.py vector_add.py --kernel-name add_kernel \
        --signature '*fp32,*fp32,*fp32,i32,256' --num-warps 4 --output add.ttir \
        --grid 'arg3 / 256 + (arg3 % 256 != 0),1,1' --launch-metadata add.json

In a grid expression, arg0, arg1, etc. refer to the runtime arguments following
constexpr specialization. The grid is recorded separately for the host linker.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys


TRITON_VERSION = '3.9.0'
SIGNATURE_TYPE = re.compile(r'(?:\*k?)?(?:[iu](?:1|8|16|32|64)|bf16|fp(?:16|32|64|8e4nv|8e4b8|8e5|8e5b16|8e4b15))')
GRID_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def load_kernel(path, name, jit_function):
    source_id = hashlib.sha256(str(path).encode('utf-8')).hexdigest()
    spec = importlib.util.spec_from_file_location(f'_udoncl_triton_source_{source_id}', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'expected a Python source file: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    kernel = getattr(module, name, None)
    if not isinstance(kernel, jit_function) or kernel.is_gluon():
        raise ValueError(f'{name} in {path} must be an @triton.jit function')
    return kernel


def parse_signature(kernel, value):
    entries = [entry.strip() for entry in value.split(',')]
    if len(entries) != len(kernel.params):
        raise ValueError(f'expected {len(kernel.params)} signature entries for {kernel.__name__}, got {len(entries)}')
    signature = {}
    constants = {}
    for param, entry in zip(kernel.params, entries):
        if SIGNATURE_TYPE.fullmatch(entry):
            if param.is_constexpr:
                raise ValueError(f'{param.name} is constexpr and needs a numeric literal')
            signature[param.name] = entry
            continue
        try:
            constants[param.name] = int(entry)
        except ValueError:
            try:
                constants[param.name] = float(entry)
            except ValueError as error:
                raise ValueError(f'invalid signature entry for {param.name}: {entry!r}') from error
        signature[param.name] = 'constexpr'
    return signature, constants


def canonical_grid(grid, runtime_arguments):
    if grid is None:
        return None
    positions = {name: index for index, (name, _) in enumerate(runtime_arguments)}
    for index in range(len(runtime_arguments)):
        positions[f'arg{index}'] = index

    def replace_identifier(match):
        name = match.group(0)
        if name not in positions:
            raise ValueError(f'grid refers to an unknown runtime argument: {name}')
        index = positions[name]
        if runtime_arguments[index][1][0] not in 'iu':
            raise ValueError(f'grid argument {name} must have an integer scalar type')
        return f'arg{index}'

    return [GRID_IDENTIFIER.sub(replace_identifier, dimension) for dimension in grid]


def require_compatible_python(version):
    if not (3, 11) <= version[:2] < (3, 16):
        found = '.'.join(map(str, version[:3]))
        raise ValueError(f'Triton {TRITON_VERSION} requires Python >=3.11,<3.16, found {found}')


def export(args):
    require_compatible_python(sys.version_info)
    try:
        import triton
    except ImportError as error:
        raise ValueError(f'install upstream Triton with python -m pip install triton=={TRITON_VERSION}') from error
    if triton.__version__ != TRITON_VERSION:
        raise ValueError(f'Triton {TRITON_VERSION} is required, found {triton.__version__}')

    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, make_backend
    from triton.runtime.jit import JITFunction

    kernel = load_kernel(args.source.resolve(), args.kernel_name, JITFunction)
    signature, constants = parse_signature(kernel, args.signature)
    runtime_arguments = [(name, ty) for name, ty in signature.items() if name not in constants]
    grid = canonical_grid(args.grid, runtime_arguments)
    target = GPUTarget('cuda', 80, 32)
    backend = make_backend(target)
    options = backend.parse_options({'num_warps': args.num_warps, 'enable_fp_fusion': False})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(kernel, signature, constexprs=constants)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    module = backend.make_ttir(module, {}, options, target.arch)
    args.output.write_text(module.str_nodebug().rstrip() + '\n', encoding='utf-8')
    if args.launch_metadata:
        launch = {
            'schema_version': 1,
            'kernel': module.get_entry_func_name(),
            'num_warps': args.num_warps,
            'grid': grid,
            'arguments': [{'name': name, 'type': ty} for name, ty in runtime_arguments],
        }
        args.launch_metadata.write_text(json.dumps(launch, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Export TTIR from an upstream @triton.jit kernel.')
    parser.add_argument('source', type=Path)
    parser.add_argument('--kernel-name', required=True)
    parser.add_argument('--signature', required=True, help='Comma-separated Triton types and constexpr literals')
    parser.add_argument('--num-warps', type=int, default=4)
    parser.add_argument('--grid', help='Three comma-separated launch expressions referring to arg0, arg1, etc.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--launch-metadata', type=Path)
    args = parser.parse_args()
    if args.num_warps < 1 or args.num_warps & (args.num_warps - 1):
        parser.error('--num-warps must be a positive power of two')
    if args.grid is not None:
        if args.launch_metadata is None:
            parser.error('--grid requires --launch-metadata')
        args.grid = [dimension.strip() for dimension in args.grid.split(',')]
        if len(args.grid) != 3 or not all(args.grid):
            parser.error('--grid expects three nonempty comma-separated launch expressions')
    if args.launch_metadata and args.output.resolve() == args.launch_metadata.resolve():
        parser.error('--output and --launch-metadata must be different files')
    try:
        export(args)
    except Exception as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
