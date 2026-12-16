"""Exercise the AOT exporter with the pinned Triton Python frontend."""

import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


def main():
    repo = Path(__file__).resolve().parents[3]
    exporter = repo / 'scripts/triton/export_ttir.py'
    require_python = runpy.run_path(str(exporter))['require_compatible_python']
    for supported in ((3, 11, 0), (3, 15, 0)):
        require_python(supported)
    for unsupported in ((3, 10, 11), (3, 16, 0)):
        try:
            require_python(unsupported)
        except ValueError as error:
            assert 'requires Python >=3.11,<3.16' in str(error), error
        else:
            raise AssertionError(f'accepted unsupported Python {unsupported}')
    with tempfile.TemporaryDirectory() as directory:
        ttir = Path(directory) / 'vector_add.ttir'
        launch = Path(directory) / 'vector_add.json'
        command = [
            sys.executable,
            str(exporter),
            str(Path(__file__).with_name('vector_add.py')),
            '--kernel-name', 'add_kernel',
            '--signature', '*fp32,*fp32,*fp32,i32,256',
            '--num-warps', '4',
            '--grid', 'n_elements / 256 + (n_elements % 256 != 0),1,1',
            '--output', str(ttir),
            '--launch-metadata', str(launch),
        ]
        subprocess.run(command, check=True)
        ir = ttir.read_text(encoding='utf-8')
        for required in ('tt.func public @add_kernel', 'tt.get_program_id x', 'tt.make_range',
                         'end = 256', 'tt.addptr', 'tt.load', 'tt.store', 'arith.addf'):
            assert required in ir, required
        assert 'ttg.' not in ir
        assert ir == Path(__file__).with_name('vector_add.ttir').read_text(encoding='utf-8')
        assert json.loads(launch.read_text(encoding='utf-8')) == {
            'schema_version': 1,
            'kernel': 'add_kernel',
            'num_warps': 4,
            'grid': ['arg3 / 256 + (arg3 % 256 != 0)', '1', '1'],
            'arguments': [
                {'name': 'x', 'type': '*fp32'},
                {'name': 'y', 'type': '*fp32'},
                {'name': 'output', 'type': '*fp32'},
                {'name': 'n_elements', 'type': 'i32'},
            ],
        }
        named_like_dependency = Path(directory) / 'triton.py'
        named_like_dependency.write_bytes(Path(command[2]).read_bytes())
        renamed = command.copy()
        renamed[2] = str(named_like_dependency)
        subprocess.run(renamed, check=True)
        assert ttir.read_text(encoding='utf-8') == ir
        invalid = command.copy()
        invalid[invalid.index('--signature') + 1] = '*fp32,*fp32,*fp32,i32,i32'
        result = subprocess.run(invalid, capture_output=True, text=True)
        assert result.returncode != 0
        assert 'BLOCK_SIZE is constexpr' in result.stderr, result.stderr
        invalid_grid = command.copy()
        invalid_grid[invalid_grid.index('--grid') + 1] = 'x,1,1'
        result = subprocess.run(invalid_grid, capture_output=True, text=True)
        assert result.returncode != 0
        assert 'grid argument x must have an integer scalar type' in result.stderr


if __name__ == '__main__':
    main()
