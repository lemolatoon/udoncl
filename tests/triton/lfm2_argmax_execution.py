"""Execute the Triton LFM2 selector with the native UdonCL fragment renderer.

An optional pinned chat oracle checks autoregressive selection against the
real q4 model. ONNX Runtime computes each logit row, UdonCL chooses its next
token, and the model consumes that token for the next step.
"""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


VOCAB = 64400
LOGITS = 65536
EOS = 7
KERNEL = 'lfm2_argmax_triton'
ROOT = Path(__file__).resolve().parents[2]


def run(argv, **kwargs):
    command = [str(item) for item in argv]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300, **kwargs)
    assert result.returncode == 0, (command, result.stdout, result.stderr)
    return result.stdout.strip()


class Selector:
    def __init__(self, args):
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        carrier = output / 'argmax.mlir'
        run([args.optimizer, Path(__file__).with_name('lfm2_argmax.ttir'),
             '--vrc-lower-triton-to-gather=buffer-sizes=65536,1 program-grid=1,1,1',
             '--canonicalize', '-o', carrier])
        config = output / 'argmax.json'
        config.write_text(json.dumps({
            'schema_version': 1, 'profile': 'gather-f32', 'kernel': KERNEL,
            'kernel_id': 1000, 'words': 1, 'global_size': [1, 1, 1],
            'local_size': [1, 1, 1], 'global_offset': [0, 0, 0],
            'input_words': [LOGITS], 'texel_format': 'rgba32_float',
        }), encoding='utf-8')
        bundle = output / 'bundle'
        run([args.compiler, '--emit-native-device-bundle', config,
             '--device-mlir', carrier, '-o', bundle])
        fragment = bundle / 'kernels/kernel_1000.hlsl'
        vertex = output / 'fullscreen.hlsl'
        vertex.write_text(
            'float4 vert(uint id : SV_VertexID) : SV_Position { '
            'return float4(id == 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0, 1); }\n',
            encoding='utf-8',
        )
        self.runner = args.runner
        self.environment = dict(os.environ, UDONCL_NATIVE_RESIDENT='1',
                                UDONCL_NATIVE_SHADER_CACHE=str(output / 'shaders'))
        self.input = output / 'logits.bin'
        self.output = output / 'selected.bin'
        self.trace = output / 'select.trace'
        # The native trace declares the physical RGBA32 target. Only its first
        # word is the kernel's logical output. The logits have their own pitch.
        self.trace.write_text('\n'.join((
            f'vertex {vertex.as_posix()}',
            f'fused {KERNEL} {fragment.as_posix()} 4 4 1 1 0 {LOGITS} 4 8192',
            f'buffer 1 {LOGITS}',
            'buffer 2 4',
            'fill 2 ffffffff',
            f'load 1 {4 * LOGITS} {self.input.as_posix()}',
            f'dispatch {KERNEL} 2 1 2',
            f'save 2 1 {self.output.as_posix()}',
        )) + '\n', encoding='utf-8')

    def __call__(self, logits):
        assert len(logits) == 4 * LOGITS
        self.input.write_bytes(logits)
        summary = run([self.runner, self.trace], env=self.environment)
        assert 'draws=1 ' in summary, summary
        return struct.unpack('<I', self.output.read_bytes())[0]


def check_edge_cases(select):
    for winners in ((0,), (332, 61111), (VOCAB - 1,)):
        row = [-8.0] * VOCAB + [111.0] * (LOGITS - VOCAB)
        for index in winners:
            row[index] = -1.0
        assert select(struct.pack(f'<{LOGITS}f', *row)) == winners[0], winners


def check_conversation(select, oracle):
    from tokenizers import Tokenizer

    sys.path.insert(0, str(ROOT / 'tests/boundary'))
    from lfm2_chat_oracle import Model, load

    reference = json.loads(oracle.read_text(encoding='utf-8'))
    fetch = load('fetch_lfm2_onnx', ROOT / 'scripts/fetch_lfm2_onnx.py')
    tokenizer_fetch = load('fetch_lfm2_tokenizer', ROOT / 'scripts/fetch_lfm2_tokenizer.py')
    assert reference['schema'] == 'udoncl.lfm2-chat-oracle.v1'
    assert reference['model_sha256'] == fetch.MODEL_SHA256
    tokenizer_path = tokenizer_fetch.ensure(tokenizer_fetch.default_cache(), offline=True)
    assert tokenizer_path.name == reference['tokenizer_bundle']
    tokenizer = Tokenizer.from_file(str(tokenizer_path / 'tokenizer.json'))
    assert tokenizer.get_vocab_size() == VOCAB
    model = Model(str(fetch.ensure(fetch.default_cache(), offline=True)))

    position = 0
    previous = []

    def step(token):
        nonlocal position
        result = model.step(token, position)
        position += 1
        return result

    for turn, expected in enumerate([reference, *reference['turns']], 1):
        if previous:
            closing = [previous[-1]]
            if previous[-1] != EOS:
                closing.append(EOS)
            prompt = closing + expected['turn_tokens']
        else:
            prompt = expected['prompt_tokens']
        for token in prompt:
            logits = step(token)
        actual = []
        for index in range(expected['max_new_tokens']):
            token = select(logits.astype('<f4', copy=False).tobytes())
            assert token == expected['generated_tokens'][index], (turn, index, token)
            actual.append(token)
            if token == EOS or len(actual) == expected['max_new_tokens']:
                break
            logits = step(token)
        assert actual == expected['generated_tokens'], (turn, actual)
        assert tokenizer.decode(actual, skip_special_tokens=True) == expected['generated_text']
        print(f'lfm2_triton_argmax turn={turn} tokens={actual} eos={actual[-1] == EOS}')
        previous = actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler', type=Path)
    parser.add_argument('optimizer', type=Path)
    parser.add_argument('runner', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--oracle', type=Path, help='Pinned LFM2 chat-oracle.json')
    args = parser.parse_args()
    select = Selector(args)
    check_edge_cases(select)
    if args.oracle:
        check_conversation(select, args.oracle)
    print('lfm2_triton_argmax=passed')


if __name__ == '__main__':
    main()
