"""Orchestrate the locked C++ ONNX import and MLIR pass pipeline."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def attention_partition_passes(device_work_budget, device_texel_format):
    option = '--udoncl-split-onnx-oversized-batched-products'
    if not device_work_budget:
        return [option]
    settings = dict(part.split('=', 1) for part in device_work_budget.split(','))
    if 'device_cost' not in settings:
        return [option]
    budget = (
        f'{option}=device-cost-budget={int(settings["device_cost"])} '
        f'fragment-weight={int(settings.get("fragment_weight", "16"))} '
        f'device-texel-format={device_texel_format}'
    )
    if device_texel_format != 'rgba32_float':
        return [budget]
    # First divide products which exceed the Device buffer contract. The
    # second pass can plan bounded loops over the resulting dense heads.
    return [option, f'{budget} emit-loop-plans=true']


def canonicalize(
    model,
    output,
    frontend,
    dimensions=(),
    input_shapes=(),
    lower_to_host=False,
    static_data_directory=None,
    host_metadata=None,
    dimension_bounds=(),
    dimension_aliases=(),
    model_name='model',
    device_work_budget='',
    device_texel_format='rgba8_unorm',
    rms_norm_device_variant=None,
):
    model = model.resolve()
    output = output.resolve()
    if not model.is_file():
        raise RuntimeError(f'ONNX model does not exist: {model}')
    if not frontend.is_file():
        raise RuntimeError(f'UdonCL ONNX frontend does not exist: {frontend}')
    rms_norm_pass = []
    if rms_norm_device_variant:
        if not lower_to_host:
            raise RuntimeError('RMSNorm device variant requires --lower-to-host')
        reduce, finalize = (path.resolve() for path in rms_norm_device_variant)
        if not reduce.is_file() or not finalize.is_file():
            raise RuntimeError('RMSNorm device variant requires two existing MLIR files')
        rms_norm_pass.append('--udoncl-import-rms-norm-device-variant='
                             f'reduce={json.dumps(reduce.as_posix())} '
                             f'finalize={json.dumps(finalize.as_posix())}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix=output.name + '.onnx-mlir-', dir=output.parent) as temporary:
        temporary = Path(temporary)
        transformed = temporary / output.name
        temporary_static_data = temporary / 'static-tensors'
        temporary_metadata = temporary / 'host-metadata.json'
        specialization = (
            '--udoncl-specialize-onnx-inputs=' +
            f'dimensions={";".join(dimensions)} ' +
            f'dimension-bounds={";".join(dimension_bounds)} ' +
            f'dimension-aliases={";".join(dimension_aliases)} ' +
            f'input-shapes={";".join(input_shapes)}')
        # The importer types a contrib-op result like its first input; the
        # module verifies only once those results have their contract types.
        # ONNX-MLIR infers the shape of the opset 19 Resize only, so older
        # ones are upgraded before shape inference.
        command = [
            frontend, model, '--udoncl-type-onnx-contrib-results',
            specialization, '--udoncl-upgrade-onnx-resize',
            # ONNX-MLIR's Reshape shape inference crashes on a shape
            # operand of unknown length.
            '--udoncl-check-onnx-reshape-shape-operands',
            '--udoncl-infer-onnx-shapes',
            # ONNX-MLIR folds and infers from onnx.Constant only.
            '--udoncl-raise-arith-constants-to-onnx',
            '--verify-each=false', '--shape-inference',
            # The shape simplification misreads negative Gather indices.
            '--udoncl-normalize-onnx-gather-indices',
            '--simplify-shape-related-ops-onnx', '--constprop-onnx',
            # The shape simplification above stops after three rounds.
            '--udoncl-simplify-onnx-shapes-to-fixed-point',
            '--standard-func-return', '--canonicalize',
        ]
        if lower_to_host:
            command.extend([
                '--udoncl-canonicalize-onnx-library-patterns',
                '--udoncl-infer-onnx-shapes',
                # Contrib and composite operators become operators UdonCL
                # lowers once every shape is known.
                '--udoncl-decompose-onnx-split',
                '--udoncl-decompose-onnx-depthwise-conv',
                '--udoncl-decompose-onnx-conv-bias',
                '--udoncl-decompose-onnx-gemm',
                '--udoncl-fold-onnx-reduce-mean-axes',
                '--udoncl-decompose-onnx-rotary-embedding',
                '--udoncl-decompose-onnx-group-query-attention',
                '--udoncl-infer-onnx-shapes',
                *attention_partition_passes(device_work_budget, device_texel_format),
                '--udoncl-bound-onnx-shape-operands',
                '--udoncl-simplify-onnx-empty-concat',
                '--udoncl-simplify-onnx-views',
                '--udoncl-fold-onnx-repeated-matmul-operand',
                '--udoncl-materialize-onnx-constants',
                '--udoncl-merge-onnx-sibling-matmulnbits',
                '--udoncl-externalize-onnx-initializers=' +
                f'static-data-directory={temporary_static_data}',
                '--udoncl-externalize-onnx-graph-constants=' +
                f'static-data-directory={temporary_static_data}',
                # Byte-identical payloads (a tied embedding and output
                # projection) are stored once.
                '--udoncl-deduplicate-onnx-static-tensors=' +
                f'static-data-directory={temporary_static_data}',
                '--udoncl-lower-onnx-to-host',
                '--udoncl-validate-onnx-host-graph',
                '--udoncl-plan-onnx-host-graph',
                # The name udononnxCreateSession names the model by.
                f'--udoncl-materialize-onnx-host-globals=model-name={model_name}',
                '--udoncl-materialize-onnx-host-model-registry',
                '--udoncl-attach-onnx-host-metadata',
                *rms_norm_pass,
                '--udoncl-finalize-onnx-host',
                '--udoncl-cleanup-onnx-host-source',
                '--canonicalize',
                '--udoncl-emit-onnx-host-metadata=' +
                f'output={temporary_metadata}',
                '--emit-bytecode',
            ])
        else:
            command.extend([
                '--mlir-print-debuginfo',
                '--mlir-elide-elementsattrs-if-larger=64',
            ])
        command.extend(['-o', transformed])
        subprocess.run(command, check=True)
        if lower_to_host:
            if static_data_directory is not None:
                static_data_directory = static_data_directory.resolve()
                static_data_directory.parent.mkdir(parents=True, exist_ok=True)
                if static_data_directory.exists():
                    shutil.rmtree(static_data_directory)
                os.replace(temporary_static_data, static_data_directory)
            if host_metadata is not None:
                host_metadata = host_metadata.resolve()
                host_metadata.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temporary_metadata, host_metadata)
        os.replace(transformed, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--frontend', type=Path, required=True,
                        help=argparse.SUPPRESS)
    parser.add_argument('--dimension', action='append', default=[])
    parser.add_argument('--input-shape', action='append', default=[])
    parser.add_argument('--dimension-bound', action='append', default=[])
    parser.add_argument('--dimension-alias', action='append', default=[])
    parser.add_argument('--lower-to-host', action='store_true')
    parser.add_argument('--static-data-directory', type=Path)
    parser.add_argument('--host-metadata', type=Path)
    parser.add_argument('--device-work-budget', default='')
    parser.add_argument('--rms-norm-device-variant', type=Path, nargs=2,
                        metavar=('REDUCE_MLIR', 'FINALIZE_MLIR'))
    parser.add_argument('--device-texel-format', default='rgba8_unorm',
                        choices=('rgba8_unorm', 'rgba32_float'))
    parser.add_argument('--model-name', default='model',
                        help='the name udononnxCreateSession names the '
                        'model by')
    args = parser.parse_args()
    try:
        canonicalize(args.model, args.output, args.frontend.resolve(),
                     args.dimension,
                     args.input_shape, args.lower_to_host,
                     args.static_data_directory, args.host_metadata,
                     dimension_bounds=args.dimension_bound,
                     dimension_aliases=args.dimension_alias,
                     model_name=args.model_name,
                     device_work_budget=args.device_work_budget,
                     device_texel_format=args.device_texel_format,
                     rms_norm_device_variant=args.rms_norm_device_variant)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
