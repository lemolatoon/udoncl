"""Check the generic repo-owned ONNX frontend orchestration."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'onnx_mlir_compiler', ROOT / 'scripts/compile_onnx_mlir.py')
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)


class CompileONNXMLIRTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix='udoncl ONNX compile test ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / 'model.onnx'
        self.model.write_bytes(b'onnx')
        self.frontend = self.root / 'udoncl-onnx-frontend'
        self.frontend.write_text('tool', encoding='utf-8')
        self.output = self.root / 'out/model.mlir'

    def run_pipeline(self, content, dimensions=(), input_shapes=(),
                     lower_to_host=False, static_data_directory=None,
                     dimension_bounds=(), dimension_aliases=(), **options):
        def run(command, check):
            self.assertTrue(check)
            prefix = ('--udoncl-externalize-onnx-initializers='
                      'static-data-directory=')
            for argument in command:
                if str(argument).startswith(prefix):
                    sidecar = Path(str(argument)[len(prefix):])
                    sidecar.mkdir(parents=True)
                    (sidecar / 'tensor_0.bytes').write_bytes(b'weights')
            output = Path(command[command.index('-o') + 1])
            if isinstance(content, bytes):
                output.write_bytes(content)
            else:
                output.write_text(content, encoding='utf-8')
            return mock.Mock(returncode=0)

        with mock.patch.object(compiler.subprocess, 'run', side_effect=run) as call:
            compiler.canonicalize(
                self.model, self.output, self.frontend, dimensions,
                input_shapes, lower_to_host, static_data_directory,
                dimension_bounds=dimension_bounds,
                dimension_aliases=dimension_aliases, **options)
        return call.call_args.args[0]

    def test_frontend_imports_and_runs_upstream_passes_in_one_process(self):
        command = self.run_pipeline('onnx.Return\n')
        self.assertEqual(command[0], self.frontend)
        self.assertEqual(command[1], self.model.resolve())
        for option in ('--shape-inference',
                       '--simplify-shape-related-ops-onnx',
                       '--constprop-onnx', '--standard-func-return',
                       '--canonicalize'):
            self.assertIn(option, command)
        self.assertIn('--mlir-elide-elementsattrs-if-larger=64', command)
        self.assertTrue(self.output.is_file())

    def test_contrib_results_are_typed_before_any_other_pass(self):
        # The importer types a GatherBlockQuantized result like its packed
        # data; the module only verifies once the contract type is set, so
        # this runs before the first pass that verifies it.
        command = self.run_pipeline('onnx.Return\n')
        self.assertEqual(command[2], '--udoncl-type-onnx-contrib-results')
        self.assertTrue(str(command[3]).startswith(
            '--udoncl-specialize-onnx-inputs='))

    def test_resize_is_upgraded_before_shape_inference(self):
        # ONNX-MLIR infers the shape of the opset 19 Resize only.
        command = self.run_pipeline('onnx.Return\n')
        self.assertLess(command.index('--udoncl-upgrade-onnx-resize'),
                        command.index('--udoncl-infer-onnx-shapes'))
        self.assertLess(command.index('--udoncl-upgrade-onnx-resize'),
                        command.index('--shape-inference'))

    def test_reshape_shape_operands_are_checked_before_shape_inference(self):
        # ONNX-MLIR's Reshape shape inference crashes on a shape operand of
        # unknown length; specialization gives graph inputs their shapes.
        command = self.run_pipeline('onnx.Return\n')
        check = command.index('--udoncl-check-onnx-reshape-shape-operands')
        self.assertTrue(str(command[check - 2]).startswith(
            '--udoncl-specialize-onnx-inputs='))
        self.assertLess(check, command.index('--shape-inference'))

    def test_shape_simplification_runs_to_a_fixed_point(self):
        # simplify-shape-related-ops-onnx stops after three rounds.
        command = self.run_pipeline('onnx.Return\n')
        fixed = command.index('--udoncl-simplify-onnx-shapes-to-fixed-point')
        self.assertEqual(command[fixed - 1], '--constprop-onnx')
        self.assertLess(fixed, command.index('--standard-func-return'))

    def test_folded_constants_are_raised_before_shape_inference(self):
        # ONNX-MLIR folds and infers from onnx.Constant only.
        command = self.run_pipeline('onnx.Return\n')
        raised = command.index('--udoncl-raise-arith-constants-to-onnx')
        self.assertEqual(command[raised - 1], '--udoncl-infer-onnx-shapes')
        self.assertLess(raised, command.index('--shape-inference'))

    def test_gather_indices_are_normalized_before_shape_simplification(self):
        # simplify-shape-related-ops-onnx misreads negative Gather indices.
        command = self.run_pipeline('onnx.Return\n')
        self.assertLess(command.index('--shape-inference'),
                        command.index('--udoncl-normalize-onnx-gather-indices'))
        self.assertLess(command.index('--udoncl-normalize-onnx-gather-indices'),
                        command.index('--simplify-shape-related-ops-onnx'))

    def test_shape_specialization_is_repo_owned(self):
        command = self.run_pipeline(
            'onnx.Return\n', dimensions=['batch_size=1'],
            input_shapes=['attention_mask=1,4'])
        option = next(value for value in command if str(value).startswith(
            '--udoncl-specialize-onnx-inputs='))
        self.assertIn('dimensions=batch_size=1', option)
        self.assertIn('input-shapes=attention_mask=1,4', option)
        self.assertIn('dimension-bounds= ', option)
        self.assertIn('--udoncl-infer-onnx-shapes', command)

    def test_bounded_dimensions_stay_dynamic_in_specialization(self):
        command = self.run_pipeline(
            'onnx.Return\n', dimensions=['batch_size=1'],
            dimension_bounds=['past_sequence_length=511', 'other=4'])
        option = next(value for value in command if str(value).startswith(
            '--udoncl-specialize-onnx-inputs='))
        self.assertIn('dimensions=batch_size=1 ', option)
        self.assertIn(
            'dimension-bounds=past_sequence_length=511;other=4 ', option)

    def test_dimension_aliases_reach_specialization(self):
        command = self.run_pipeline(
            'onnx.Return\n', dimensions=['batch_size=1'],
            dimension_bounds=['past_sequence_length=511'],
            dimension_aliases=[
                'total_sequence_length=past_sequence_length+1'])
        option = next(value for value in command if str(value).startswith(
            '--udoncl-specialize-onnx-inputs='))
        self.assertIn(
            'dimension-aliases='
            'total_sequence_length=past_sequence_length+1 ', option)

    def test_device_budget_reaches_attention_partition_before_host_planning(self):
        command = self.run_pipeline(
            b'host bytecode', lower_to_host=True,
            device_work_budget='host_cost=16384,device_cost=67108864,fragment_weight=19',
            device_texel_format='rgba32_float')
        option = ('--udoncl-split-onnx-oversized-batched-products='
                  'device-cost-budget=67108864 fragment-weight=19 '
                  'device-texel-format=rgba32_float emit-loop-plans=true')
        self.assertIn(option, command)
        self.assertLess(command.index('--udoncl-split-onnx-oversized-batched-products'),
                        command.index(option))
        self.assertLess(command.index(option),
                        command.index('--udoncl-plan-onnx-host-graph'))
        baseline = self.run_pipeline(b'baseline bytecode', lower_to_host=True)
        self.assertIn('--udoncl-split-onnx-oversized-batched-products', baseline)
        self.assertNotIn(option, baseline)

    def test_host_lowering_is_one_repo_owned_pipeline(self):
        command = self.run_pipeline(b'host bytecode', lower_to_host=True)
        for option in ('--udoncl-bound-onnx-shape-operands',
                       '--udoncl-simplify-onnx-empty-concat',
                       '--udoncl-simplify-onnx-views',
                       '--udoncl-fold-onnx-repeated-matmul-operand',
                       '--udoncl-materialize-onnx-constants',
                       '--udoncl-merge-onnx-sibling-matmulnbits',
                       '--udoncl-lower-onnx-to-host',
                       '--udoncl-validate-onnx-host-graph',
                       '--udoncl-plan-onnx-host-graph',
                       '--udoncl-materialize-onnx-host-model-registry',
                       '--udoncl-attach-onnx-host-metadata',
                       '--udoncl-finalize-onnx-host',
                       '--udoncl-cleanup-onnx-host-source',
                       '--emit-bytecode'):
            self.assertIn(option, command)
        # The Host globals name the model by the name its session is
        # created by: "model" when no name is given.
        globals_option = (
            '--udoncl-materialize-onnx-host-globals=model-name=model')
        self.assertIn(globals_option, command)
        self.assertLess(command.index('--udoncl-simplify-onnx-views'),
                        command.index('--udoncl-materialize-onnx-constants'))
        # The decompositions match ranked operators and leave shapes for
        # the bounded shape analysis to infer.
        decompositions = [
            index for index, value in enumerate(command)
            if str(value).startswith('--udoncl-decompose-onnx-')]
        self.assertTrue(decompositions)
        self.assertEqual(
            command[decompositions[0] - 1], '--udoncl-infer-onnx-shapes')
        self.assertEqual(
            command[decompositions[-1] + 1], '--udoncl-infer-onnx-shapes')
        self.assertLess(
            decompositions[-1],
            command.index('--udoncl-bound-onnx-shape-operands'))
        # The repeated-operand fold matches the Expand and Reshape views the
        # view simplification leaves, and its shape operands are materialized
        # with the other constants.
        self.assertLess(
            command.index('--udoncl-simplify-onnx-views'),
            command.index('--udoncl-fold-onnx-repeated-matmul-operand'))
        self.assertLess(
            command.index('--udoncl-fold-onnx-repeated-matmul-operand'),
            command.index('--udoncl-materialize-onnx-constants'))
        # Merged MatMulNBits weights are stacked from materialized constants
        # and must still be initializers when those are externalized.
        self.assertLess(
            command.index('--udoncl-materialize-onnx-constants'),
            command.index('--udoncl-merge-onnx-sibling-matmulnbits'))
        externalize = next(
            index for index, value in enumerate(command)
            if str(value).startswith(
                '--udoncl-externalize-onnx-initializers='))
        self.assertLess(
            command.index('--udoncl-merge-onnx-sibling-matmulnbits'),
            externalize)
        # Deduplication compares the payloads of every initializer and graph
        # constant record, so it runs once both are externalized and before
        # the Host graph reads their resource ids.
        constants = next(
            index for index, value in enumerate(command)
            if str(value).startswith(
                '--udoncl-externalize-onnx-graph-constants='))
        deduplicate = next(
            index for index, value in enumerate(command)
            if str(value).startswith(
                '--udoncl-deduplicate-onnx-static-tensors='))
        self.assertLess(externalize, constants)
        self.assertEqual(deduplicate, constants + 1)
        self.assertLess(deduplicate,
                        command.index('--udoncl-lower-onnx-to-host'))
        self.assertEqual(
            command[deduplicate].split('static-data-directory=', 1)[1],
            command[externalize].split('static-data-directory=', 1)[1])
        self.assertLess(command.index('--udoncl-validate-onnx-host-graph'),
                        command.index('--udoncl-plan-onnx-host-graph'))
        self.assertLess(command.index('--udoncl-plan-onnx-host-graph'),
                        command.index(globals_option))
        self.assertLess(
            command.index(globals_option),
            command.index('--udoncl-materialize-onnx-host-model-registry'))
        self.assertLess(
            command.index('--udoncl-materialize-onnx-host-model-registry'),
            command.index('--udoncl-attach-onnx-host-metadata'))
        self.assertLess(command.index('--udoncl-attach-onnx-host-metadata'),
                        command.index('--udoncl-finalize-onnx-host'))
        self.assertLess(command.index('--udoncl-finalize-onnx-host'),
                        command.index('--udoncl-cleanup-onnx-host-source'))
        self.assertEqual(self.output.read_bytes(), b'host bytecode')

    def test_host_lowering_moves_static_payloads_transactionally(self):
        sidecar = self.root / 'out/static-tensors'
        self.run_pipeline(b'host bytecode', lower_to_host=True,
                          static_data_directory=sidecar)
        self.assertEqual((sidecar / 'tensor_0.bytes').read_bytes(), b'weights')


if __name__ == '__main__':
    unittest.main()
