using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using UnityEditor.PackageManager;
using UnityEngine;
using VRC.Udon.Common.Interfaces;
using VRC.Udon.Editor;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    /// <summary>
    /// End-to-end Unity fixture for MCP-driven validation. OneTimeSetUp stages
    /// the emitted lowering artifact in Library, tests assemble and execute it
    /// on the SDK IUdonVM, and OneTimeTearDown removes every staged file. The
    /// World bundle test separately covers the SDK .uasm Asset importer.
    /// </summary>
    public sealed class UdonVmLoweringLifecycleTests
    {
        private const string TemporaryDirectory = "Library/UdonclLoweringIntegration";
        private const string TemporaryAssembly = TemporaryDirectory + "/scalar.uasm";
        private const string TemporaryContinuationAssembly =
            TemporaryDirectory + "/continuation.uasm";
        private const string TemporaryAsyncBufferAssembly =
            TemporaryDirectory + "/async-buffer.uasm";
        private string assemblyText;

        [OneTimeSetUp]
        public void SetupLoweredAssemblyAsset()
        {
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonVmLoweringLifecycleTests).Assembly
                );
            Assert.NotNull(package, "Could not resolve the UdonCL package root.");
            string fixture = Environment.GetEnvironmentVariable("UDONCL_LOWERED_UASM");
            if (string.IsNullOrWhiteSpace(fixture))
            {
                string repository = Path.GetFullPath(
                    Path.Combine(package.resolvedPath, "..", "..", "..")
                );
                string generated = Path.Combine(
                    repository,
                    "build",
                    "udoncl",
                    "tests",
                    "udon-scalar",
                    "scalar.uasm"
                );
                fixture = File.Exists(generated)
                    ? generated
                    : Path.Combine(
                        package.resolvedPath,
                        "Tests",
                        "Editor",
                        "Fixtures",
                        "scalar.uasm"
                    );
            }
            else
                fixture = Path.GetFullPath(fixture);
            Assert.That(File.Exists(fixture), "Missing compiler-emitted scalar.uasm fixture.");
            assemblyText = File.ReadAllText(fixture);
            string continuationFixture = Environment.GetEnvironmentVariable(
                "UDONCL_CONTINUATION_UASM"
            );
            if (string.IsNullOrWhiteSpace(continuationFixture))
            {
                string repository = Path.GetFullPath(
                    Path.Combine(package.resolvedPath, "..", "..", "..")
                );
                continuationFixture = Path.Combine(
                    repository,
                    "build",
                    "udoncl",
                    "tests",
                    "udon-scalar",
                    "continuation.uasm"
                );
            }
            else
                continuationFixture = Path.GetFullPath(continuationFixture);
            Assert.That(
                File.Exists(continuationFixture),
                "Missing compiler-emitted continuation.uasm fixture."
            );
            string asyncBufferFixture = Path.Combine(
                Path.GetDirectoryName(continuationFixture),
                "async-buffer.uasm"
            );
            Assert.That(
                File.Exists(asyncBufferFixture),
                "Missing compiler-emitted async-buffer.uasm fixture."
            );
            if (Directory.Exists(TemporaryDirectory))
                Directory.Delete(TemporaryDirectory, true);
            Directory.CreateDirectory(TemporaryDirectory);
            File.WriteAllText(TemporaryAssembly, assemblyText);
            File.Copy(continuationFixture, TemporaryContinuationAssembly, true);
            File.Copy(asyncBufferFixture, TemporaryAsyncBufferAssembly, true);
            Assert.That(File.Exists(TemporaryAssembly));
            Assert.That(File.Exists(TemporaryContinuationAssembly));
            Assert.That(File.Exists(TemporaryAsyncBufferAssembly));
        }

        [TestCase("__0_add", "__0_arg0__param", 17, "__0_arg1__param", 25, "__0___0_add__ret", 42)]
        [TestCase("__0_sum_to", "__2_arg0__param", 5, null, 0, "__0___0_sum_to__ret", 10)]
        public void IntegerLoweringExecutesOnSdkUdonVm(
            string entry,
            string arg0,
            int value0,
            string arg1,
            int value1,
            string resultSymbol,
            int expected
        )
        {
            IUdonProgram program = LoadProgram();
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol(arg0), value0);
            if (arg1 != null)
                heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol(arg1), value1);
            Execute(vm, program, entry);
            Assert.AreEqual(
                expected,
                heap.GetHeapVariable<int>(program.SymbolTable.GetAddressFromSymbol(resultSymbol))
            );
        }

        [TestCase(3.5f, -2.0f, -7.0f)]
        public void FloatMultiplicationLoweringExecutesOnSdkUdonVm(
            float value,
            float factor,
            float expected
        )
        {
            IUdonProgram program = LoadProgram();
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__1_arg0__param"),
                value
            );
            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__1_arg1__param"),
                factor
            );
            Execute(vm, program, "__0_scale");
            Assert.AreEqual(
                expected,
                heap.GetHeapVariable<float>(
                    program.SymbolTable.GetAddressFromSymbol("__0___0_scale__ret")
                ),
                1e-6f
            );
        }

        [TestCase(0.02f, 0)]
        [TestCase(0.30f, 2)]
        public void ControlFlowLoweringExecutesOnSdkUdonVm(float temperature, int expected)
        {
            IUdonProgram program = LoadProgram();
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__3_arg0__param"),
                temperature
            );
            Execute(vm, program, "__0_phase");
            Assert.AreEqual(
                expected,
                heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("__0___0_phase__ret")
                )
            );
        }

        [Test]
        public void FloatArrayLoadStoreLoweringExecutesOnSdkUdonVm()
        {
            IUdonProgram program = LoadProgram();
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            float[] input = { 1.0f, -2.0f, 3.5f, 2.0f };
            float[] output = { 0.0f };
            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__4_arg0__param"),
                input
            );
            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__2_arg1__param"),
                output
            );
            Execute(vm, program, "__0_array_sum");
            Assert.AreEqual(
                4.5f,
                heap.GetHeapVariable<float>(
                    program.SymbolTable.GetAddressFromSymbol("__0___0_array_sum__ret")
                ),
                1e-6f
            );
            Assert.AreEqual(4.5f, output[0], 1e-6f);
        }

        [Test]
        public void ContinuationFrameSurvivesUdonEventReturnAndResume()
        {
            IUdonProgram program = LoadProgram(TemporaryContinuationAssembly);
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol("__0_arg0__param"), 77);
            heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol("__0_arg1__param"), 0);
            heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol("__0_arg2__param"), 0);
            heap.SetHeapVariable(program.SymbolTable.GetAddressFromSymbol("__0_arg3__param"), 41);

            Execute(vm, program, "__0_resume");
            Assert.AreEqual(
                1,
                heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("__0_arg1__param")
                )
            );
            Assert.AreEqual(
                41,
                heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("__vrc_f6_frame_0_slot_1")
                )
            );

            heap.SetHeapVariable(
                program.SymbolTable.GetAddressFromSymbol("__vrc_f6_frame_0_slot_0"),
                1
            );
            Execute(vm, program, "__0_resume");
            Assert.AreEqual(
                42,
                heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("__0___0_resume__ret")
                )
            );
        }

        [Test]
        public void TwoAwaitStatesAdvanceAcrossSeparateUdonInvocations()
        {
            IUdonProgram program = LoadProgram(TemporaryAsyncBufferAssembly);
            IUdonVM vm = CreateVm(program);
            IUdonHeap heap = vm.InspectHeap();
            uint resumeAddress = program.SymbolTable.GetAddressFromSymbol(
                "__udoncl_async_resume_state"
            );
            uint completionAddress = program.SymbolTable.GetAddressFromSymbol(
                "__udoncl_async_completion_status"
            );
            uint commandAddress = program.SymbolTable.GetAddressFromSymbol(
                "__udoncl_async_command_kind"
            );

            Execute(vm, program, "transfer");
            Assert.AreEqual(1, heap.GetHeapVariable<int>(resumeAddress));
            Assert.AreEqual(1, heap.GetHeapVariable<int>(commandAddress));

            heap.SetHeapVariable(completionAddress, 0);
            heap.SetHeapVariable(commandAddress, 0);
            Execute(vm, program, "transfer");
            Assert.AreEqual(2, heap.GetHeapVariable<int>(resumeAddress));
            Assert.AreEqual(2, heap.GetHeapVariable<int>(commandAddress));

            heap.SetHeapVariable(completionAddress, 0);
            heap.SetHeapVariable(commandAddress, 0);
            Execute(vm, program, "transfer");
            Assert.AreEqual(0, heap.GetHeapVariable<int>(resumeAddress));
            Assert.AreEqual(
                0,
                heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("__0_transfer__ret")
                )
            );
        }

        [OneTimeTearDown]
        public void CleanupLoweredAssemblyAsset()
        {
            if (Directory.Exists(TemporaryDirectory))
                Directory.Delete(TemporaryDirectory, true);
            Assert.That(
                Directory.Exists(TemporaryDirectory),
                Is.False,
                "Lowering integration test leaked its staged Library directory."
            );
        }

        [TestCase(130, -126, 130)]
        [TestCase(-1, -1, 65535)]
        [TestCase(65536, 0, 0)]
        public void IntegerNarrowingPreservesSignedAndUnsignedWidths(
            int value,
            int signed,
            int unsigned
        )
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(signed, host.Call<int>("narrow_signed", value));
            Assert.AreEqual(unsigned, host.Call<int>("narrow_unsigned", value));
        }

        [Test]
        public void OverlappingByteCopiesKeepTheirSourceValues()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(30, host.Call<int>("move_overlapping", 3));
            Assert.AreEqual(10, host.Call<int>("byte_at", 0));
            Assert.AreEqual(10, host.Call<int>("byte_at", 1));
            Assert.AreEqual(20, host.Call<int>("byte_at", 2));
            Assert.AreEqual(30, host.Call<int>("byte_at", 3));
        }

        [Test]
        public void MixedHeapFieldsInitializeAndCopyTogether()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(-1.25f, host.Call<float>("row_scale", 1));
            Assert.AreEqual(246, host.Call<int>("copy_row", 0));
            Assert.AreEqual(2.5f, host.Call<float>("row_scale", 1));
        }

        [Test]
        public void IndirectAndOutOfLineHostCallsReturnToTheirCaller()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(8, host.Call<int>("apply_operation", 0, 7));
            Assert.AreEqual(14, host.Call<int>("apply_operation", 1, 7));
            Assert.AreEqual(17, host.Call<int>("call_noinline", 4, 5));
        }

        [Test]
        public void VariadicArgumentsPreserveValueAndOrder()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(23, host.Call<int>("variadic_arguments", 4, -3));
            Assert.AreEqual(-46, host.Call<int>("variadic_arguments", -5, 1));
        }

        [Test]
        public void OutOfLineCopiesKeepBothObjectArgumentsDistinct()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual('a' + 'w', host.Call<int>("clone_string_copies", 0));
            Assert.AreEqual('d' + 'z', host.Call<int>("clone_string_copies", 3));
        }

        [Test]
        public void AOnceAllocatedArrayRetainsSeparateCellsAcrossEvents()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(7, host.Call<int>("add_to_cell", 0, 7));
            Assert.AreEqual(-2, host.Call<int>("add_to_cell", 1, -2));
            Assert.AreEqual(12, host.Call<int>("add_to_cell", 4, 5));
            Assert.AreEqual(-2, host.Call<int>("add_to_cell", 1, 0));
        }

        [Test]
        public void LibcFormatsAndTerminatesTheOutputBuffer()
        {
            var host = new HostSemanticsProgram();
            const string expected = "x=0012";
            Assert.AreEqual(expected.Length, host.Call<int>("format_integer", 12));
            for (int index = 0; index < expected.Length; ++index)
                Assert.AreEqual((int)expected[index], host.Call<int>("formatted_byte", index));
            Assert.AreEqual(0, host.Call<int>("formatted_byte", expected.Length));
        }

        [Test]
        public void LibcSortAndSearchUseTheComparator()
        {
            var host = new HostSemanticsProgram();
            Assert.AreEqual(2, host.Call<int>("sort_and_search", 3));
            Assert.AreEqual(0, host.Call<int>("sort_and_search", -7));
            Assert.AreEqual(3, host.Call<int>("sort_and_search", 10));
        }

        [Test]
        public void LibcStreamDeliversFormattedCharacters()
        {
            var host = new HostSemanticsProgram();
            const string expected = "-17!";
            Assert.AreEqual(expected.Length, host.Call<int>("write_stream", -17));
            Assert.AreEqual(expected.Length, host.Call<int>("write_stdout", -17));
            for (int index = 0; index < expected.Length; ++index)
            {
                Assert.AreEqual((int)expected[index], host.Call<int>("stream_byte", index));
                Assert.AreEqual((int)expected[index], host.Call<int>("stdout_byte", index));
            }
        }

        private sealed class HostSemanticsProgram
        {
            private readonly UdonclManifest manifest;
            private readonly IUdonProgram program;
            private readonly IUdonVM vm;
            private readonly IUdonHeap heap;

            internal HostSemanticsProgram()
            {
                string bundle = Environment.GetEnvironmentVariable("UDONCL_HOST_SEMANTICS_BUNDLE");
                if (string.IsNullOrWhiteSpace(bundle))
                {
                    string pointer = Path.Combine(
                        PublicMnistOnnxRuntimeLifecycleTests.ResolveRepository(),
                        "build",
                        "udoncl",
                        "tests",
                        "host-semantics",
                        "artifact-path.txt"
                    );
                    Assert.That(
                        File.Exists(pointer),
                        "Build the host-semantics-artifact CTest first."
                    );
                    bundle = File.ReadAllText(pointer).Trim();
                }
                manifest = JsonUtility.FromJson<UdonclManifest>(
                    File.ReadAllText(Path.Combine(bundle, "manifest.json"))
                );
                program = LoadProgram(Path.Combine(bundle, manifest.program.assembly));
                vm = CreateVm(program);
                heap = vm.InspectHeap();
                if (!string.IsNullOrEmpty(manifest.program.raw_heap_initializer))
                {
                    byte[] bytes = File.ReadAllBytes(
                        Path.Combine(bundle, manifest.program.raw_heap_initializer)
                    );
                    PublicMnistOnnxRuntimeLifecycleTests.Set(
                        heap,
                        program,
                        manifest.program.raw_heap_slot,
                        PublicMnistOnnxRuntimeLifecycleTests.PackRawHeap(bytes)
                    );
                }
                PublicMnistOnnxRuntimeLifecycleTests.SetTypedHeapImages(heap, program, bundle);
            }

            internal T Call<T>(string symbol, params int[] arguments)
            {
                ExportInfo export = manifest.exports.Single(entry => entry.c_symbol == symbol);
                Assert.AreEqual(arguments.Length, export.parameters.Length, symbol);
                for (int index = 0; index < arguments.Length; ++index)
                    PublicMnistOnnxRuntimeLifecycleTests.Set(
                        heap,
                        program,
                        export.parameters[index].heap_slot,
                        arguments[index]
                    );
                Execute(vm, program, export.udon_event);
                return PublicMnistOnnxRuntimeLifecycleTests.Get<T>(
                    heap,
                    program,
                    export.result.heap_slot
                );
            }
        }

        private static IUdonProgram LoadProgram()
        {
            return LoadProgram(TemporaryAssembly);
        }

        private static IUdonProgram LoadProgram(string path)
        {
            IUdonProgram program = UdonEditorManager.Instance.Assemble(File.ReadAllText(path));
            Assert.NotNull(program, "SDK assembler rejected the lowered program.");
            return program;
        }

        private static IUdonVM CreateVm(IUdonProgram program)
        {
            IUdonVM vm = UdonEditorManager.Instance.ConstructUdonVM();
            Assert.NotNull(vm);
            Assert.IsTrue(vm.LoadProgram(program), "SDK VM rejected the lowered program.");
            return vm;
        }

        private static void Execute(IUdonVM vm, IUdonProgram program, string entry)
        {
            vm.SetProgramCounter(program.EntryPoints.GetAddressFromSymbol(entry));
            Assert.AreEqual(0u, vm.Interpret(), "SDK IUdonVM reported an execution error.");
        }
    }
}
