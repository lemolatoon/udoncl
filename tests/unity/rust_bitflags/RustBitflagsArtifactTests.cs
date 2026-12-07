using System;
using System.IO;
using NUnit.Framework;
using UnityEngine;
using VRC.Udon.Common.Interfaces;
using VRC.Udon.Editor;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    public sealed class RustBitflagsArtifactTests
    {
        [Test]
        public void ToggleModeExecutesOnSdkUdonVm()
        {
            string artifactDirectory = Environment.GetEnvironmentVariable(
                "UDONCL_RUST_BITFLAGS_ARTIFACT"
            );
            Assert.That(artifactDirectory, Is.Not.Null.And.Not.Empty);
            ValidatedArtifact artifact = ArtifactManifestValidator.Validate(artifactDirectory);
            Assert.That(artifact.ArtifactStage, Is.EqualTo("unity-udoncl-library"));

            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(artifact.ManifestAssetPath)
            );
            ExportInfo toggle = Array.Find(
                manifest.exports,
                export => export.public_name == "ToggleMode"
            );
            Assert.That(toggle, Is.Not.Null, "The artifact must export ToggleMode.");
            Assert.That(artifact.ProgramName, Is.EqualTo("rust_bitflags"));
            Assert.That(artifact.DeviceBuffers, Is.Empty);
            Assert.That(artifact.DispatchMaterials, Is.Empty);
            Assert.That(toggle.c_symbol, Is.EqualTo("toggle_mode"));
            Assert.That(toggle.async, Is.False);
            Assert.That(toggle.parameters, Has.Length.EqualTo(1));
            Assert.That(toggle.parameters[0].kind, Is.EqualTo("i32"));
            Assert.That(toggle.result.kind, Is.EqualTo("i32"));

            IUdonProgram program = UdonEditorManager.Instance.Assemble(
                File.ReadAllText(artifact.AssemblyAssetPath)
            );
            Assert.That(program, Is.Not.Null, "The SDK assembler rejected host.uasm.");
            IUdonVM vm = UdonEditorManager.Instance.ConstructUdonVM();
            Assert.That(vm.LoadProgram(program), Is.True, "The SDK VM rejected the program.");

            IUdonHeap heap = vm.InspectHeap();
            if (!string.IsNullOrEmpty(manifest.program.raw_heap_initializer))
            {
                byte[] bytes = File.ReadAllBytes(
                    Path.Combine(artifact.RootDirectory, manifest.program.raw_heap_initializer)
                );
                heap.SetHeapVariable(
                    program.SymbolTable.GetAddressFromSymbol(manifest.program.raw_heap_slot),
                    PublicMnistOnnxRuntimeLifecycleTests.PackRawHeap(bytes)
                );
            }
            PublicMnistOnnxRuntimeLifecycleTests.SetTypedHeapImages(
                heap,
                program,
                artifact.RootDirectory
            );

            uint input = program.SymbolTable.GetAddressFromSymbol(toggle.parameters[0].heap_slot);
            uint result = program.SymbolTable.GetAddressFromSymbol(toggle.result.heap_slot);
            uint status = program.SymbolTable.GetAddressFromSymbol(toggle.status_slot);
            uint entry = program.EntryPoints.GetAddressFromSymbol(toggle.udon_event);
            var cases = new (int input, int result)[] { (0, 2), (2, 0), (0x85, 7), (-1, 5) };

            foreach (var testCase in cases)
            {
                heap.SetHeapVariable(input, testCase.input);
                heap.SetHeapVariable(result, int.MinValue);
                vm.SetProgramCounter(entry);
                Assert.That(
                    vm.Interpret(),
                    Is.EqualTo(0u),
                    $"SDK VM execution for {testCase.input}."
                );
                Assert.That(
                    heap.GetHeapVariable<int>(status),
                    Is.Zero,
                    $"Host status for {testCase.input}."
                );
                int actual = heap.GetHeapVariable<int>(result);
                Assert.That(actual, Is.EqualTo(testCase.result), $"ToggleMode({testCase.input})");
                TestContext.WriteLine($"ToggleMode({testCase.input}) = {actual}");
            }
        }
    }
}
