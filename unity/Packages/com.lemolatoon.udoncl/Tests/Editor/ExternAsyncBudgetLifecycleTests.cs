using System;
using System.Collections;
using System.IO;
using NUnit.Framework;
using UnityEditor;
using UnityEditor.Compilation;
using UnityEngine;
using UnityEngine.TestTools;
using VRC.Udon;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    public sealed class ExternAsyncBudgetLifecycleTests
    {
        private const string BundleVariable = "UDONCL_EXTERN_ASYNC_BUDGET_BUNDLE";
        private const string FixtureVariable = "UDONCL_EXTERN_ASYNC_BUDGET_FIXTURE";
        private const string FixtureRoot = "Assets/UdonclSampleValidation/AsyncBudget";
        private const string ProviderRoot = FixtureRoot + "/Provider/AsyncBudgetTestProvider";
        private const string DriverRoot = FixtureRoot + "/AsyncBudgetTestDriver";
        private const string ProgramRoot = "Assets/udoncl-generated/artifact_checkpoint_models";
        private const string BindingClass = "UdonclArtifactCheckpointModelsBinding";
        private const string BindingRoot = ProgramRoot + "/Bindings/" + BindingClass;
        private const string PrefabPath = ProgramRoot + "/Prefabs/" + BindingClass + ".prefab";

        [MenuItem("Tools/udoncl/Internal/Prepare Extern Async Budget Validation")]
        private static void Prepare()
        {
            string bundle = Environment.GetEnvironmentVariable(BundleVariable);
            string sourceRoot = Environment.GetEnvironmentVariable(FixtureVariable);
            if (
                !Application.isBatchMode
                || string.IsNullOrEmpty(bundle)
                || string.IsNullOrEmpty(sourceRoot)
            )
                throw new InvalidOperationException(
                    "Extern budget validation uses the batch fixture."
                );

            foreach (
                string source in Directory.GetFiles(sourceRoot, "*", SearchOption.AllDirectories)
            )
            {
                string destination = Path.Combine(
                    FixtureRoot,
                    Path.GetRelativePath(sourceRoot, source)
                );
                Directory.CreateDirectory(Path.GetDirectoryName(destination));
                File.Copy(source, destination, true);
            }

            UdonclArtifactImporter.Import(bundle);
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            CompilationPipeline.RequestScriptCompilation();
        }

        [OneTimeSetUp]
        public void CompileRuntimePrograms()
        {
            if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable(BundleVariable)))
                return;
            UdonclArtifactImporter.EnsureCompiledUdonSharpProgramAsset(
                BindingRoot + ".cs",
                BindingRoot + ".asset"
            );
            UdonclArtifactImporter.EnsureCompiledUdonSharpProgramAsset(
                ProviderRoot + ".cs",
                ProviderRoot + ".asset"
            );
            UdonclArtifactImporter.EnsureCompiledUdonSharpProgramAsset(
                DriverRoot + ".cs",
                DriverRoot + ".asset"
            );
            GeneratedBindingFinalizer.FinalizeAvailableBindings();
            Assert.NotNull(AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath));
        }

        [UnityTest]
        public IEnumerator TwoImportedBindingsUseOneExternBudgetProvider()
        {
            if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable(BundleVariable)))
                yield break;

            yield return new EnterPlayMode();
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
            GameObject firstObject = UnityEngine.Object.Instantiate(prefab);
            GameObject secondObject = UnityEngine.Object.Instantiate(prefab);
            GameObject fixture = new GameObject("Extern async budget fixture");
            UdonBehaviour provider = UdonclArtifactImporter.AddCompiledUdonSharpBehaviour(
                fixture,
                ProviderRoot + ".asset"
            );
            UdonBehaviour driver = UdonclArtifactImporter.AddCompiledUdonSharpBehaviour(
                fixture,
                DriverRoot + ".asset"
            );
            UdonclArtifactImporter.InitializeUdonBehaviours(firstObject);
            UdonclArtifactImporter.InitializeUdonBehaviours(secondObject);
            UdonclArtifactImporter.InitializeUdonBehaviours(fixture);
            yield return null;

            UdonBehaviour first = UdonclArtifactImporter.FindUdonSharpBacking(
                firstObject,
                "Lemolatoon.Udoncl.Generated." + BindingClass
            );
            UdonBehaviour second = UdonclArtifactImporter.FindUdonSharpBacking(
                secondObject,
                "Lemolatoon.Udoncl.Generated." + BindingClass
            );
            Assert.NotNull(first);
            Assert.NotNull(second);
            UdonclArtifactImporter.SetUdonProgramVariable(driver, "first", first);
            UdonclArtifactImporter.SetUdonProgramVariable(driver, "second", second);
            UdonclArtifactImporter.SendUdonCustomEvent(driver, "InitializeBindings");
            UdonclArtifactImporter.SendUdonCustomEvent(driver, "BeginWithoutProvider");
            UdonclArtifactImporter.SetUdonProgramVariable(first, "asyncBudgetProvider", provider);
            UdonclArtifactImporter.SetUdonProgramVariable(second, "asyncBudgetProvider", provider);
            UdonclArtifactImporter.SendUdonCustomEvent(driver, "BeginBoth");
            Assert.That(Read<bool>(driver, "missingProviderReported"), Is.True);
            Assert.That(Read<bool>(driver, "bothInitiallyBusy"), Is.True);
            Assert.That(Read<int>(provider, "deniedSlices"), Is.EqualTo(2));
            Assert.That(Read<int>(provider, "endedSlices"), Is.Zero);
            Assert.That(Read<bool>(driver, "firstCompleted"), Is.False);
            Assert.That(Read<bool>(driver, "secondCompleted"), Is.False);

            const int timeoutFrames = 900;
            UdonclArtifactImporter.SetUdonProgramVariable(provider, "sliceCredits", 1);
            for (int frame = 0; frame < timeoutFrames; frame++)
            {
                if (
                    Read<int>(provider, "endedSlices") == 1
                    && Read<int>(provider, "deniedSlices") > 2
                )
                    break;
                yield return null;
            }
            Assert.That(Read<int>(provider, "admittedSlices"), Is.EqualTo(1));
            Assert.That(Read<int>(provider, "endedSlices"), Is.EqualTo(1));
            Assert.That(Read<int>(provider, "deniedSlices"), Is.GreaterThan(2));

            UdonclArtifactImporter.SetUdonProgramVariable(provider, "sliceCredits", int.MaxValue);
            for (int frame = 0; frame < timeoutFrames; frame++)
            {
                if (Read<bool>(driver, "firstCompleted") && Read<bool>(driver, "secondCompleted"))
                    break;
                yield return null;
            }

            Assert.That(Read<bool>(driver, "firstCompleted"), Is.True);
            Assert.That(Read<bool>(driver, "secondCompleted"), Is.True);
            int readbacksBefore = Read<int>(provider, "readbacks");
            UdonclArtifactImporter.SendUdonCustomEvent(driver, "BeginReadback");
            for (
                int frame = 0;
                frame < timeoutFrames && !Read<bool>(driver, "readbackCompleted");
                frame++
            )
                yield return null;

            Assert.That(Read<bool>(driver, "readbackCompleted"), Is.True);
            foreach (
                string symbol in new[]
                {
                    "firstInitializeStatus",
                    "secondInitializeStatus",
                    "firstInitializeResult",
                    "secondInitializeResult",
                    "firstStartStatus",
                    "secondStartStatus",
                    "firstCompletionStatus",
                    "secondCompletionStatus",
                    "firstResult",
                    "secondResult",
                    "readbackStartStatus",
                    "readbackStatus",
                }
            )
                Assert.That(Read<int>(driver, symbol), Is.Zero, symbol);
            int admitted = Read<int>(provider, "admittedSlices");
            Assert.That(admitted, Is.GreaterThanOrEqualTo(2));
            Assert.That(Read<int>(provider, "endedSlices"), Is.EqualTo(admitted));
            Assert.That(Read<int>(provider, "readbacks"), Is.EqualTo(readbacksBefore + 1));
            Assert.That(Read<int>(provider, "sliceMicroseconds"), Is.Positive);
            Assert.That(Read<int>(provider, "readbackMicroseconds"), Is.Not.Negative);

            yield return new ExitPlayMode();
        }

        private static T Read<T>(UdonBehaviour behaviour, string name)
        {
            return (T)UdonclArtifactImporter.GetUdonProgramVariable(behaviour, name);
        }
    }
}
