using System.IO;
using System.Text;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;
using VRC.Udon;
using VRC.Udon.Common.Interfaces;
using VRC.Udon.Editor.ProgramSources;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    public sealed class UdonclHostProgramAssetTests
    {
        private const string Root = "Assets/__udoncl_host_program_tests";
        private const string ProgramPath = Root + "/Programs/host_program.asset";

        // Two heap symbols, one exported, and three instructions: PUSH and
        // JUMP take an operand, POP does not.
        private const string SmallProgram =
            ".data_start\n"
            + "    .export answer\n"
            + "    answer: %SystemInt32, 0\n"
            + "    other: %SystemInt32, 0\n"
            + ".data_end\n"
            + ".code_start\n"
            + "    .export _start\n"
            + "    _start:\n"
            + "        PUSH, answer\n"
            + "        POP\n"
            + "        JUMP, 0xFFFFFFFC\n"
            + ".code_end\n";

        [SetUp]
        public void RemoveLeftovers()
        {
            DeleteProgram();
        }

        [TearDown]
        public void RemoveProgram()
        {
            DeleteProgram();
        }

        [Test]
        public void SummaryCountsInstructionsSymbolsAndSource()
        {
            IUdonProgram program = UdonAssemblyCompiler.Assemble(SmallProgram);

            UdonclHostProgramSummary summary = UdonclHostProgramSummary.Compute(
                program,
                SmallProgram
            );

            Assert.AreEqual(3, summary.Instructions);
            Assert.AreEqual(20, summary.ByteCodeBytes);
            Assert.AreEqual(2, summary.HeapSymbols);
            Assert.AreEqual(1, summary.ExportedSymbols);
            Assert.AreEqual(1, summary.EntryPoints);
            Assert.AreEqual(Encoding.UTF8.GetByteCount(SmallProgram), summary.AssemblyBytes);
            Assert.AreEqual(SmallProgram.Split('\n').Length, summary.AssemblyLines);
        }

        [Test]
        public void RefreshAssemblesWithThePackageAssembler()
        {
            // More heap slots than the SDK assembler's 512-slot heap holds.
            StringBuilder assembly = new StringBuilder(".data_start\n");
            for (int index = 0; index < 513; ++index)
                assembly.Append("    value_").Append(index).Append(": %SystemInt32, 0\n");
            assembly.Append(".data_end\n.code_start\n.code_end\n");
            UdonclHostProgramAsset asset = CreateProgram(assembly.ToString());

            asset.RefreshProgram();

            Assert.IsTrue(string.IsNullOrEmpty(asset.AssemblyError), asset.AssemblyError);
            IUdonProgram stored = asset.SerializedProgramAsset.RetrieveProgram();
            Assert.NotNull(stored, "The refreshed program was not stored.");
            Assert.AreEqual(513, stored.Heap.GetHeapCapacity());
            Assert.AreEqual(513, asset.Summary.HeapSymbols);
        }

        [Test]
        public void DisassemblyIsComputedOnRequestAndCached()
        {
            UdonclHostProgramAsset asset = CreateProgram(SmallProgram);
            asset.RefreshProgram();

            string[] disassembly = asset.Disassembly;

            Assert.NotNull(disassembly);
            Assert.IsNotEmpty(disassembly);
            Assert.AreSame(disassembly, asset.Disassembly);
            Assert.AreSame(asset.Summary, asset.Summary);
        }

        [Test]
        public void HostProgramUsesItsSummaryInspector()
        {
            UdonclHostProgramAsset asset =
                ScriptableObject.CreateInstance<UdonclHostProgramAsset>();
            UnityEditor.Editor editor = UnityEditor.Editor.CreateEditor(asset);
            try
            {
                // Unity's default Inspector would draw the whole source.
                Assert.IsInstanceOf<UdonclHostProgramAssetEditor>(editor);
            }
            finally
            {
                Object.DestroyImmediate(editor);
                Object.DestroyImmediate(asset);
            }
        }

        [Test]
        public void ConvertInPlaceKeepsTheGuidSourceAndSerializedProgram()
        {
            UdonAssemblyProgramAsset stock = CreateProgram<UdonAssemblyProgramAsset>(SmallProgram);
            stock.RefreshProgram();
            string guid = AssetDatabase.AssetPathToGUID(ProgramPath);
            AbstractSerializedUdonProgramAsset serializedProgram = stock.SerializedProgramAsset;
            Assert.NotNull(serializedProgram);
            Assert.IsTrue(UdonclHostProgramAsset.IsStockProgram(stock));

            UdonclHostProgramAsset converted = UdonclHostProgramAsset.ConvertInPlace(ProgramPath);

            Assert.NotNull(converted, "Unity did not convert the stock program asset.");
            Assert.AreSame(converted, AssetDatabase.LoadMainAssetAtPath(ProgramPath));
            Assert.AreEqual(guid, AssetDatabase.AssetPathToGUID(ProgramPath));
            Assert.AreEqual(SmallProgram, converted.Assembly);
            Assert.AreSame(serializedProgram, converted.SerializedProgramAsset);
            Assert.NotNull(converted.SerializedProgramAsset.RetrieveProgram());
        }

        [Test]
        public void ImportConvertsTheStockProgramOfAnEarlierImport()
        {
            CreateProgram<UdonAssemblyProgramAsset>(SmallProgram).RefreshProgram();
            string guid = AssetDatabase.AssetPathToGUID(ProgramPath);
            string changed = SmallProgram.Replace(
                "answer: %SystemInt32, 0",
                "answer: %SystemInt32, 7"
            );

            UdonclHostProgramAsset imported;
            using (AssetImportTransaction transaction = new AssetImportTransaction())
            {
                imported = UdonclArtifactImporter.CreateOrUpdateProgramAsset(
                    transaction,
                    Root,
                    changed
                );
                transaction.Commit();
            }

            Assert.NotNull(imported);
            Assert.AreSame(imported, AssetDatabase.LoadMainAssetAtPath(ProgramPath));
            Assert.AreEqual(guid, AssetDatabase.AssetPathToGUID(ProgramPath));
            Assert.AreEqual(changed, imported.Assembly);
            IUdonProgram program = imported.SerializedProgramAsset.RetrieveProgram();
            Assert.NotNull(program);
            Assert.AreEqual(
                7,
                program.Heap.GetHeapVariable<int>(
                    program.SymbolTable.GetAddressFromSymbol("answer")
                )
            );
        }

        [Test]
        public void ImportCreatesAnUdonclHostProgram()
        {
            UdonclHostProgramAsset imported;
            using (AssetImportTransaction transaction = new AssetImportTransaction())
            {
                imported = UdonclArtifactImporter.CreateOrUpdateProgramAsset(
                    transaction,
                    Root,
                    SmallProgram
                );
                transaction.Commit();
            }

            Assert.NotNull(imported);
            Assert.AreSame(imported, AssetDatabase.LoadMainAssetAtPath(ProgramPath));
            Assert.NotNull(imported.SerializedProgramAsset.RetrieveProgram());
        }

        [Test]
        public void ImportRejectsAnUnrelatedAssetAtTheHostProgramPath()
        {
            EnsureFolders();
            Material material = new Material(Shader.Find("Unlit/Color"));
            AssetDatabase.CreateAsset(material, ProgramPath);

            using (AssetImportTransaction transaction = new AssetImportTransaction())
                Assert.Throws<InvalidDataException>(() =>
                    UdonclArtifactImporter.CreateOrUpdateProgramAsset(
                        transaction,
                        Root,
                        SmallProgram
                    )
                );

            Assert.IsInstanceOf<Material>(AssetDatabase.LoadMainAssetAtPath(ProgramPath));
        }

        private static T CreateProgram<T>(string assembly)
            where T : UdonAssemblyProgramAsset
        {
            EnsureFolders();
            T asset = ScriptableObject.CreateInstance<T>();
            AssetDatabase.CreateAsset(asset, ProgramPath);
            SerializedObject serialized = new SerializedObject(asset);
            serialized.FindProperty("udonAssembly").stringValue = assembly;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            AssetDatabase.SaveAssetIfDirty(asset);
            return asset;
        }

        private static UdonclHostProgramAsset CreateProgram(string assembly)
        {
            UdonclHostProgramAsset asset = CreateProgram<UdonclHostProgramAsset>(assembly);
            Assert.AreEqual(assembly, asset.Assembly);
            return asset;
        }

        private static void EnsureFolders()
        {
            if (!AssetDatabase.IsValidFolder(Root))
                AssetDatabase.CreateFolder("Assets", Path.GetFileName(Root));
            if (!AssetDatabase.IsValidFolder(Root + "/Programs"))
                AssetDatabase.CreateFolder(Root, "Programs");
        }

        private static void DeleteProgram()
        {
            string guid = AssetDatabase.AssetPathToGUID(ProgramPath);
            if (!string.IsNullOrEmpty(guid))
                AssetDatabase.DeleteAsset("Assets/SerializedUdonPrograms/" + guid + ".asset");
            AssetDatabase.DeleteAsset(Root);
        }
    }
}
