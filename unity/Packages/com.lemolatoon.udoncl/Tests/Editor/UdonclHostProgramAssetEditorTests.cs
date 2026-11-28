using System.IO;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    /// <summary>
    /// The Inspector of an UdonCL Host program. Unity draws it only inside
    /// OnGUI, which batchmode never runs, so these tests check the view state
    /// that the drawing code follows.
    /// </summary>
    public sealed class UdonclHostProgramAssetEditorTests
    {
        private const string Root = "Assets/__udoncl_host_program_editor_tests";
        private const string ProgramPath = Root + "/host_program.asset";

        private const string SmallProgram =
            ".data_start\n"
            + "    .export answer\n"
            + "    answer: %SystemInt32, 0\n"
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
        public void InspectorDrawsOnlyTheSummaryUntilAViewIsRequested()
        {
            UdonclHostProgramAsset asset = CreateProgram();
            UnityEditor.Editor editor = UnityEditor.Editor.CreateEditor(asset);
            try
            {
                Assert.IsInstanceOf<UdonclHostProgramAssetEditor>(editor);
                Assert.NotNull(asset.Summary);
                Assert.IsNull(asset.SourceView, "The source is drawn before it is requested.");
                Assert.IsNull(
                    asset.DisassemblyView,
                    "The disassembly is drawn before it is requested."
                );
                Assert.IsFalse(
                    asset.HasDisassembly,
                    "The program is disassembled before it is requested."
                );
                Assert.IsFalse(asset.ShowsPublicVariables, "The public variables are expanded.");
            }
            finally
            {
                Object.DestroyImmediate(editor);
            }
        }

        [Test]
        public void ViewsAreComputedOnRequestAndCached()
        {
            UdonclHostProgramAsset asset = CreateProgram();

            UdonclHostProgramAsset.PagedText source = asset.ShowSource();
            Assert.NotNull(source);
            Assert.AreSame(source, asset.SourceView);
            Assert.AreSame(source, asset.ShowSource());
            Assert.AreEqual(SmallProgram.Split('\n').Length, source.LineCount);
            asset.HideSource();
            Assert.IsNull(asset.SourceView);
            // Showing the source again reuses its split lines.
            Assert.AreSame(source.Lines, asset.ShowSource().Lines);

            UdonclHostProgramAsset.PagedText disassembly = asset.ShowDisassembly();
            Assert.NotNull(disassembly);
            Assert.IsTrue(asset.HasDisassembly);
            Assert.AreSame(asset.Disassembly, disassembly.Lines);
            Assert.AreSame(disassembly, asset.ShowDisassembly());
            asset.HideDisassembly();
            Assert.IsNull(asset.DisassemblyView);
            Assert.IsTrue(asset.HasDisassembly, "Hiding the view discarded the disassembly.");
            // Showing it again does not disassemble the program again.
            Assert.AreSame(disassembly.Lines, asset.ShowDisassembly().Lines);
        }

        [Test]
        public void PagingClampsToThePages()
        {
            int perPage = UdonclHostProgramAsset.PagedText.LinesPerPage;
            string[] lines = new string[perPage * 2 + perPage / 2];
            for (int index = 0; index < lines.Length; ++index)
                lines[index] = "line " + index;
            UdonclHostProgramAsset.PagedText view = new UdonclHostProgramAsset.PagedText(lines);

            Assert.AreEqual(3, view.PageCount);
            Assert.AreEqual(0, view.Page);
            view.SetPage(-4);
            Assert.AreEqual(0, view.Page);
            Assert.AreEqual(perPage, view.LinesOnPage);
            view.SetPage(99);
            Assert.AreEqual(2, view.Page);
            Assert.AreEqual(perPage * 2, view.FirstLine);
            Assert.AreEqual(perPage / 2, view.LinesOnPage);
            string last = view.PageText;
            Assert.AreSame(last, view.PageText, "The page text is built again for the same page.");
            Assert.IsTrue(last.StartsWith("line " + perPage * 2 + "\n"));
            Assert.IsTrue(last.EndsWith("line " + (lines.Length - 1)));
            view.SetPage(1);
            Assert.IsTrue(view.PageText.StartsWith("line " + perPage + "\n"));

            UdonclHostProgramAsset.PagedText empty = new UdonclHostProgramAsset.PagedText(
                new string[0]
            );
            Assert.AreEqual(1, empty.PageCount);
            empty.SetPage(5);
            Assert.AreEqual(0, empty.Page);
            Assert.AreEqual(0, empty.LinesOnPage);
            Assert.AreEqual("", empty.PageText);
        }

        private static UdonclHostProgramAsset CreateProgram()
        {
            if (!AssetDatabase.IsValidFolder(Root))
                AssetDatabase.CreateFolder("Assets", Path.GetFileName(Root));
            UdonclHostProgramAsset asset =
                ScriptableObject.CreateInstance<UdonclHostProgramAsset>();
            AssetDatabase.CreateAsset(asset, ProgramPath);
            SerializedObject serialized = new SerializedObject(asset);
            serialized.FindProperty("udonAssembly").stringValue = SmallProgram;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            AssetDatabase.SaveAssetIfDirty(asset);
            asset.RefreshProgram();
            Assert.IsTrue(string.IsNullOrEmpty(asset.AssemblyError), asset.AssemblyError);
            return asset;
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
