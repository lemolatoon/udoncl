using System;
using System.Text;
using UnityEditor;
using UnityEngine;
using VRC.Udon;
using VRC.Udon.Common.Interfaces;
using VRC.Udon.Editor;
using VRC.Udon.Editor.ProgramSources;

namespace Lemolatoon.Udoncl.Editor
{
    /// <summary>
    /// The Udon Assembly program asset of a generated UdonCL Host
    /// (<c>Programs/host_program.asset</c>).
    /// </summary>
    /// <remarks>
    /// A Host program has hundreds of thousands of instructions, so its
    /// Inspector shows a summary instead of the SDK's editable source and its
    /// disassembly, which the SDK rebuilds on every IMGUI event. The source,
    /// the disassembly and the public variables appear only on request, the
    /// source is read-only (an import replaces it), and a refresh assembles
    /// with the package's heap-sized assembler (<see cref="UdonAssemblyCompiler"/>)
    /// instead of the SDK's 512-slot one.
    /// </remarks>
    public sealed class UdonclHostProgramAsset : UdonAssemblyProgramAsset
    {
        [NonSerialized]
        private IUdonProgram summarizedProgram;

        [NonSerialized]
        private string summarizedAssembly;

        [NonSerialized]
        private UdonclHostProgramSummary summary;

        [NonSerialized]
        private bool showPublicVariables;

        [NonSerialized]
        private PagedText sourceView;

        [NonSerialized]
        private string[] sourceLines;

        [NonSerialized]
        private string sourceLinesAssembly;

        [NonSerialized]
        private PagedText disassemblyView;

        [NonSerialized]
        private IUdonProgram disassembledProgram;

        [NonSerialized]
        private string[] disassembly;

        /// <summary>The Udon Assembly source of the Host.</summary>
        internal string Assembly => udonAssembly;

        /// <summary>
        /// The summary of the assembled program, computed once per program.
        /// Null until the program is loaded or assembled.
        /// </summary>
        internal UdonclHostProgramSummary Summary
        {
            get
            {
                if (program == null)
                    return null;
                if (
                    summary == null
                    || !ReferenceEquals(summarizedProgram, program)
                    || !ReferenceEquals(summarizedAssembly, udonAssembly)
                )
                {
                    summary = UdonclHostProgramSummary.Compute(program, udonAssembly);
                    summarizedProgram = program;
                    summarizedAssembly = udonAssembly;
                }
                return summary;
            }
        }

        /// <summary>
        /// The disassembly of the program, one instruction per line,
        /// computed on the first request after the program changes.
        /// </summary>
        internal string[] Disassembly
        {
            get
            {
                if (program == null)
                    return null;
                if (disassembly == null || !ReferenceEquals(disassembledProgram, program))
                {
                    disassembly = UdonEditorManager.Instance.DisassembleProgram(program);
                    disassembledProgram = program;
                    disassemblyView = null;
                }
                return disassembly;
            }
        }

        /// <summary>The source view, or null while the source is hidden.</summary>
        internal PagedText SourceView => sourceView;

        /// <summary>
        /// The disassembly view, or null while the disassembly is hidden.
        /// </summary>
        internal PagedText DisassemblyView =>
            ReferenceEquals(disassembledProgram, program) ? disassemblyView : null;

        /// <summary>Whether the program's disassembly has been computed.</summary>
        internal bool HasDisassembly =>
            disassembly != null && ReferenceEquals(disassembledProgram, program);

        /// <summary>Whether the public variables foldout is expanded.</summary>
        internal bool ShowsPublicVariables => showPublicVariables;

        /// <summary>Shows the source, split into lines once per source.</summary>
        internal PagedText ShowSource()
        {
            if (sourceView == null)
            {
                if (sourceLines == null || !ReferenceEquals(sourceLinesAssembly, udonAssembly))
                {
                    sourceLines = (udonAssembly ?? "").Split('\n');
                    sourceLinesAssembly = udonAssembly;
                }
                sourceView = new PagedText(sourceLines);
            }
            return sourceView;
        }

        internal void HideSource()
        {
            sourceView = null;
        }

        /// <summary>
        /// Shows the disassembly, computed once per program; null when the
        /// program is not assembled.
        /// </summary>
        internal PagedText ShowDisassembly()
        {
            string[] lines = Disassembly;
            if (lines == null)
                return null;
            if (disassemblyView == null)
                disassemblyView = new PagedText(lines);
            return disassemblyView;
        }

        internal void HideDisassembly()
        {
            disassemblyView = null;
        }

        protected override void RefreshProgramImpl()
        {
            // The SDK's AssembleProgram uses a 512-slot heap, which a Host
            // program exceeds; the package's assembler sizes the heap.
            try
            {
                program = UdonAssemblyCompiler.Assemble(udonAssembly);
                assemblyError = null;
            }
            catch (Exception exception)
            {
                program = null;
                assemblyError = exception.Message;
                Debug.LogException(exception);
            }
        }

        protected override void DrawProgramSourceGUI(UdonBehaviour udonBehaviour, ref bool dirty)
        {
            DrawAssemblyErrorTextArea();
            DrawSummary();
            DrawPublicVariableSection(udonBehaviour, ref dirty);
            DrawAssemblyTextArea(false, ref dirty);
            DrawDisassemblySection();
        }

        /// <summary>
        /// The source, read-only whatever the caller allows: an import
        /// replaces it, and editing it would reassemble the whole Host.
        /// </summary>
        protected override void DrawAssemblyTextArea(bool allowEditing, ref bool dirty)
        {
            EditorGUILayout.LabelField("Assembly Code", EditorStyles.boldLabel);
            using (new EditorGUILayout.HorizontalScope())
            {
                if (GUILayout.Button("Copy assembly"))
                    EditorGUIUtility.systemCopyBuffer = udonAssembly;
                if (sourceView == null)
                {
                    if (GUILayout.Button("Show source"))
                    {
                        ShowSource();
                        // The view changes the layout: end this event.
                        GUIUtility.ExitGUI();
                    }
                }
                else if (GUILayout.Button("Hide source"))
                {
                    HideSource();
                    GUIUtility.ExitGUI();
                }
            }
            sourceView?.Draw();
        }

        private void DrawSummary()
        {
            EditorGUILayout.LabelField("UdonCL Host program", EditorStyles.boldLabel);
            EditorGUILayout.HelpBox(
                "Generated by the UdonCL importer and read-only: import the artifact "
                    + "again to change it.",
                MessageType.None
            );
            UdonclHostProgramSummary current = Summary;
            if (current == null)
            {
                EditorGUILayout.LabelField("The program is not assembled.");
                return;
            }
            using (new EditorGUI.IndentLevelScope())
            {
                EditorGUILayout.LabelField(
                    "Instructions",
                    current.Instructions.ToString("N0")
                        + " ("
                        + current.ByteCodeBytes.ToString("N0")
                        + " bytes)"
                );
                EditorGUILayout.LabelField(
                    "Heap symbols",
                    current.HeapSymbols.ToString("N0")
                        + " (capacity "
                        + current.HeapCapacity.ToString("N0")
                        + ")"
                );
                EditorGUILayout.LabelField(
                    "Exported symbols",
                    current.ExportedSymbols.ToString("N0")
                );
                EditorGUILayout.LabelField("Entry points", current.EntryPoints.ToString("N0"));
                EditorGUILayout.LabelField(
                    "Udon Assembly",
                    FormatBytes(current.AssemblyBytes)
                        + " ("
                        + current.AssemblyLines.ToString("N0")
                        + " lines)"
                );
            }
        }

        private void DrawPublicVariableSection(UdonBehaviour udonBehaviour, ref bool dirty)
        {
            UdonclHostProgramSummary current = Summary;
            string label =
                "Public variables"
                + (current == null ? "" : " (" + current.ExportedSymbols.ToString("N0") + ")");
            showPublicVariables = EditorGUILayout.Foldout(showPublicVariables, label, true);
            // The SDK draws one row per exported symbol; draw them only on
            // request.
            if (showPublicVariables)
                DrawPublicVariables(udonBehaviour, ref dirty);
        }

        private void DrawDisassemblySection()
        {
            EditorGUILayout.LabelField("Disassembled Program", EditorStyles.boldLabel);
            using (new EditorGUI.DisabledScope(program == null))
            using (new EditorGUILayout.HorizontalScope())
            {
                if (GUILayout.Button("Copy disassembly"))
                {
                    string[] lines = Disassembly;
                    if (lines != null)
                        EditorGUIUtility.systemCopyBuffer = string.Join("\n", lines);
                }
                if (DisassemblyView == null)
                {
                    if (GUILayout.Button("Show disassembly"))
                    {
                        ShowDisassembly();
                        GUIUtility.ExitGUI();
                    }
                }
                else if (GUILayout.Button("Hide disassembly"))
                {
                    HideDisassembly();
                    GUIUtility.ExitGUI();
                }
            }
            DisassemblyView?.Draw();
        }

        private static string FormatBytes(long bytes)
        {
            if (bytes < 1024)
                return bytes.ToString("N0") + " bytes";
            if (bytes < 1024 * 1024)
                return (bytes / 1024.0).ToString("N1") + " KiB";
            return (bytes / (1024.0 * 1024.0)).ToString("N1") + " MiB";
        }

        /// <summary>
        /// Whether <paramref name="asset"/> is a stock SDK Udon Assembly
        /// program asset, the type earlier imports gave a Host program.
        /// </summary>
        internal static bool IsStockProgram(UnityEngine.Object asset)
        {
            return asset != null && asset.GetType() == typeof(UdonAssemblyProgramAsset);
        }

        /// <summary>
        /// Converts the stock Udon Assembly program asset at
        /// <paramref name="assetPath"/> to this type in place, keeping its
        /// GUID, source and serialized program. Returns the converted asset,
        /// or null when Unity did not convert it.
        /// </summary>
        internal static UdonclHostProgramAsset ConvertInPlace(string assetPath)
        {
            UnityEngine.Object existing = AssetDatabase.LoadMainAssetAtPath(assetPath);
            if (!IsStockProgram(existing))
                throw new ArgumentException(
                    "Not a stock Udon Assembly program asset: " + assetPath,
                    nameof(assetPath)
                );
            UdonclHostProgramAsset template = CreateInstance<UdonclHostProgramAsset>();
            MonoScript script;
            try
            {
                script = MonoScript.FromScriptableObject(template);
            }
            finally
            {
                DestroyImmediate(template);
            }
            if (script == null)
                return null;
            SerializedObject serialized = new SerializedObject(existing);
            SerializedProperty scriptProperty = serialized.FindProperty("m_Script");
            if (scriptProperty == null)
                return null;
            scriptProperty.objectReferenceValue = script;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            // Unity recreates the object as the new type; save that object.
            UnityEngine.Object converted = AssetDatabase.LoadMainAssetAtPath(assetPath);
            if (converted == null)
                return null;
            EditorUtility.SetDirty(converted);
            AssetDatabase.SaveAssetIfDirty(converted);
            AssetDatabase.ImportAsset(
                assetPath,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            return AssetDatabase.LoadAssetAtPath<UdonclHostProgramAsset>(assetPath);
        }

        /// <summary>A long text drawn one page of lines at a time.</summary>
        internal sealed class PagedText
        {
            internal const int LinesPerPage = 400;

            private readonly string[] lines;
            private int page;
            private int shownPage = -1;
            private string shownText;
            private Vector2 scroll;

            internal PagedText(string[] lines)
            {
                this.lines = lines ?? throw new ArgumentNullException(nameof(lines));
            }

            internal string[] Lines => lines;
            internal int LineCount => lines.Length;
            internal int PageCount => Math.Max(1, (lines.Length + LinesPerPage - 1) / LinesPerPage);
            internal int Page => page;
            internal int FirstLine => page * LinesPerPage;
            internal int LinesOnPage =>
                Math.Max(0, Math.Min(LinesPerPage, lines.Length - FirstLine));

            /// <summary>The lines of the current page, built once per page.</summary>
            internal string PageText
            {
                get
                {
                    if (shownPage != page)
                    {
                        shownText = string.Join("\n", lines, FirstLine, LinesOnPage);
                        shownPage = page;
                    }
                    return shownText;
                }
            }

            /// <summary>Turns to <paramref name="value"/>, clamped to the pages.</summary>
            internal void SetPage(int value)
            {
                int clamped = Mathf.Clamp(value, 0, PageCount - 1);
                if (clamped != page)
                    scroll = Vector2.zero;
                page = clamped;
            }

            internal void Draw()
            {
                using (new EditorGUILayout.HorizontalScope())
                {
                    using (new EditorGUI.DisabledScope(page == 0))
                        if (GUILayout.Button("Previous", GUILayout.ExpandWidth(false)))
                            SetPage(page - 1);
                    EditorGUILayout.LabelField(
                        "Lines "
                            + (FirstLine + 1).ToString("N0")
                            + "-"
                            + (FirstLine + LinesOnPage).ToString("N0")
                            + " of "
                            + lines.Length.ToString("N0"),
                        GUILayout.ExpandWidth(true)
                    );
                    using (new EditorGUI.DisabledScope(page + 1 >= PageCount))
                        if (GUILayout.Button("Next", GUILayout.ExpandWidth(false)))
                            SetPage(page + 1);
                }
                string text = PageText;
                scroll = EditorGUILayout.BeginScrollView(scroll, GUILayout.Height(320));
                using (new EditorGUI.DisabledScope(true))
                    EditorGUILayout.TextArea(text);
                EditorGUILayout.EndScrollView();
            }
        }
    }

    /// <summary>The figures an UdonCL Host program Inspector shows.</summary>
    internal sealed class UdonclHostProgramSummary
    {
        internal int Instructions;
        internal int ByteCodeBytes;
        internal int HeapSymbols;
        internal long HeapCapacity;
        internal int ExportedSymbols;
        internal int EntryPoints;
        internal long AssemblyBytes;
        internal int AssemblyLines;

        internal static UdonclHostProgramSummary Compute(IUdonProgram program, string assembly)
        {
            if (program == null)
                throw new ArgumentNullException(nameof(program));
            UdonclHostProgramSummary summary = new UdonclHostProgramSummary();
            byte[] byteCode = program.ByteCode ?? Array.Empty<byte>();
            summary.ByteCodeBytes = byteCode.Length;
            summary.Instructions = CountInstructions(byteCode);
            if (program.SymbolTable != null)
            {
                summary.HeapSymbols = program.SymbolTable.GetSymbols().Length;
                summary.ExportedSymbols = program.SymbolTable.GetExportedSymbols().Length;
            }
            if (program.EntryPoints != null)
                summary.EntryPoints = program.EntryPoints.GetExportedSymbols().Length;
            if (program.Heap != null)
                summary.HeapCapacity = program.Heap.GetHeapCapacity();
            assembly = assembly ?? "";
            summary.AssemblyBytes = Encoding.UTF8.GetByteCount(assembly);
            int lines = assembly.Length == 0 ? 0 : 1;
            foreach (char character in assembly)
                if (character == '\n')
                    ++lines;
            summary.AssemblyLines = lines;
            return summary;
        }

        /// <summary>
        /// Counts the instructions of Udon byte code: big-endian 32-bit
        /// opcodes, of which PUSH, JUMP_IF_FALSE, JUMP, EXTERN, ANNOTATION and
        /// JUMP_INDIRECT take one 32-bit operand.
        /// </summary>
        internal static int CountInstructions(byte[] byteCode)
        {
            int instructions = 0;
            int offset = 0;
            while (offset + 4 <= byteCode.Length)
            {
                uint opcode =
                    ((uint)byteCode[offset] << 24)
                    | ((uint)byteCode[offset + 1] << 16)
                    | ((uint)byteCode[offset + 2] << 8)
                    | byteCode[offset + 3];
                offset += HasOperand(opcode) ? 8 : 4;
                ++instructions;
            }
            return instructions;
        }

        private static bool HasOperand(uint opcode)
        {
            switch (opcode)
            {
                case 1: // PUSH
                case 4: // JUMP_IF_FALSE
                case 5: // JUMP
                case 6: // EXTERN
                case 7: // ANNOTATION
                case 8: // JUMP_INDIRECT
                    return true;
                default:
                    return false;
            }
        }
    }

    /// <summary>
    /// The asset Inspector of an UdonCL Host program: the SDK program asset
    /// Inspector, which draws the program's own summary GUI. Without it Unity
    /// would draw the default Inspector and its multi-megabyte source field.
    /// </summary>
    [CustomEditor(typeof(UdonclHostProgramAsset))]
    internal sealed class UdonclHostProgramAssetEditor : UdonProgramAssetEditor { }
}
