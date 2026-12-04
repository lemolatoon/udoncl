using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UdonSharp;
using UdonSharpEditor;
using UnityEditor;
using UnityEngine;
using VRC.Udon;
using VRC.Udon.Common;
using VRC.Udon.Editor.ProgramSources;
using SyncType = VRC.SDKBase.Networking.SyncType;

namespace Lemolatoon.Udoncl.Editor
{
    [InitializeOnLoad]
    public static class GeneratedBindingFinalizer
    {
        private const string GeneratedRoot = "Assets/udoncl-generated";
        private const string GeneratedNamespace = "Lemolatoon.Udoncl.Generated";

        /// <summary>
        /// Name of the child GameObject of a binding prefab that holds the
        /// Host program's UdonBehaviour.
        /// </summary>
        public const string HostObjectName = "Host";

        /// <summary>
        /// Passes the reload finalizer makes over bindings that are not ready
        /// (their U# programs are not compiled yet) before it gives up.
        /// </summary>
        internal const int MaximumPasses = 120;

        /// <summary>Seconds between two passes over bindings that are not ready.</summary>
        internal const double RetrySeconds = 1.0;

        private static bool _scheduled;
        private static bool _waitingForRetry;
        private static int _passes;
        private static double _retryTime;

        static GeneratedBindingFinalizer()
        {
            Schedule();
        }

        /// <summary>
        /// Finalizes the generated bindings once the Editor is idle, as an
        /// assembly reload and an import do. A binding that is not ready yet
        /// is finalized by a later pass: after a reload UdonSharp compiles its
        /// programs while the Editor runs, and no further reload follows.
        /// </summary>
        internal static void Schedule()
        {
            // A new request gets every pass, also while earlier ones wait.
            _passes = 0;
            if (_scheduled)
                return;
            _scheduled = true;
            EditorApplication.delayCall += RunScheduled;
        }

        public static int FinalizeAvailableBindings()
        {
            return FinalizeAvailableBindings(null);
        }

        /// <summary>
        /// Finalizes every generated binding that is ready and adds one
        /// line to <paramref name="pending"/> for each binding that is not.
        /// </summary>
        internal static int FinalizeAvailableBindings(List<string> pending)
        {
            if (!Directory.Exists(GeneratedRoot))
                return 0;

            int finalized = 0;
            foreach (string programRoot in Directory.GetDirectories(GeneratedRoot))
            {
                string manifestPath = Path.Combine(programRoot, "manifest.json");
                if (!File.Exists(manifestPath))
                    continue;
                UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                    File.ReadAllText(manifestPath)
                );
                if (
                    manifest == null
                    || manifest.artifact_stage != "unity-udoncl-library"
                    || manifest.physical_export_abi != "udonsharp-worlds-sdk-3.10.5"
                    || manifest.program == null
                    // The importer installs only a compiler-written binding,
                    // which the manifest names.
                    || string.IsNullOrEmpty(manifest.program.binding_class)
                )
                    continue;

                string className = manifest.program.binding_class;
                string namespaceName = string.IsNullOrEmpty(manifest.program.binding_namespace)
                    ? GeneratedNamespace
                    : manifest.program.binding_namespace;
                string prefabDirectory = programRoot.Replace('\\', '/') + "/Prefabs";
                string prefabPath = prefabDirectory + "/" + className + ".prefab";

                Type wrapperType = TypeCache
                    .GetTypesDerivedFrom<UdonSharpBehaviour>()
                    .SingleOrDefault(type => type.FullName == namespaceName + "." + className);
                string programName = manifest.program.name;
                if (wrapperType == null)
                {
                    pending?.Add(programName + ": the binding " + className + " is not compiled");
                    continue;
                }

                PackagedExampleUsage usage = PackagedExampleUsageGenerator.ForProgram(
                    manifest.program.name
                );
                bool expectsExample =
                    usage != null
                    && File.Exists(Path.Combine(programRoot, "Examples", usage.ClassName + ".cs"));
                Type exampleType =
                    usage == null
                        ? null
                        : TypeCache
                            .GetTypesDerivedFrom<UdonSharpBehaviour>()
                            .SingleOrDefault(type =>
                                type.FullName == GeneratedNamespace + "." + usage.ClassName
                            );
                if (expectsExample && exampleType == null)
                {
                    pending?.Add(
                        programName + ": the example " + usage.ClassName + " is not compiled"
                    );
                    continue;
                }
                if (exampleType != null)
                {
                    UdonSharpProgramAsset exampleProgram =
                        UdonSharpEditorUtility.GetUdonSharpProgramAsset(exampleType);
                    if (
                        exampleProgram == null
                        || exampleProgram.SerializedProgramAsset == null
                        || exampleProgram.CompiledVersion != UdonSharpProgramVersion.CurrentVersion
                    )
                    {
                        pending?.Add(
                            programName
                                + ": the U# program of "
                                + usage.ClassName
                                + " is not compiled"
                        );
                        continue;
                    }
                }
                UdonSharpProgramAsset wrapperProgram =
                    UdonSharpEditorUtility.GetUdonSharpProgramAsset(wrapperType);
                if (
                    wrapperProgram == null
                    || wrapperProgram.SerializedProgramAsset == null
                    || wrapperProgram.CompiledVersion != UdonSharpProgramVersion.CurrentVersion
                )
                {
                    pending?.Add(
                        programName + ": the U# program of " + className + " is not compiled"
                    );
                    continue;
                }

                string programPath =
                    programRoot.Replace('\\', '/') + "/Programs/host_program.asset";
                UdonAssemblyProgramAsset programAsset =
                    AssetDatabase.LoadAssetAtPath<UdonAssemblyProgramAsset>(programPath);
                if (programAsset == null)
                    throw new InvalidDataException(
                        "Generated Udon program asset is missing: " + programPath
                    );

                EnsureFolders(prefabDirectory);
                using (AssetImportTransaction transaction = new AssetImportTransaction())
                {
                    if (UdonclHostProgramAsset.IsStockProgram(programAsset))
                        programAsset = MigrateProgramAsset(transaction, programPath);
                    CreateBindingPrefab(
                        transaction,
                        prefabPath,
                        className,
                        wrapperType,
                        exampleType,
                        programAsset,
                        manifest,
                        programRoot.Replace('\\', '/')
                    );
                    transaction.Commit();
                }
                if (GeneratedBindingScenePlacement.ConsumeRequest(manifest.program.name))
                {
                    GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
                    GeneratedBindingScenePlacement.Instantiate(prefab);
                }
                finalized++;
            }
            return finalized;
        }

        /// <summary>
        /// Converts the stock SDK Host program asset of an earlier import to an
        /// <see cref="UdonclHostProgramAsset"/> in place, keeping its GUID. If
        /// Unity cannot convert it, the stock asset is kept, and importing the
        /// artifact again replaces it.
        /// </summary>
        private static UdonAssemblyProgramAsset MigrateProgramAsset(
            AssetImportTransaction transaction,
            string programPath
        )
        {
            transaction.Track(programPath);
            UdonclHostProgramAsset converted = UdonclHostProgramAsset.ConvertInPlace(programPath);
            if (converted != null)
                return converted;
            Debug.LogWarning(
                "Unity could not convert the Host program "
                    + programPath
                    + " to an UdonCL Host program asset; import the artifact again to replace it."
            );
            UdonAssemblyProgramAsset programAsset =
                AssetDatabase.LoadAssetAtPath<UdonAssemblyProgramAsset>(programPath);
            if (programAsset == null)
                throw new InvalidDataException(
                    "Generated Udon program asset is missing: " + programPath
                );
            return programAsset;
        }

        private static void RunScheduled()
        {
            if (EditorApplication.isCompiling || EditorApplication.isUpdating)
            {
                EditorApplication.delayCall += RunScheduled;
                return;
            }
            List<string> pending = new List<string>();
            try
            {
                FinalizeAvailableBindings(pending);
            }
            catch
            {
                _scheduled = false;
                throw;
            }
            if (pending.Count == 0)
            {
                _scheduled = false;
                return;
            }
            if (++_passes >= MaximumPasses)
            {
                _scheduled = false;
                Debug.LogWarning(
                    "UdonCL could not finish "
                        + pending.Count
                        + " generated binding prefab(s) after "
                        + _passes
                        + " passes; import the artifact again, or reopen the project, "
                        + "once UdonSharp has compiled it:\n"
                        + string.Join("\n", pending)
                );
                return;
            }
            // UdonSharp compiles while the Editor runs: try again shortly.
            _retryTime = EditorApplication.timeSinceStartup + RetrySeconds;
            if (!_waitingForRetry)
            {
                _waitingForRetry = true;
                EditorApplication.update += WaitForRetry;
            }
        }

        private static void WaitForRetry()
        {
            if (EditorApplication.timeSinceStartup < _retryTime)
                return;
            EditorApplication.update -= WaitForRetry;
            _waitingForRetry = false;
            RunScheduled();
        }

        private static void CreateBindingPrefab(
            AssetImportTransaction transaction,
            string prefabPath,
            string className,
            Type wrapperType,
            Type exampleType,
            UdonAssemblyProgramAsset programAsset,
            UdonclManifest manifest,
            string programRoot
        )
        {
            transaction.Track(prefabPath);
            GameObject root = new GameObject(className);
            try
            {
                // The Host program has its own child GameObject, so selecting
                // the binding root draws only the binding's inspector and not
                // the inspector of the Host's (large) program source.
                GameObject host = new GameObject(HostObjectName);
                host.transform.SetParent(root.transform, false);
                UdonBehaviour program = host.AddComponent<UdonBehaviour>();
                program.programSource = programAsset;
                program.SyncMethod = SyncType.None;
                SerializedObject serializedProgram = new SerializedObject(program);
                serializedProgram.FindProperty("serializedProgramAsset").objectReferenceValue =
                    programAsset.SerializedProgramAsset;
                serializedProgram.ApplyModifiedPropertiesWithoutUndo();
                if (
                    manifest.program != null
                    && !string.IsNullOrEmpty(manifest.program.raw_heap_initializer)
                )
                {
                    if (
                        string.IsNullOrEmpty(manifest.program.raw_heap_slot)
                        || manifest.program.raw_heap_words <= 0
                    )
                        throw new InvalidDataException(
                            "Generated raw heap initializer metadata is incomplete."
                        );
                    string rawHeapPath = programRoot + "/Sources/raw-heap.bytes";
                    byte[] rawHeapBytes = File.ReadAllBytes(rawHeapPath);
                    if ((rawHeapBytes.Length + 3) / 4 != manifest.program.raw_heap_words)
                        throw new InvalidDataException(
                            "Generated raw heap initializer length does not match the manifest."
                        );
                    int[] rawHeap = new int[manifest.program.raw_heap_words];
                    for (int byteIndex = 0; byteIndex < rawHeapBytes.Length; ++byteIndex)
                        rawHeap[byteIndex / 4] |= rawHeapBytes[byteIndex] << ((byteIndex & 3) * 8);
                    SetPublicVariable(program, manifest.program.raw_heap_slot, rawHeap);
                }
                if (manifest.program != null)
                    BindTypedHeapImages(program, manifest.program, programRoot);
                if (
                    manifest.program != null
                    && !string.IsNullOrEmpty(manifest.program.buffer_copy_shader)
                    && manifest.program.buffer_copy_program_slot
                )
                {
                    string materialPath = programRoot + "/Materials/buffer-copy.mat";
                    Material material = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
                    if (material == null)
                        throw new InvalidDataException(
                            "Generated buffer copy material is missing: " + materialPath
                        );
                    SetPublicVariable(program, "__udoncl_buffer_copy_material", material);
                }
                // Every dispatch site Blits through its own material.
                if (manifest.dispatch_materials != null)
                    foreach (DispatchMaterialInfo dispatch in manifest.dispatch_materials)
                    {
                        if (
                            dispatch == null
                            || string.IsNullOrEmpty(dispatch.slot)
                            || !dispatch.slot.StartsWith("__udoncl_", StringComparison.Ordinal)
                        )
                            throw new InvalidDataException(
                                "Generated dispatch material metadata is malformed."
                            );
                        string materialPath = UdonclArtifactImporter.DispatchMaterialAssetPath(
                            programRoot,
                            dispatch.slot.Substring("__udoncl_".Length)
                        );
                        Material material = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
                        if (material == null)
                            throw new InvalidDataException(
                                "Generated dispatch material is missing: " + materialPath
                            );
                        SetPublicVariable(program, dispatch.slot, material);
                    }

                UdonSharpBehaviour wrapper = root.AddUdonSharpComponent(wrapperType);
                SerializedObject serializedWrapper = new SerializedObject(wrapper);
                SerializedProperty programProperty = serializedWrapper.FindProperty("program");
                if (programProperty == null)
                    throw new InvalidDataException(
                        "Generated wrapper does not contain its program binding."
                    );
                programProperty.objectReferenceValue = program;
                int[] bufferLogicalBytes = null;
                RenderTexture[] bufferTextures = null;
                Texture2D[] staticTensorTextures = null;
                Material bufferCopyMaterial = null;
                if (
                    manifest.device != null
                    && manifest.device.buffers != null
                    && manifest.device.buffers.Length != 0
                )
                {
                    DeviceBufferInfo[] buffers = manifest.device.buffers;
                    bufferLogicalBytes = new int[buffers.Length];
                    bufferTextures = new RenderTexture[buffers.Length];
                    SerializedProperty logicalBytes = serializedWrapper.FindProperty(
                        "deviceBufferLogicalBytes"
                    );
                    SerializedProperty textures = serializedWrapper.FindProperty("deviceBuffers");
                    SerializedProperty copyMaterial = serializedWrapper.FindProperty(
                        "bufferCopyMaterial"
                    );
                    if (logicalBytes == null || textures == null || copyMaterial == null)
                        throw new InvalidDataException(
                            "Generated wrapper does not contain its Device buffer transfer binding."
                        );
                    logicalBytes.arraySize = buffers.Length;
                    textures.arraySize = buffers.Length;
                    for (int index = 0; index < buffers.Length; ++index)
                    {
                        DeviceBufferInfo buffer = buffers[index];
                        bufferLogicalBytes[index] = buffer.logical_bytes;
                        string texturePath =
                            programRoot
                            + "/RenderTextures/"
                            + UdonclArtifactImporter.DeviceBufferFileName(buffer.id, buffer.name);
                        bufferTextures[index] = AssetDatabase.LoadAssetAtPath<RenderTexture>(
                            texturePath
                        );
                        if (bufferTextures[index] == null)
                            throw new InvalidDataException(
                                "Generated Device buffer is missing: " + texturePath
                            );
                        logicalBytes.GetArrayElementAtIndex(index).intValue = bufferLogicalBytes[
                            index
                        ];
                        textures.GetArrayElementAtIndex(index).objectReferenceValue =
                            bufferTextures[index];
                    }
                    if (
                        manifest.program == null
                        || string.IsNullOrEmpty(manifest.program.buffer_pool_slot)
                    )
                        throw new InvalidDataException(
                            "Generated Device buffer pool metadata is missing."
                        );
                    SetPublicVariable(program, manifest.program.buffer_pool_slot, bufferTextures);
                    string materialPath = programRoot + "/Materials/buffer-copy.mat";
                    bufferCopyMaterial = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
                    copyMaterial.objectReferenceValue = bufferCopyMaterial;
                    if (bufferCopyMaterial == null)
                        throw new InvalidDataException(
                            "Generated Device buffer transfer material is missing: " + materialPath
                        );
                }
                // A word-texel program snapshots the destination of a partial
                // transfer into its scratch texture, in the Host program and
                // in the binding's uploads.
                RenderTexture transferScratch = null;
                if (
                    manifest.program != null
                    && manifest.program.transfer_scratch != null
                    && !string.IsNullOrEmpty(manifest.program.transfer_scratch.slot)
                )
                {
                    string scratchPath =
                        programRoot
                        + "/RenderTextures/"
                        + UdonclArtifactImporter.TransferScratchFileName;
                    transferScratch = AssetDatabase.LoadAssetAtPath<RenderTexture>(scratchPath);
                    if (transferScratch == null)
                        throw new InvalidDataException(
                            "Generated transfer scratch texture is missing: " + scratchPath
                        );
                    if (manifest.program.transfer_scratch.program_slot)
                        SetPublicVariable(
                            program,
                            manifest.program.transfer_scratch.slot,
                            transferScratch
                        );
                    SerializedProperty scratchProperty = serializedWrapper.FindProperty(
                        "transferScratch"
                    );
                    if (scratchProperty == null)
                        throw new InvalidDataException(
                            "Generated wrapper does not contain its transfer scratch binding."
                        );
                    scratchProperty.objectReferenceValue = transferScratch;
                }
                if (manifest.static_tensors != null && manifest.static_tensors.Length != 0)
                {
                    staticTensorTextures = new Texture2D[manifest.static_tensors.Length];
                    SerializedProperty staticTensors = serializedWrapper.FindProperty(
                        "staticTensors"
                    );
                    if (staticTensors == null)
                        throw new InvalidDataException(
                            "Generated wrapper does not contain its static tensor table."
                        );
                    staticTensors.arraySize = staticTensorTextures.Length;
                    for (int index = 0; index < manifest.static_tensors.Length; ++index)
                    {
                        StaticTensorInfo tensor = manifest.static_tensors[index];
                        if (tensor.storage == "external")
                        {
                            staticTensors.GetArrayElementAtIndex(tensor.id).objectReferenceValue =
                                null;
                            continue;
                        }
                        string texturePath =
                            programRoot
                            + "/Textures/"
                            + UdonclArtifactImporter.StaticTensorFileName(tensor.id, tensor.name);
                        Texture2D texture = AssetDatabase.LoadAssetAtPath<Texture2D>(texturePath);
                        if (texture == null)
                            throw new InvalidDataException(
                                "Generated static tensor texture is missing: " + texturePath
                            );
                        staticTensorTextures[tensor.id] = texture;
                        staticTensors.GetArrayElementAtIndex(tensor.id).objectReferenceValue =
                            texture;
                    }
                    if (
                        manifest.program != null
                        && !string.IsNullOrEmpty(manifest.program.static_tensor_table_slot)
                    )
                        SetPublicVariable(
                            program,
                            manifest.program.static_tensor_table_slot,
                            staticTensorTextures
                        );
                }
                serializedWrapper.ApplyModifiedPropertiesWithoutUndo();
                UdonSharpEditorUtility.CopyProxyToUdon(wrapper, ProxySerializationPolicy.All);
                UdonBehaviour wrapperBacking = UdonSharpEditorUtility.GetBackingUdonBehaviour(
                    wrapper
                );
                SetPublicVariable(wrapperBacking, "program", program);
                if (staticTensorTextures != null)
                    SetPublicVariable(wrapperBacking, "staticTensors", staticTensorTextures);
                if (bufferLogicalBytes != null)
                {
                    SetPublicVariable(
                        wrapperBacking,
                        "deviceBufferLogicalBytes",
                        bufferLogicalBytes
                    );
                    SetPublicVariable(wrapperBacking, "deviceBuffers", bufferTextures);
                    SetPublicVariable(wrapperBacking, "bufferCopyMaterial", bufferCopyMaterial);
                }
                if (transferScratch != null)
                    SetPublicVariable(wrapperBacking, "transferScratch", transferScratch);

                if (exampleType != null)
                {
                    UdonSharpBehaviour example = root.AddUdonSharpComponent(exampleType);
                    SerializedObject serializedExample = new SerializedObject(example);
                    SerializedProperty binding = serializedExample.FindProperty("binding");
                    if (binding == null)
                        throw new InvalidDataException(
                            "Packaged example does not contain its generated binding reference."
                        );
                    binding.objectReferenceValue = wrapper;
                    serializedExample.ApplyModifiedPropertiesWithoutUndo();
                    UdonSharpEditorUtility.CopyProxyToUdon(example, ProxySerializationPolicy.All);
                    UdonBehaviour exampleBacking = UdonSharpEditorUtility.GetBackingUdonBehaviour(
                        example
                    );
                    SetPublicVariable(exampleBacking, "binding", wrapperBacking);
                }

                PrefabUtility.SaveAsPrefabAsset(root, prefabPath, out bool success);
                if (!success || AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath) == null)
                    throw new InvalidOperationException(
                        "Could not create generated UdonCL binding prefab: " + prefabPath
                    );
            }
            finally
            {
                root.hideFlags = HideFlags.HideAndDontSave;
                EditorApplication.delayCall += () =>
                {
                    if (root != null)
                        UnityEngine.Object.DestroyImmediate(root);
                };
            }
        }

        /// <summary>
        /// Sets the initial image of every typed heap the manifest names as
        /// the program's public variable: the array the importer copied to
        /// <c>Sources/</c>, built bit-exactly from its little-endian bytes.
        /// The program then neither creates nor fills the heap itself.
        /// </summary>
        internal static void BindTypedHeapImages(
            UdonBehaviour program,
            ProgramInfo programInfo,
            string programRoot
        )
        {
            if (programInfo.typed_heap_initializers == null)
                return;
            foreach (TypedHeapInitializerInfo initializer in programInfo.typed_heap_initializers)
            {
                if (
                    initializer == null
                    || TypedHeapImages.ElementBytes(initializer.heap, initializer.element_type) == 0
                    || string.IsNullOrEmpty(initializer.slot)
                    || initializer.length <= 0
                )
                    throw new InvalidDataException(
                        "Generated typed heap initializer metadata is malformed."
                    );
                string imagePath =
                    programRoot + "/Sources/" + TypedHeapImages.FileName(initializer.heap);
                Array image = TypedHeapImages.Decode(
                    initializer.element_type,
                    File.ReadAllBytes(imagePath),
                    initializer.length
                );
                switch (image)
                {
                    case byte[] bytes:
                        SetPublicVariable(program, initializer.slot, bytes);
                        break;
                    case ushort[] halves:
                        SetPublicVariable(program, initializer.slot, halves);
                        break;
                    case int[] words:
                        SetPublicVariable(program, initializer.slot, words);
                        break;
                    case float[] singles:
                        SetPublicVariable(program, initializer.slot, singles);
                        break;
                    default:
                        throw new InvalidDataException(
                            "Generated typed heap initializer has an unsupported element type."
                        );
                }
            }
        }

        private static void SetPublicVariable<T>(UdonBehaviour behaviour, string symbol, T value)
        {
            if (
                behaviour.publicVariables.TryGetVariableType(symbol, out Type existingType)
                && existingType != typeof(T)
            )
                behaviour.publicVariables.RemoveVariable(symbol);
            if (!behaviour.publicVariables.TrySetVariableValue(symbol, value))
            {
                behaviour.publicVariables.RemoveVariable(symbol);
                if (!behaviour.publicVariables.TryAddVariable(new UdonVariable<T>(symbol, value)))
                    throw new InvalidOperationException(
                        "Could not bind generated Udon variable: " + symbol
                    );
            }
        }

        private static void EnsureFolders(string path)
        {
            string[] parts = path.Split('/');
            string current = parts[0];
            for (int index = 1; index < parts.Length; ++index)
            {
                string next = current + "/" + parts[index];
                if (!AssetDatabase.IsValidFolder(next))
                    AssetDatabase.CreateFolder(current, parts[index]);
                current = next;
            }
        }
    }

    /// <summary>
    /// The initial images of the typed heaps of a Host program
    /// (docs/architecture/host-typed-heaps.md): one bytes resource per heap,
    /// the little-endian elements of the whole array.
    /// </summary>
    internal static class TypedHeapImages
    {
        /// <summary>
        /// The bytes of one element of <paramref name="heap"/>, or 0 when the
        /// heap is unknown or <paramref name="elementType"/> is not its
        /// element type.
        /// </summary>
        internal static int ElementBytes(string heap, string elementType)
        {
            switch (heap)
            {
                case "Byte":
                    return elementType == "SystemByte" ? 1 : 0;
                case "UInt16":
                    return elementType == "SystemUInt16" ? 2 : 0;
                case "Int32":
                    return elementType == "SystemInt32" ? 4 : 0;
                case "Single":
                    return elementType == "SystemSingle" ? 4 : 0;
                default:
                    return 0;
            }
        }

        /// <summary>The fixed file name of a heap's image, such as byte-heap.bytes.</summary>
        internal static string FileName(string heap)
        {
            return heap.ToLowerInvariant() + "-heap.bytes";
        }

        /// <summary>The manifest resource name of a heap's image.</summary>
        internal static string ResourceName(string heap)
        {
            return "typed_heap_initializer_" + heap.ToLowerInvariant();
        }

        /// <summary>
        /// The typed array of <paramref name="length"/> elements whose
        /// little-endian bytes are <paramref name="bytes"/>. The bytes are
        /// copied with <see cref="Buffer.BlockCopy"/>, never converted through
        /// arithmetic, so every float keeps its bits (-0.0 and NaN payloads
        /// included).
        /// </summary>
        internal static Array Decode(string elementType, byte[] bytes, int length)
        {
            if (!BitConverter.IsLittleEndian)
                throw new PlatformNotSupportedException(
                    "Typed heap images are little-endian; this platform is not."
                );
            if (bytes == null || length <= 0)
                throw new InvalidDataException("Typed heap image is empty.");
            Array array;
            switch (elementType)
            {
                case "SystemByte":
                    array = new byte[length];
                    break;
                case "SystemUInt16":
                    array = new ushort[length];
                    break;
                case "SystemInt32":
                    array = new int[length];
                    break;
                case "SystemSingle":
                    array = new float[length];
                    break;
                default:
                    throw new InvalidDataException(
                        "Unsupported typed heap element type: " + elementType
                    );
            }
            if (bytes.Length != Buffer.ByteLength(array))
                throw new InvalidDataException(
                    "Typed heap image has "
                        + bytes.Length
                        + " bytes; "
                        + length
                        + " "
                        + elementType
                        + " elements need "
                        + Buffer.ByteLength(array)
                        + "."
                );
            Buffer.BlockCopy(bytes, 0, array, 0, bytes.Length);
            return array;
        }
    }

    internal static class GeneratedBindingScenePlacement
    {
        private const string PendingProgramKey = "Lemolatoon.Udoncl.PendingBindingSceneProgram";

        internal static void Request(string programName)
        {
            if (string.IsNullOrEmpty(programName))
                throw new ArgumentException("Program name is empty.", nameof(programName));
            SessionState.SetString(PendingProgramKey, programName);
        }

        internal static bool ConsumeRequest(string programName)
        {
            if (
                string.IsNullOrEmpty(programName)
                || SessionState.GetString(PendingProgramKey, "") != programName
            )
                return false;
            SessionState.EraseString(PendingProgramKey);
            return true;
        }

        internal static void ClearRequest()
        {
            SessionState.EraseString(PendingProgramKey);
        }

        internal static GameObject Instantiate(GameObject prefab)
        {
            if (prefab == null)
                throw new ArgumentNullException(nameof(prefab));
            GameObject instance = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
            if (instance == null)
                throw new InvalidOperationException(
                    "Unity could not instantiate the generated UdonCL binding prefab."
                );
            Undo.RegisterCreatedObjectUndo(instance, "Add UdonCL Binding");
            Selection.activeGameObject = instance;
            return instance;
        }
    }
}
