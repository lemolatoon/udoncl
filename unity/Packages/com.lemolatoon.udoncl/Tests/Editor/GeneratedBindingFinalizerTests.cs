using System;
using System.Collections.Generic;
using System.IO;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;
using VRC.Udon;

namespace Lemolatoon.Udoncl.Editor.Tests
{
    public sealed class GeneratedBindingFinalizerTests
    {
        [Test]
        public void ReimportedDispatchMaterialDropsOnlyExternalTensorDependencies()
        {
            string folder = "udoncl-static-tensor-reimport-" + Guid.NewGuid().ToString("N");
            string root = "Assets/" + folder;
            AssetDatabase.CreateFolder("Assets", folder);
            Material kernelMaterial = new Material(Shader.Find("Standard"));
            try
            {
                Texture2D external = new Texture2D(1, 1);
                Texture2D bundled = new Texture2D(1, 1);
                string externalPath = root + "/external.asset";
                string bundledPath = root + "/bundled.asset";
                AssetDatabase.CreateAsset(external, externalPath);
                AssetDatabase.CreateAsset(bundled, bundledPath);
                var externalIdentity = PersistentAssetIdentity(external);

                ValidatedKernel kernel = new ValidatedKernel(
                    1,
                    "test",
                    "test.shader",
                    "test.shader"
                );
                ValidatedDispatchMaterial dispatch = new ValidatedDispatchMaterial(
                    "__udoncl_test",
                    kernel
                );
                ValidatedDispatchMaterial[] sites = { dispatch };
                Dictionary<int, Material> kernels = new Dictionary<int, Material>
                {
                    { kernel.Id, kernelMaterial },
                };
                using (AssetImportTransaction import = new AssetImportTransaction())
                {
                    UdonclArtifactImporter.CreateOrUpdateDispatchMaterials(
                        import,
                        root,
                        sites,
                        kernels,
                        new HashSet<Texture2D>()
                    );
                    import.Commit();
                }

                string materialPath = UdonclArtifactImporter.DispatchMaterialAssetPath(
                    root,
                    dispatch.AssetName
                );
                Material previous = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
                var materialIdentity = PersistentAssetIdentity(previous);
                previous.SetTexture("_BumpMap", external);
                previous.SetTexture("_MainTex", bundled);
                EditorUtility.SetDirty(previous);
                AssetDatabase.SaveAssets();
                CollectionAssert.Contains(
                    AssetDatabase.GetDependencies(materialPath, false),
                    externalPath
                );

                kernelMaterial.shader = Shader.Find("Unlit/Texture");
                using (AssetImportTransaction import = new AssetImportTransaction())
                {
                    UdonclArtifactImporter.CreateOrUpdateDispatchMaterials(
                        import,
                        root,
                        sites,
                        kernels,
                        new HashSet<Texture2D> { external }
                    );
                    import.Commit();
                }

                string[] dependencies = AssetDatabase.GetDependencies(materialPath, false);
                CollectionAssert.DoesNotContain(dependencies, externalPath);
                CollectionAssert.Contains(dependencies, bundledPath);
                Assert.AreEqual(
                    materialIdentity,
                    PersistentAssetIdentity(AssetDatabase.LoadAssetAtPath<Material>(materialPath))
                );
                Assert.AreEqual(
                    externalIdentity,
                    PersistentAssetIdentity(AssetDatabase.LoadAssetAtPath<Texture2D>(externalPath))
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(kernelMaterial);
                AssetDatabase.DeleteAsset(root);
            }
        }

        private static (string Guid, long LocalId) PersistentAssetIdentity(UnityEngine.Object asset)
        {
            Assert.IsTrue(
                AssetDatabase.TryGetGUIDAndLocalFileIdentifier(
                    asset,
                    out string guid,
                    out long localId
                )
            );
            return (guid, localId);
        }

        [Test]
        public void FinalizerWaitsUntilGeneratedWrapperTypeIsCompiled()
        {
            const string root = "Assets/udoncl-generated/__binding_type_pending";
            AssetDatabase.DeleteAsset(root);
            Directory.CreateDirectory(root);
            File.WriteAllText(
                root + "/manifest.json",
                "{"
                    + "\"artifact_stage\":\"unity-udoncl-library\","
                    + "\"physical_export_abi\":\"udonsharp-worlds-sdk-3.10.5\","
                    + "\"program\":{\"name\":\"type_pending\","
                    + "\"binding_class\":\"UdonclTypePendingBinding\"}"
                    + "}"
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            try
            {
                GeneratedBindingFinalizer.FinalizeAvailableBindings();
                Assert.IsNull(
                    AssetDatabase.LoadAssetAtPath<GameObject>(
                        root + "/Prefabs/UdonclTypePendingBinding.prefab"
                    )
                );
            }
            finally
            {
                AssetDatabase.DeleteAsset(root);
                if (Directory.Exists(root))
                    Directory.Delete(root, true);
                AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            }
        }

        // -0.0, a quiet NaN with a payload, a signalling NaN, +Inf, the
        // smallest subnormal and 1.5.
        private static readonly int[] SingleBits =
        {
            unchecked((int)0x80000000),
            0x7FC00001,
            0x7F800001,
            0x7F800000,
            0x00000001,
            0x3FC00000,
        };

        private static byte[] LittleEndian(int[] words)
        {
            byte[] bytes = new byte[words.Length * 4];
            for (int index = 0; index < bytes.Length; ++index)
                bytes[index] = (byte)(words[index / 4] >> ((index & 3) * 8));
            return bytes;
        }

        private static int[] Bits(float[] singles)
        {
            // Copied as bytes, so no float operation can quiet a NaN.
            int[] bits = new int[singles.Length];
            Buffer.BlockCopy(singles, 0, bits, 0, singles.Length * 4);
            return bits;
        }

        [Test]
        public void TypedHeapImagesDecodeEveryElementTypeBitExactly()
        {
            CollectionAssert.AreEqual(
                SingleBits,
                Bits((float[])TypedHeapImages.Decode("SystemSingle", LittleEndian(SingleBits), 6))
            );
            CollectionAssert.AreEqual(
                new[] { int.MinValue, -1, 0x01020304 },
                (int[])
                    TypedHeapImages.Decode(
                        "SystemInt32",
                        LittleEndian(new[] { int.MinValue, -1, 0x01020304 }),
                        3
                    )
            );
            CollectionAssert.AreEqual(
                new ushort[] { 0, 1, 0x8000, 0xFFFF },
                (ushort[])
                    TypedHeapImages.Decode(
                        "SystemUInt16",
                        new byte[] { 0, 0, 1, 0, 0, 0x80, 0xFF, 0xFF },
                        4
                    )
            );
            CollectionAssert.AreEqual(
                new byte[] { 0, 127, 128, 255 },
                (byte[])TypedHeapImages.Decode("SystemByte", new byte[] { 0, 127, 128, 255 }, 4)
            );
        }

        [Test]
        public void TypedHeapImagesRejectAnImageOfAnotherLength()
        {
            Assert.Throws<InvalidDataException>(() =>
                TypedHeapImages.Decode("SystemUInt16", new byte[3], 2)
            );
            Assert.Throws<InvalidDataException>(() =>
                TypedHeapImages.Decode("SystemSingle", new byte[12], 2)
            );
            Assert.Throws<InvalidDataException>(() =>
                TypedHeapImages.Decode("SystemInt64", new byte[8], 1)
            );
            Assert.AreEqual(1, TypedHeapImages.ElementBytes("Byte", "SystemByte"));
            Assert.AreEqual(2, TypedHeapImages.ElementBytes("UInt16", "SystemUInt16"));
            Assert.AreEqual(4, TypedHeapImages.ElementBytes("Int32", "SystemInt32"));
            Assert.AreEqual(4, TypedHeapImages.ElementBytes("Single", "SystemSingle"));
            Assert.AreEqual(0, TypedHeapImages.ElementBytes("Single", "SystemInt32"));
            Assert.AreEqual(0, TypedHeapImages.ElementBytes("Int64", "SystemInt64"));
            Assert.AreEqual("uint16-heap.bytes", TypedHeapImages.FileName("UInt16"));
            Assert.AreEqual(
                "typed_heap_initializer_single",
                TypedHeapImages.ResourceName("Single")
            );
        }

        [Test]
        public void FinalizerBindsEveryTypedHeapImageAsTypedPublicVariable()
        {
            string root = Path.Combine(
                Path.GetTempPath(),
                "udoncl-typed-heaps-" + Guid.NewGuid().ToString("N")
            );
            Directory.CreateDirectory(Path.Combine(root, "Sources"));
            GameObject host = new GameObject("typed heap images");
            try
            {
                File.WriteAllBytes(
                    Path.Combine(root, "Sources", "byte-heap.bytes"),
                    new byte[] { 0, 200, 7 }
                );
                File.WriteAllBytes(
                    Path.Combine(root, "Sources", "uint16-heap.bytes"),
                    new byte[] { 0xFE, 0xFF, 3, 0 }
                );
                File.WriteAllBytes(
                    Path.Combine(root, "Sources", "int32-heap.bytes"),
                    LittleEndian(new[] { 5, -7 })
                );
                File.WriteAllBytes(
                    Path.Combine(root, "Sources", "single-heap.bytes"),
                    LittleEndian(SingleBits)
                );
                ProgramInfo program = new ProgramInfo
                {
                    typed_heap_initializers = new[]
                    {
                        Initializer("Byte", "__vrc_byte_heap", "SystemByte", 3),
                        Initializer("UInt16", "__vrc_uint16_heap", "SystemUInt16", 2),
                        Initializer("Int32", "__vrc_global_bank_i32", "SystemInt32", 2),
                        Initializer("Single", "__vrc_global_bank_f32", "SystemSingle", 6),
                    },
                };
                host.AddComponent(typeof(UdonBehaviour));
                UdonBehaviour behaviour = host.GetComponent<UdonBehaviour>();
                GeneratedBindingFinalizer.BindTypedHeapImages(
                    behaviour,
                    program,
                    root.Replace('\\', '/')
                );

                Assert.IsTrue(
                    behaviour.publicVariables.TryGetVariableValue(
                        "__vrc_byte_heap",
                        out byte[] bytes
                    )
                );
                CollectionAssert.AreEqual(new byte[] { 0, 200, 7 }, bytes);
                Assert.IsTrue(
                    behaviour.publicVariables.TryGetVariableValue(
                        "__vrc_uint16_heap",
                        out ushort[] halves
                    )
                );
                CollectionAssert.AreEqual(new ushort[] { 0xFFFE, 3 }, halves);
                Assert.IsTrue(
                    behaviour.publicVariables.TryGetVariableValue(
                        "__vrc_global_bank_i32",
                        out int[] words
                    )
                );
                CollectionAssert.AreEqual(new[] { 5, -7 }, words);
                Assert.IsTrue(
                    behaviour.publicVariables.TryGetVariableValue(
                        "__vrc_global_bank_f32",
                        out float[] singles
                    )
                );
                CollectionAssert.AreEqual(SingleBits, Bits(singles));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(host);
                Directory.Delete(root, true);
            }
        }

        [Test]
        public void FinalizerBindsNoTypedHeapWithoutInitializers()
        {
            GameObject host = new GameObject("no typed heap images");
            try
            {
                host.AddComponent(typeof(UdonBehaviour));
                UdonBehaviour behaviour = host.GetComponent<UdonBehaviour>();
                GeneratedBindingFinalizer.BindTypedHeapImages(
                    behaviour,
                    new ProgramInfo(),
                    "Assets/udoncl-generated/__no_typed_heaps"
                );
                Assert.IsFalse(
                    behaviour.publicVariables.TryGetVariableType("__vrc_byte_heap", out Type _)
                );
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(host);
            }
        }

        private static TypedHeapInitializerInfo Initializer(
            string heap,
            string slot,
            string elementType,
            int length
        )
        {
            return new TypedHeapInitializerInfo
            {
                heap = heap,
                slot = slot,
                element_type = elementType,
                length = length,
                initializer = TypedHeapImages.FileName(heap),
            };
        }

        [Test]
        public void PendingBindingScenePlacementIsScopedAndConsumedOnce()
        {
            GeneratedBindingScenePlacement.ClearRequest();
            try
            {
                GeneratedBindingScenePlacement.Request("hello_dispatch");
                Assert.IsFalse(GeneratedBindingScenePlacement.ConsumeRequest("saxpy_demo"));
                Assert.IsTrue(GeneratedBindingScenePlacement.ConsumeRequest("hello_dispatch"));
                Assert.IsFalse(GeneratedBindingScenePlacement.ConsumeRequest("hello_dispatch"));
            }
            finally
            {
                GeneratedBindingScenePlacement.ClearRequest();
            }
        }
    }
}
