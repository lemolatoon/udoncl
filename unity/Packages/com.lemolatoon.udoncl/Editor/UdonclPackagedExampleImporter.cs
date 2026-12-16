using System;
using System.IO;
using System.IO.Compression;
using System.Text;
using UnityEditor;
using UnityEngine;

namespace Lemolatoon.Udoncl.Editor
{
    internal static class UdonclPackagedExampleImporter
    {
        private const string MnistArchive = "onnx-mnist.zip.bytes";
        private const string SaxpyArchive = "saxpy.zip.bytes";
        private const string WaterMdArchive = "water-md.zip.bytes";
        private const string MnistControllerTemplate = "generic-onnx-mnist-test-controller.cs.txt";
        private const string TransformerControllerTemplate =
            "generic-onnx-transformer-test-controller.cs.txt";
        private const string TokenizerControllerTemplate =
            "tinyllama-tokenizer-test-controller.cs.txt";
        private const string ConversationControllerTemplate =
            "tinyllama-conversation-test-controller.cs.txt";
        private const string ConversationLifecycleTestTemplate =
            "tinyllama-conversation-lifecycle-test.cs.txt";
        private const string PrefillControllerTemplate = "tinyllama-prefill-test-controller.cs.txt";
        private const string PrefillLifecycleTestTemplate =
            "tinyllama-prefill-lifecycle-test.cs.txt";
        private const string StepControllerTemplate = "tinyllama-step-test-controller.cs.txt";
        private const string StepValidationTestTemplate = "tinyllama-step-lifecycle-test.cs.txt";
        private const string ChatControllerTemplate = "tinyllama-chat-test-controller.cs.txt";
        private const string ChatLifecycleTestTemplate = "tinyllama-chat-lifecycle-test.cs.txt";
        private const string MultiTurnChatControllerTemplate =
            "tinyllama-multi-turn-chat-test-controller.cs.txt";
        private const string MultiTurnChatLifecycleTestTemplate =
            "tinyllama-multi-turn-chat-lifecycle-test.cs.txt";
        private const string MinimalChatControllerTemplate =
            "tinyllama-minimal-chat-test-controller.cs.txt";
        private const string MinimalChatLifecycleTestTemplate =
            "tinyllama-minimal-chat-lifecycle-test.cs.txt";
        private const string Lfm2ChatControllerTemplate = "lfm2-chat-test-controller.cs.txt";
        private const string Lfm2ChatLifecycleTestTemplate = "lfm2-chat-lifecycle-test.cs.txt";
        private const string SdVaeControllerTemplate = "sd-vae-test-controller.cs.txt";
        private const string SdVaeLifecycleTestTemplate = "sd-vae-lifecycle-test.cs.txt";
        private const string SdUnetControllerTemplate = "sd-unet-test-controller.cs.txt";
        private const string SdUnetLifecycleTestTemplate = "sd-unet-lifecycle-test.cs.txt";
        private const string SdTextEncoderControllerTemplate =
            "sd-text-encoder-test-controller.cs.txt";
        private const string SdTextEncoderLifecycleTestTemplate =
            "sd-text-encoder-lifecycle-test.cs.txt";
        private const string SampleValidationRoot = "Assets/UdonclSampleValidation";
        private const string TinyLlamaChatSample = "TinyLlama Chat";
        private const string Lfm2ChatSample = "LFM2 Chat";
        private const string TinyLlamaChatBindingStub = "tinyllama-chat-binding.cs.txt";
        private const string Lfm2ChatBindingStub = "lfm2-chat-binding.cs.txt";

        [MenuItem("Tools/udoncl/Examples/Import C and OpenCL SAXPY")]
        private static void ImportSaxpy()
        {
            Import(SaxpyArchive);
        }

        [MenuItem("Tools/udoncl/Examples/Import ONNX MNIST")]
        private static void ImportMnist()
        {
            Import(MnistArchive);
        }

        [MenuItem("Tools/udoncl/Examples/Import Water MD")]
        private static void ImportWaterMd()
        {
            Import(WaterMdArchive);
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Packaged Example Validation")]
        public static void PreparePackagedExampleValidation()
        {
            if (!Application.isBatchMode)
                throw new InvalidOperationException(
                    "Packaged example validation setup is batchmode-only."
                );
            PrepareValidationExample(SaxpyArchive, "saxpy_demo");
            // Prepare Public MNIST Validation already imported the CMake
            // artifact the MNIST archive is packaged from, so only its controller is
            // added there; a fresh project imports the archive itself.
            const string mnistRoot = "Assets/udoncl-generated/generic_onnx_mnist";
            if (AssetDatabase.IsValidFolder(mnistRoot))
            {
                if (string.IsNullOrEmpty(InstallUsageExample(mnistRoot)))
                    throw new InvalidOperationException(
                        "Packaged example did not generate its U# controller: generic_onnx_mnist"
                    );
            }
            else
            {
                PrepareValidationExample(MnistArchive, "generic_onnx_mnist");
            }
            // The Water MD Package Sample is its usage example, so the
            // import installs no generated controller.
            PrepareValidationExample(WaterMdArchive, "water_md", false);
            EnsureValidationSceneSaved();
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        }

        [MenuItem("Tools/udoncl/Internal/Ensure Validation Scene Saved")]
        public static void EnsureValidationSceneSaved()
        {
            UnityEngine.SceneManagement.Scene scene =
                UnityEditor.SceneManagement.EditorSceneManager.GetActiveScene();
            if (!string.IsNullOrEmpty(scene.path) && File.Exists(scene.path))
                return;
            if (
                !UnityEditor.SceneManagement.EditorSceneManager.SaveScene(
                    scene,
                    "Assets/UdonclValidationScene.unity"
                )
            )
                throw new InvalidOperationException("Could not save the Unity validation scene.");
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public MNIST Validation")]
        public static void PreparePublicMnistValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_MNIST_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
            {
                UnityEditor.PackageManager.PackageInfo package =
                    UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                        typeof(UdonclPackagedExampleImporter).Assembly
                    );
                if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                    return;
                artifact = Path.GetFullPath(
                    Path.Combine(
                        package.resolvedPath,
                        "..",
                        "..",
                        "..",
                        "build",
                        "udoncl",
                        "tests",
                        "cmake-package",
                        "onnx-mnist-consumer",
                        "udoncl",
                        "onnx-mnist",
                        "artifact"
                    )
                );
                if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                    return;
            }
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The MNIST validation artifact is missing.",
                    artifact
                );
            const string root = "Assets/udoncl-generated/generic_onnx_mnist";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException("MNIST validation imported to an unexpected path.");
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public Transformer Validation")]
        public static void PreparePublicTransformerValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TRANSFORMER_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
            {
                UnityEditor.PackageManager.PackageInfo package =
                    UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                        typeof(UdonclPackagedExampleImporter).Assembly
                    );
                if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                    return;
                artifact = Path.GetFullPath(
                    Path.Combine(
                        package.resolvedPath,
                        "..",
                        "..",
                        "..",
                        "build",
                        "udoncl",
                        "tests",
                        "cmake-package",
                        "onnx-transformer-consumer",
                        "udoncl",
                        "onnx-transformer-tiny",
                        "artifact"
                    )
                );
                if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                    return;
            }
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The Transformer validation artifact is missing.",
                    artifact
                );
            const string root = "Assets/udoncl-generated/generic_onnx_transformer_tiny";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "Transformer validation imported to an unexpected path."
                );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public Tokenizer Validation")]
        public static void PreparePublicTokenizerValidation()
        {
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                return;
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TOKENIZER_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                artifact = Path.GetFullPath(
                    Path.Combine(
                        package.resolvedPath,
                        "..",
                        "..",
                        "..",
                        "build",
                        "udoncl",
                        "tests",
                        "cmake-package",
                        "consumer",
                        "udoncl",
                        "tinyllama-tokenizer-unity-library",
                        "artifact"
                    )
                );
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama tokenizer validation artifact is missing.",
                    artifact
                );
            const string root = "Assets/udoncl-generated/tinyllama_tokenizer";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama tokenizer validation imported to an unexpected path."
                );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The program of a TinyLlama validation artifact: `baseName`, or
        // `baseName`_4k for the 4096-token artifact of the same API.
        private static string TinyLlamaProgram(string artifact, string baseName)
        {
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            string program =
                manifest != null && manifest.program != null ? manifest.program.name : null;
            if (program != baseName && program != baseName + "_4k")
                throw new InvalidDataException(
                    "TinyLlama validation artifact has an unexpected program: " + program
                );
            return program;
        }

        // Copies a TinyLlama lifecycle test written for `baseName` and points
        // it at the imported `program`.
        private static void CopyTinyLlamaTestTemplate(
            string template,
            string destination,
            string baseName,
            string program
        )
        {
            File.WriteAllText(
                destination,
                File.ReadAllText(template).Replace(baseName + "\"", program + "\"")
            );
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public TinyLlama Conversation Validation")]
        public static void PreparePublicTinyLlamaConversationValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TINYLLAMA_CONVERSATION_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_TINYLLAMA_CONVERSATION_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama conversation validation artifact is missing.",
                    artifact
                );
            string program = TinyLlamaProgram(artifact, "tinyllama_real_conversation");
            string root = "Assets/udoncl-generated/" + program;
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama conversation validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    ConversationControllerTemplate
                ),
                validationRoot + "/UdonclTinyLlamaConversationTestController.cs",
                true
            );
            CopyTinyLlamaTestTemplate(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    ConversationLifecycleTestTemplate
                ),
                editorRoot + "/PublicTinyLlamaConversationLifecycleTests.cs",
                "tinyllama_real_conversation",
                program
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.TinyLlama.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.TinyLlama.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public TinyLlama Chat Validation")]
        public static void PreparePublicTinyLlamaChatValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TINYLLAMA_CHAT_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_TINYLLAMA_CHAT_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama chat validation artifact is missing.",
                    artifact
                );
            string program = TinyLlamaProgram(artifact, "tinyllama_real_chat");
            string root = "Assets/udoncl-generated/" + program;
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama chat validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(package.resolvedPath, "Editor", "Examples", ChatControllerTemplate),
                validationRoot + "/UdonclTinyLlamaChatTestController.cs",
                true
            );
            CopyTinyLlamaTestTemplate(
                Path.Combine(package.resolvedPath, "Editor", "Examples", ChatLifecycleTestTemplate),
                editorRoot + "/PublicTinyLlamaChatLifecycleTests.cs",
                "tinyllama_real_chat",
                program
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    MultiTurnChatControllerTemplate
                ),
                validationRoot + "/UdonclTinyLlamaMultiTurnChatTestController.cs",
                true
            );
            CopyTinyLlamaTestTemplate(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    MultiTurnChatLifecycleTestTemplate
                ),
                editorRoot + "/PublicTinyLlamaMultiTurnChatLifecycleTests.cs",
                "tinyllama_real_chat",
                program
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.TinyLlama.Chat.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.TinyLlama.Chat.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The artifact of tests/infrastructure/fixtures/tinyllama-chat, program tinyllama_chat.
        [MenuItem("Tools/udoncl/Internal/Prepare Public TinyLlama Minimal Chat Validation")]
        public static void PreparePublicTinyLlamaMinimalChatValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TINYLLAMA_MINIMAL_CHAT_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_TINYLLAMA_MINIMAL_CHAT_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama chat example artifact is missing.",
                    artifact
                );
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            if (
                manifest == null
                || manifest.program == null
                || manifest.program.name != "tinyllama_chat"
            )
                throw new InvalidDataException(
                    "The TinyLlama chat example artifact has an unexpected program."
                );
            const string root = "Assets/udoncl-generated/tinyllama_chat";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama chat example validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    MinimalChatControllerTemplate
                ),
                validationRoot + "/UdonclTinyLlamaMinimalChatTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    MinimalChatLifecycleTestTemplate
                ),
                editorRoot + "/PublicTinyLlamaMinimalChatLifecycleTests.cs",
                true
            );
            // The TinyLlama Chat Package Sample compiles against the binding
            // generated for this artifact.
            CopyPackageSamples(package.resolvedPath, TinyLlamaChatSample, validationRoot);
            File.WriteAllText(
                editorRoot + "/Udoncl.TinyLlama.MinimalChat.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.TinyLlama.MinimalChat.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The artifact of examples/lfm2-chat, program lfm2_chat.
        [MenuItem("Tools/udoncl/Internal/Prepare Public LFM2 Chat Validation")]
        public static void PreparePublicLfm2ChatValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_LFM2_CHAT_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_LFM2_CHAT_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The LFM2 chat example artifact is missing.",
                    artifact
                );
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            if (
                manifest == null
                || manifest.program == null
                || manifest.program.name != "lfm2_chat"
            )
                throw new InvalidDataException(
                    "The LFM2 chat example artifact has an unexpected program."
                );
            const string root = "Assets/udoncl-generated/lfm2_chat";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "LFM2 chat example validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    Lfm2ChatControllerTemplate
                ),
                validationRoot + "/UdonclLfm2ChatTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    Lfm2ChatLifecycleTestTemplate
                ),
                editorRoot + "/PublicLfm2ChatLifecycleTests.cs",
                true
            );
            // The LFM2 Chat Package Sample compiles against the binding
            // generated for this artifact.
            CopyPackageSamples(package.resolvedPath, Lfm2ChatSample, validationRoot);
            File.WriteAllText(
                editorRoot + "/Udoncl.Lfm2.Chat.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.Lfm2.Chat.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The artifact of examples/sd, program sd_vae.
        [MenuItem("Tools/udoncl/Internal/Prepare Public SD VAE Validation")]
        public static void PreparePublicSdVaeValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_SD_VAE_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_SD_VAE_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The SD VAE example artifact is missing.",
                    artifact
                );
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            if (manifest == null || manifest.program == null || manifest.program.name != "sd_vae")
                throw new InvalidDataException(
                    "The SD VAE example artifact has an unexpected program."
                );
            const string root = "Assets/udoncl-generated/sd_vae";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "SD VAE example validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(package.resolvedPath, "Editor", "Examples", SdVaeControllerTemplate),
                validationRoot + "/UdonclSdVaeTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    SdVaeLifecycleTestTemplate
                ),
                editorRoot + "/PublicSdVaeLifecycleTests.cs",
                true
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.SdVae.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.SdVae.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The artifact of examples/sd, program sd_unet (the UNet step).
        [MenuItem("Tools/udoncl/Internal/Prepare Public SD UNet Validation")]
        public static void PreparePublicSdUnetValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_SD_UNET_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_SD_UNET_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The SD UNet example artifact is missing.",
                    artifact
                );
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            if (manifest == null || manifest.program == null || manifest.program.name != "sd_unet")
                throw new InvalidDataException(
                    "The SD UNet example artifact has an unexpected program."
                );
            const string root = "Assets/udoncl-generated/sd_unet";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "SD UNet example validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(package.resolvedPath, "Editor", "Examples", SdUnetControllerTemplate),
                validationRoot + "/UdonclSdUnetTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    SdUnetLifecycleTestTemplate
                ),
                editorRoot + "/PublicSdUnetLifecycleTests.cs",
                true
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.SdUnet.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.SdUnet.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // The artifact of examples/sd, program sd_text_encoder (the text encoder).
        [MenuItem("Tools/udoncl/Internal/Prepare Public SD Text Encoder Validation")]
        public static void PreparePublicSdTextEncoderValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_SD_TEXT_ENCODER_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_SD_TEXT_ENCODER_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The SD text encoder example artifact is missing.",
                    artifact
                );
            UdonclManifest manifest = JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(Path.Combine(artifact, "manifest.json"))
            );
            if (
                manifest == null
                || manifest.program == null
                || manifest.program.name != "sd_text_encoder"
            )
                throw new InvalidDataException(
                    "The SD text encoder example artifact has an unexpected program."
                );
            const string root = "Assets/udoncl-generated/sd_text_encoder";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "SD text encoder example validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    SdTextEncoderControllerTemplate
                ),
                validationRoot + "/UdonclSdTextEncoderTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    SdTextEncoderLifecycleTestTemplate
                ),
                editorRoot + "/PublicSdTextEncoderLifecycleTests.cs",
                true
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.SdTextEncoder.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.SdTextEncoder.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public TinyLlama Prefill Validation")]
        public static void PreparePublicTinyLlamaPrefillValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TINYLLAMA_PREFILL_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_TINYLLAMA_PREFILL_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama prefill validation artifact is missing.",
                    artifact
                );
            const string root = "Assets/udoncl-generated/tinyllama_real_prefill";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama prefill validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(package.resolvedPath, "Editor", "Examples", PrefillControllerTemplate),
                validationRoot + "/UdonclTinyLlamaPrefillTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    PrefillLifecycleTestTemplate
                ),
                editorRoot + "/PublicTinyLlamaPrefillLifecycleTests.cs",
                true
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.TinyLlama.Prefill.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.TinyLlama.Prefill.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public TinyLlama M1 Step Validation")]
        public static void PreparePublicTinyLlamaStepValidation()
        {
            string artifact = Environment.GetEnvironmentVariable(
                "UDONCL_PUBLIC_TINYLLAMA_STEP_UNITY_BUNDLE"
            );
            if (string.IsNullOrWhiteSpace(artifact))
                throw new InvalidOperationException(
                    "UDONCL_PUBLIC_TINYLLAMA_STEP_UNITY_BUNDLE is required."
                );
            artifact = Path.GetFullPath(artifact);
            if (!File.Exists(Path.Combine(artifact, "manifest.json")))
                throw new FileNotFoundException(
                    "The TinyLlama M=1 step validation artifact is missing.",
                    artifact
                );
            const string root = "Assets/udoncl-generated/tinyllama_real_m1_step";
            AssetDatabase.DeleteAsset(root);
            if (UdonclArtifactImporter.Import(artifact) != root)
                throw new InvalidDataException(
                    "TinyLlama M=1 step validation imported to an unexpected path."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            const string validationRoot = "Assets/UdonclSampleValidation";
            string editorRoot = validationRoot + "/Editor";
            Directory.CreateDirectory(editorRoot);
            File.Copy(
                Path.Combine(package.resolvedPath, "Editor", "Examples", StepControllerTemplate),
                validationRoot + "/UdonclTinyLlamaStepTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    StepValidationTestTemplate
                ),
                editorRoot + "/PublicTinyLlamaStepValidationTests.cs",
                true
            );
            File.WriteAllText(
                editorRoot + "/Udoncl.TinyLlama.Step.Focused.Tests.asmdef",
                "{\n"
                    + "  \"name\": \"Udoncl.TinyLlama.Step.Focused.Tests\",\n"
                    + "  \"references\": [\"Udoncl.Editor\", "
                    + "\"VRC.Udon\", \"VRC.Udon.Editor\", \"UdonSharp.Runtime\"],\n"
                    + "  \"includePlatforms\": [\"Editor\"],\n"
                    + "  \"overrideReferences\": true,\n"
                    + "  \"precompiledReferences\": [\"nunit.framework.dll\", "
                    + "\"VRC.Udon.Common.dll\"],\n"
                    + "  \"autoReferenced\": false,\n"
                    + "  \"optionalUnityReferences\": [\"TestAssemblies\"]\n"
                    + "}\n"
            );
            AssetDatabase.ImportAsset(
                validationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Package Sample Validation")]
        public static void PreparePackageSampleValidation()
        {
            if (!Application.isBatchMode)
                throw new InvalidOperationException(
                    "Package sample validation setup is batchmode-only."
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            // Samples use the bindings of imported artifacts, so they are
            // copied after Prepare Public MNIST Validation and Prepare
            // Packaged Example Validation imported MNIST and SAXPY.
            CopyPackageSamples(package.resolvedPath, null, SampleValidationRoot);
            // The TinyLlama chat example needs the real model. Without it, the
            // sample compiles against the public API of its binding.
            if (!AssetDatabase.IsValidFolder("Assets/udoncl-generated/tinyllama_chat"))
                File.Copy(
                    Path.Combine(
                        package.resolvedPath,
                        "Tests",
                        "Editor",
                        "Fixtures",
                        TinyLlamaChatBindingStub
                    ),
                    SampleValidationRoot + "/UdonclTinyllamaChatBinding.cs",
                    true
                );
            // So does the LFM2 chat example (examples/lfm2-chat).
            if (!AssetDatabase.IsValidFolder("Assets/udoncl-generated/lfm2_chat"))
                File.Copy(
                    Path.Combine(
                        package.resolvedPath,
                        "Tests",
                        "Editor",
                        "Fixtures",
                        Lfm2ChatBindingStub
                    ),
                    SampleValidationRoot + "/UdonclLfm2ChatBinding.cs",
                    true
                );
            AssetDatabase.ImportAsset(
                SampleValidationRoot,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        // Copies the U# scripts of one Package Sample, or of all of them when
        // sampleName is null, flat into destination.
        private static void CopyPackageSamples(
            string packageRoot,
            string sampleName,
            string destination
        )
        {
            string samples = Path.Combine(packageRoot, "Samples~");
            if (sampleName != null)
                samples = Path.Combine(samples, sampleName);
            string[] sources = Directory.GetFiles(samples, "*.cs", SearchOption.AllDirectories);
            if (sources.Length == 0)
                throw new InvalidDataException(
                    "The UdonCL package sample has no scripts: " + samples
                );
            Array.Sort(sources, StringComparer.Ordinal);
            Directory.CreateDirectory(destination);
            foreach (string source in sources)
            {
                string target = destination + "/" + Path.GetFileName(source);
                if (File.Exists(target))
                    throw new InvalidDataException(
                        "Duplicate UdonCL package sample script name: " + Path.GetFileName(source)
                    );
                File.Copy(source, target);
            }
        }

        [MenuItem("Tools/udoncl/Internal/Prepare Public MNIST Controller Validation")]
        public static void PreparePublicMnistControllerValidation()
        {
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            string source = Path.Combine(
                package.resolvedPath,
                "Editor",
                "Examples",
                MnistControllerTemplate
            );
            string destinationDirectory = "Assets/UdonclSampleValidation";
            string destination = destinationDirectory + "/UdonclGenericOnnxMnistTestController.cs";

            Directory.CreateDirectory(destinationDirectory);
            File.Copy(source, destination, true);
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    TransformerControllerTemplate
                ),
                destinationDirectory + "/UdonclGenericOnnxTransformerTinyTestController.cs",
                true
            );
            File.Copy(
                Path.Combine(
                    package.resolvedPath,
                    "Editor",
                    "Examples",
                    TokenizerControllerTemplate
                ),
                destinationDirectory + "/UdonclTinyLlamaTokenizerTestController.cs",
                true
            );
            AssetDatabase.ImportAsset(
                destinationDirectory,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation();
        }

        internal static string Extract(string archiveName)
        {
            if (
                archiveName != MnistArchive
                && archiveName != SaxpyArchive
                && archiveName != WaterMdArchive
            )
                throw new ArgumentException(
                    "Unknown packaged example archive.",
                    nameof(archiveName)
                );
            UnityEditor.PackageManager.PackageInfo package =
                UnityEditor.PackageManager.PackageInfo.FindForAssembly(
                    typeof(UdonclPackagedExampleImporter).Assembly
                );
            if (package == null || string.IsNullOrEmpty(package.resolvedPath))
                throw new InvalidOperationException(
                    "Could not resolve the installed UdonCL package."
                );
            string archivePath = Path.Combine(
                package.resolvedPath,
                "Editor",
                "Examples",
                archiveName
            );
            if (!File.Exists(archivePath))
                throw new FileNotFoundException(
                    "The packaged example artifact is missing. Install a published UdonCL "
                        + "package, or build the compiler and run the vpm-package CTest "
                        + "to generate a local Unity package with examples.",
                    archivePath
                );

            string destination = Path.Combine(
                Path.GetTempPath(),
                "udoncl-example-" + Guid.NewGuid().ToString("N")
            );
            Directory.CreateDirectory(destination);
            string destinationRoot = Path.GetFullPath(destination) + Path.DirectorySeparatorChar;
            StringComparison pathComparison =
                Path.DirectorySeparatorChar == '\\'
                    ? StringComparison.OrdinalIgnoreCase
                    : StringComparison.Ordinal;
            try
            {
                using (FileStream stream = File.OpenRead(archivePath))
                using (ZipArchive archive = new ZipArchive(stream, ZipArchiveMode.Read))
                {
                    long extractedBytes = 0;
                    foreach (ZipArchiveEntry entry in archive.Entries)
                    {
                        if (string.IsNullOrEmpty(entry.Name))
                            continue;
                        if (((entry.ExternalAttributes >> 16) & 0xF000) == 0xA000)
                            throw new InvalidDataException(
                                "Packaged example contains a symbolic link: " + entry.FullName
                            );
                        extractedBytes += entry.Length;
                        if (extractedBytes > 16 * 1024 * 1024)
                            throw new InvalidDataException(
                                "Packaged example is unexpectedly large."
                            );
                        string relative = entry.FullName.Replace('/', Path.DirectorySeparatorChar);
                        string output = Path.GetFullPath(Path.Combine(destination, relative));
                        if (!output.StartsWith(destinationRoot, pathComparison))
                            throw new InvalidDataException(
                                "Packaged example contains an unsafe archive path: "
                                    + entry.FullName
                            );
                        Directory.CreateDirectory(Path.GetDirectoryName(output));
                        using (Stream input = entry.Open())
                        using (FileStream file = File.Create(output))
                            input.CopyTo(file);
                    }
                }
                if (!File.Exists(Path.Combine(destination, "manifest.json")))
                    throw new InvalidDataException("Packaged example has no root manifest.json.");
                return destination;
            }
            catch
            {
                Directory.Delete(destination, true);
                throw;
            }
        }

        private static void Import(string archiveName)
        {
            string directory = null;
            try
            {
                directory = Extract(archiveName);
                string destination = UdonclImportMenu.ImportAndOfferScene(directory);
                if (!string.IsNullOrEmpty(destination))
                    InstallUsageExample(destination);
            }
            catch (Exception exception)
            {
                UnityEngine.Debug.LogException(exception);
                EditorUtility.DisplayDialog(
                    "udoncl Example Import Failed",
                    exception.Message,
                    "OK"
                );
            }
            finally
            {
                if (!string.IsNullOrEmpty(directory) && Directory.Exists(directory))
                    Directory.Delete(directory, true);
            }
        }

        internal static string InstallUsageExample(string destination)
        {
            string manifestPath = destination + "/manifest.json";
            UdonclManifest manifest = UnityEngine.JsonUtility.FromJson<UdonclManifest>(
                File.ReadAllText(manifestPath)
            );
            PackagedExampleUsage usage = PackagedExampleUsageGenerator.ForProgram(
                manifest?.program?.name
            );
            if (usage == null)
                return null;

            string examplesRoot = destination + "/Examples";
            if (!AssetDatabase.IsValidFolder(examplesRoot))
                AssetDatabase.CreateFolder(destination, "Examples");
            string sourcePath = examplesRoot + "/" + usage.ClassName + ".cs";
            File.WriteAllText(sourcePath, usage.Source, new UTF8Encoding(false));
            AssetDatabase.ImportAsset(
                sourcePath,
                ImportAssetOptions.ForceSynchronousImport | ImportAssetOptions.ForceUpdate
            );
            GeneratedBindingFinalizer.Schedule();
            return sourcePath;
        }

        private static void PrepareValidationExample(
            string archiveName,
            string programName,
            bool requireUsageExample = true
        )
        {
            string expected = "Assets/udoncl-generated/" + programName;
            if (AssetDatabase.IsValidFolder(expected))
                throw new InvalidOperationException(
                    "Packaged example validation requires a fresh path: " + expected
                );

            string directory = Extract(archiveName);
            try
            {
                string destination = UdonclArtifactImporter.Import(directory);
                if (destination != expected)
                    throw new InvalidOperationException(
                        "Packaged example imported to an unexpected path: " + destination
                    );
                if (requireUsageExample && string.IsNullOrEmpty(InstallUsageExample(destination)))
                    throw new InvalidOperationException(
                        "Packaged example did not generate its U# controller: " + programName
                    );
            }
            finally
            {
                if (Directory.Exists(directory))
                    Directory.Delete(directory, true);
            }
        }
    }
}
