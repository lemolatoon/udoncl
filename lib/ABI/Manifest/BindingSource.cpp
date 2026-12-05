#include "VRC/ABI/Manifest/BindingSource.h"
#include "VRC/ABI/AsyncDeviceWork.h"
#include "VRC/ABI/Manifest/UdonSharpABI.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <optional>
#include <set>

using namespace llvm;

namespace vrc {
namespace {

Error invalid(const Twine &message) {
  return createStringError(inconvertibleErrorCode(), message);
}

bool isNamespace(StringRef value) {
  if (value.empty())
    return false;
  SmallVector<StringRef> components;
  value.split(components, '.');
  return !components.empty() &&
         llvm::all_of(components, [](StringRef component) {
           return isUdonSharpIdentifier(component);
         });
}

Expected<StringRef> csharpType(StringRef kind) {
  if (kind == "i32")
    return StringRef("int");
  if (kind == "f32")
    return StringRef("float");
  if (kind == "i32_array")
    return StringRef("int[]");
  if (kind == "f32_array")
    return StringRef("float[]");
  if (kind == "string")
    return StringRef("string");
  return invalid(Twine("unsupported U# export kind: ") + kind);
}

std::string escapeString(StringRef value) {
  std::string result;
  raw_string_ostream output(result);
  printEscapedString(value, output);
  return result;
}

struct AsyncCommands {
  std::string pendingObject;
  std::string pendingYield;
  std::string completionObject;
  std::string completionStatus;
  std::string completionEvent;
  std::string commandKind;
  std::string commandBuffer;
  std::string commandOffset;
  std::string commandSize;
  std::string commandPointer;
  std::string rawHeap;
  int64_t uploadKind = 0;
  int64_t readbackKind = 0;
  /// Wall-clock time and number of continuations one frame may resume in
  /// the same Udon event. Zero resumes one continuation per frame.
  int64_t frameBudgetMicroseconds = 0;
  int64_t frameContinuationLimit = 0;
  bool usesExternalFrameBudget = false;
  int64_t issuedCopyWordCost = 0;
};

struct AsyncEntryArgument {
  std::string type;
  std::string slot;
  std::string field;

  bool holdsReference() const {
    return type == "string" || StringRef(type).ends_with("[]");
  }
};

struct AsyncExportBinding {
  int64_t id = 0;
  std::string publicName;
  std::string statusSlot;
  std::optional<std::string> resultType;
  std::optional<std::string> resultSlot;
  std::string entryEvent;
  SmallVector<AsyncEntryArgument, 1> entryArguments;
};

struct PublicBufferBinding {
  /// Position of the buffer in the manifest's Device buffer list, which is
  /// its index in the binding's `deviceBuffers` array.
  size_t index = 0;
  int64_t words = 0;
  int64_t elements = 0;
  std::string suffix;
  std::string elementType;
  std::string access;
  /// What the buffer holds, as XML documentation text.
  std::string origin;
  /// The manifest name and the shape and format of the buffer's
  /// RenderTexture.
  std::string name;
  int64_t width = 0;
  int64_t height = 0;
  std::string texelFormat;
};

/// `value` as XML documentation text: markup characters are escaped and
/// control characters replaced.
std::string xmlDocumentationText(StringRef value) {
  std::string result;
  for (char character : value) {
    if (character == '&')
      result += "&amp;";
    else if (character == '<')
      result += "&lt;";
    else if (character == '>')
      result += "&gt;";
    else if (static_cast<unsigned char>(character) < 0x20)
      result += '?';
    else
      result.push_back(character);
  }
  return result;
}

/// `value` as a C# regular string literal, quotes included.
std::string csharpStringLiteral(StringRef value) {
  std::string result = "\"";
  for (unsigned char character : value.bytes()) {
    if (character == '"' || character == '\\') {
      result.push_back('\\');
      result.push_back(character);
    } else if (character < 0x20 || character == 0x7f) {
      result += "\\u00";
      result.push_back(llvm::hexdigit(character >> 4));
      result.push_back(llvm::hexdigit(character & 15));
    } else
      result.push_back(character);
  }
  return result + "\"";
}

/// The editor-only Inspector of a binding class: the Host summary, the
/// public buffer table and the "Select Host program" button. It reads the
/// binding's `program` and `deviceBuffers` fields and never draws its
/// serialized arrays, which hold every static tensor and Device buffer.
void emitBindingInspector(raw_ostream &output, StringRef className,
                          size_t synchronousExports, size_t asyncExports,
                          size_t deviceBuffers,
                          ArrayRef<PublicBufferBinding> publicBuffers,
                          bool usesExternalFrameBudget) {
  auto table = [&](StringRef type, StringRef name, auto element) {
    output << "        private static readonly " << type << "[] " << name
           << " = {";
    for (auto [position, buffer] : llvm::enumerate(publicBuffers))
      output << (position ? ", " : " ") << element(buffer);
    output << " };\n";
  };
  output << "\n#if !COMPILER_UDONSHARP && UNITY_EDITOR\n"
            "    /// <summary>\n"
            "    /// Inspector of <see cref=\""
         << className
         << "\"/>: its Host program and public Device\n"
            "    /// buffers, without the binding's serialized arrays.\n"
            "    /// </summary>\n"
            "    [UnityEditor.CustomEditor(typeof("
         << className
         << "))]\n"
            "    internal sealed class "
         << className
         << "Editor : UnityEditor.Editor\n"
            "    {\n"
            "        private const int SynchronousExports = "
         << synchronousExports
         << ";\n"
            "        private const int AsynchronousExports = "
         << asyncExports
         << ";\n"
            "        private const int DeviceBuffers = "
         << deviceBuffers << ";\n";
  table("string", "PublicBufferNames", [](const PublicBufferBinding &buffer) {
    return csharpStringLiteral(buffer.name);
  });
  table("string", "PublicBufferElementTypes",
        [](const PublicBufferBinding &buffer) {
          return csharpStringLiteral(buffer.elementType);
        });
  table("int", "PublicBufferElementCounts",
        [](const PublicBufferBinding &buffer) {
          return std::to_string(buffer.elements);
        });
  table("string", "PublicBufferAccess", [](const PublicBufferBinding &buffer) {
    return csharpStringLiteral(buffer.access);
  });
  table("string", "PublicBufferTexelFormats",
        [](const PublicBufferBinding &buffer) {
          return csharpStringLiteral(buffer.texelFormat);
        });
  table("int", "PublicBufferIndices", [](const PublicBufferBinding &buffer) {
    return std::to_string(buffer.index);
  });
  output << R"cs(
        public override void OnInspectorGUI()
        {
            if (UdonSharpEditor.UdonSharpGUI.DrawDefaultUdonSharpBehaviourHeader(target))
                return;
            serializedObject.Update();
            DrawHost();
)cs";
  if (usesExternalFrameBudget)
    output
        << R"cs(            UnityEditor.SerializedProperty provider = serializedObject.FindProperty("asyncBudgetProvider");
            UnityEditor.EditorGUILayout.PropertyField(provider);
            if (provider.objectReferenceValue == null)
                UnityEditor.EditorGUILayout.HelpBox("Assign an async budget provider to run asynchronous exports.", UnityEditor.MessageType.Warning);
            if (serializedObject.ApplyModifiedProperties())
                UdonSharpEditor.UdonSharpEditorUtility.CopyProxyToUdon((UdonSharpBehaviour)target);
)cs";
  output << R"cs(            UnityEditor.EditorGUILayout.Space();
            DrawPublicBuffers();
        }

        private void DrawHost()
        {
            UnityEditor.EditorGUILayout.LabelField("UdonCL Host", UnityEditor.EditorStyles.boldLabel);
            UnityEditor.SerializedProperty programProperty = serializedObject.FindProperty("program");
            VRC.Udon.UdonBehaviour host = programProperty == null ? null : programProperty.objectReferenceValue as VRC.Udon.UdonBehaviour;
            using (new UnityEditor.EditorGUI.DisabledScope(true))
            {
                UnityEditor.EditorGUILayout.ObjectField("Host behaviour", host, typeof(VRC.Udon.UdonBehaviour), true);
                UnityEditor.EditorGUILayout.ObjectField("Program source", host == null ? null : host.programSource, typeof(VRC.Udon.AbstractUdonProgramSource), false);
            }
            UnityEditor.EditorGUILayout.LabelField("Exports", SynchronousExports + " synchronous, " + AsynchronousExports + " asynchronous");
            UnityEditor.EditorGUILayout.LabelField("Device buffers", DeviceBuffers + " (" + PublicBufferNames.Length + " public)");
            if (host == null)
            {
                UnityEditor.EditorGUILayout.HelpBox("No Host program is bound.", UnityEditor.MessageType.Warning);
                return;
            }
            UnityEditor.EditorGUILayout.LabelField("Serialized program", (host.ProgramSize / 1024).ToString("N0") + " KiB compressed");
            // The Host's own Inspector shows its program summary.
            if (UnityEngine.GUILayout.Button("Select Host program"))
            {
                UnityEditor.Selection.activeObject = host.gameObject;
                UnityEditor.EditorGUIUtility.PingObject(host.gameObject);
            }
        }

        private void DrawPublicBuffers()
        {
            UnityEditor.EditorGUILayout.LabelField("Public Device buffers", UnityEditor.EditorStyles.boldLabel);
            if (PublicBufferNames.Length == 0)
            {
                UnityEditor.EditorGUILayout.LabelField("None.");
                return;
            }
            UnityEditor.EditorGUILayout.HelpBox("Each texture holds word-packed texels, not an image. Its contents are valid only while no command is in flight. Call EnsureDeviceBuffersCreated before reading it, and write it only through the binding: other writes race with the Host.", UnityEditor.MessageType.Info);
            UnityEditor.SerializedProperty textures = serializedObject.FindProperty("deviceBuffers");
            using (new UnityEditor.EditorGUILayout.HorizontalScope())
            {
                Header("Name");
                Header("Type");
                Header("Elements");
                Header("Access");
                Header("Texel format");
                Header("Texture");
            }
            for (int row = 0; row < PublicBufferNames.Length; ++row)
            {
                int index = PublicBufferIndices[row];
                UnityEngine.RenderTexture texture = textures != null && index < textures.arraySize ? textures.GetArrayElementAtIndex(index).objectReferenceValue as UnityEngine.RenderTexture : null;
                using (new UnityEditor.EditorGUILayout.HorizontalScope())
                {
                    Cell(PublicBufferNames[row]);
                    Cell(PublicBufferElementTypes[row]);
                    Cell(PublicBufferElementCounts[row].ToString("N0"));
                    Cell(PublicBufferAccess[row]);
                    Cell(PublicBufferTexelFormats[row]);
                    // A click pings the texture; the field ignores a change.
                    UnityEditor.EditorGUILayout.ObjectField(texture, typeof(UnityEngine.RenderTexture), false, UnityEngine.GUILayout.MinWidth(64));
                }
            }
        }

        private static void Header(string text)
        {
            UnityEditor.EditorGUILayout.LabelField(text, UnityEditor.EditorStyles.miniBoldLabel, UnityEngine.GUILayout.MinWidth(48));
        }

        private static void Cell(string text)
        {
            UnityEditor.EditorGUILayout.LabelField(text, UnityEngine.GUILayout.MinWidth(48));
        }
    }
#endif
)cs";
}

std::string publicIoName(StringRef name, unsigned index) {
  std::string result;
  bool capitalize = true;
  for (unsigned char character : name.bytes()) {
    bool lower = character >= 'a' && character <= 'z';
    bool upper = character >= 'A' && character <= 'Z';
    bool digit = character >= '0' && character <= '9';
    if (!lower && !upper && !digit) {
      capitalize = true;
      continue;
    }
    if (result.empty() && digit)
      result += "Value";
    result.push_back(capitalize && lower ? character - 'a' + 'A' : character);
    capitalize = false;
  }
  if (result.empty())
    result = "Value" + std::to_string(index);
  return result;
}

Expected<AsyncCommands> parseAsyncCommands(const json::Object &manifest) {
  const json::Object *program = manifest.getObject("program");
  const json::Object *commands =
      program ? program->getObject("async_commands") : nullptr;
  if (!commands)
    return invalid("async binding requires program.async_commands");
  auto pendingObject = commands->getString("pending_object_slot");
  auto pendingYield = commands->getString("pending_yield_slot");
  auto completionObject = commands->getString("completion_object_slot");
  auto completionStatus = commands->getString("completion_status_slot");
  auto completionEvent = commands->getString("completion_event");
  auto commandKind = commands->getString("command_kind_slot");
  auto commandBuffer = commands->getString("command_buffer_slot");
  auto commandOffset = commands->getString("command_offset_slot");
  auto commandSize = commands->getString("command_size_slot");
  auto commandPointer = commands->getString("command_pointer_slot");
  auto rawHeap = commands->getString("raw_heap_slot");
  auto uploadKind = commands->getInteger("upload_kind");
  auto readbackKind = commands->getInteger("readback_kind");
  if (!pendingObject || !pendingYield || !completionObject ||
      !completionStatus || !completionEvent || !commandKind || !commandBuffer ||
      !commandOffset || !commandSize || !commandPointer || !rawHeap ||
      !uploadKind || !readbackKind || *uploadKind <= 0 || *readbackKind <= 0 ||
      *uploadKind == *readbackKind)
    return invalid("async binding command ABI is incomplete");
  // A manifest without a frame budget keeps one continuation per frame.
  int64_t frameBudget =
      commands->getInteger("frame_budget_microseconds").value_or(0);
  int64_t frameContinuations =
      commands->getInteger("frame_continuation_limit").value_or(0);
  if (frameBudget < 0 || frameBudget > 1000000 || frameContinuations < 0 ||
      frameContinuations > 1000000)
    return invalid("async binding frame budget is out of range");
  auto budgetMode = commands->getString("frame_budget_mode");
  if (commands->get("frame_budget_mode") && budgetMode != "local" &&
      budgetMode != "extern")
    return invalid("async binding frame budget mode must be local or extern");
  auto issuedSlot = commands->getString("issued_device_work_slot");
  auto copyWordCost = commands->getInteger("issued_device_work_copy_word_cost");
  if ((commands->get("issued_device_work_slot") ||
       commands->get("issued_device_work_copy_word_cost")) &&
      (budgetMode != "extern" || issuedSlot != kIssuedDeviceWorkSlot ||
       !copyWordCost || *copyWordCost <= 0))
    return invalid("async binding issued Device work ABI is invalid");
  return AsyncCommands{pendingObject->str(),    pendingYield->str(),
                       completionObject->str(), completionStatus->str(),
                       completionEvent->str(),  commandKind->str(),
                       commandBuffer->str(),    commandOffset->str(),
                       commandSize->str(),      commandPointer->str(),
                       rawHeap->str(),          *uploadKind,
                       *readbackKind,           frameBudget,
                       frameContinuations,      budgetMode == "extern",
                       copyWordCost.value_or(0)};
}

/// Adapts the generated transfers to Device buffers of four words per RGBA32
/// float texel (bits, not values). Host words still travel as one word per
/// RGBA8 texel: an upload stages them in an RGBA8 texture four times as wide as
/// the buffer, which the transfer material's pass 0 packs into word texels;
/// a partial upload keeps the destination's other words from a snapshot in
/// `transferScratch` (pass 1, mode 0); a readback reads an RGBA8 copy made
/// by pass 2.
Expected<std::string> adaptWordTexelTransfers(std::string source) {
  struct Replacement {
    StringRef from, to;
    bool all;
  };
  const Replacement replacements[] = {
      {"        private Texture2D[] uploadTextures;\n",
       "        private Texture2D[] uploadTextures;\n"
       "        [SerializeField] private RenderTexture transferScratch;\n"
       "        private RenderTexture[] readbackStaging;\n"
       "\n"
       "        // An RGBA8 copy of a word-texel Device buffer, one word per "
       "texel.\n"
       "        private RenderTexture ReadbackSource(int index)\n"
       "        {\n"
       "            RenderTexture source = deviceBuffers[index];\n"
       "            if (readbackStaging == null)\n"
       "                readbackStaging = new "
       "RenderTexture[deviceBuffers.Length];\n"
       "            RenderTexture staging = readbackStaging[index];\n"
       "            if (staging == null)\n"
       "            {\n"
       "                staging = VRCRenderTexture.GetTemporary(source.width * "
       "4, source.height, 0, RenderTextureFormat.ARGB32, "
       "RenderTextureReadWrite.Linear, 1, RenderTextureMemoryless.None, "
       "VRTextureUsage.None, false);\n"
       "                readbackStaging[index] = staging;\n"
       "            }\n"
       "            VRCGraphics.Blit(source, staging, bufferCopyMaterial, 2);\n"
       "            return staging;\n"
       "        }\n",
       false},
      {"new Texture2D(destination.width, destination.height, "
       "TextureFormat.RGBA32, false, true)",
       "new Texture2D(destination.width * 4, destination.height, "
       "TextureFormat.RGBA32, false, true)",
       true},
      {"            VRCGraphics.Blit(staging, deviceBuffers[index], "
       "bufferCopyMaterial);\n",
       "            VRCGraphics.Blit(staging, deviceBuffers[index], "
       "bufferCopyMaterial, 0);\n",
       false},
      {"            bufferCopyMaterial.SetInteger(\"_VRC_TransferMode\", 1);\n",
       "            if (transferScratch == null)\n"
       "                return StatusNotInitialized;\n"
       "            VRCGraphics.Blit(destination, transferScratch, "
       "bufferCopyMaterial, 1);\n"
       "            bufferCopyMaterial.SetTexture(\"_VRC_TransferPrevious\", "
       "transferScratch);\n"
       "            bufferCopyMaterial.SetInteger(\"_VRC_TransferMode\", 1);\n",
       false},
      {"            VRCGraphics.Blit(staging, destination, "
       "bufferCopyMaterial);\n",
       "            VRCGraphics.Blit(staging, destination, bufferCopyMaterial, "
       "0);\n"
       "            bufferCopyMaterial.SetTexture(\"_VRC_TransferPrevious\", "
       "null);\n",
       false},
      {"Color32[deviceBuffers[index].width * deviceBuffers[index].height]",
       "Color32[deviceBuffers[index].width * 4 * deviceBuffers[index].height]",
       true},
      {"VRCAsyncGPUReadback.Request(deviceBuffers[index], 0, "
       "TextureFormat.RGBA32, this);",
       "VRCAsyncGPUReadback.Request(ReadbackSource(index), 0, "
       "TextureFormat.RGBA32, this);",
       true},
      {"Color32[texture.width * texture.height]",
       "Color32[texture.width * 4 * texture.height]", true},
      {"Color32[source.width * source.height]",
       "Color32[source.width * 4 * source.height]", true},
  };
  for (const Replacement &replacement : replacements) {
    size_t position = source.find(replacement.from.str());
    if (position == std::string::npos) {
      // Pieces of optional features (public buffers, async commands).
      if (replacement.all)
        continue;
      if (replacement.from.contains("uploadTextures"))
        return invalid("word-texel binding requires Device buffers");
      continue;
    }
    while (position != std::string::npos) {
      source.replace(position, replacement.from.size(), replacement.to.str());
      if (!replacement.all)
        break;
      position =
          source.find(replacement.from.str(), position + replacement.to.size());
    }
  }
  return source;
}

} // namespace

Expected<std::string> buildUdonSharpBindingSource(const json::Object &manifest,
                                                  StringRef namespaceName,
                                                  StringRef className) {
  if (!isNamespace(namespaceName))
    return invalid("binding namespace is not a dotted C# identifier");
  if (!isUdonSharpIdentifier(className))
    return invalid("binding class name is not a C# identifier");
  auto physicalABI = manifest.getString("physical_export_abi");
  auto *exports = manifest.getArray("exports");
  if (!physicalABI || *physicalABI != "udonsharp-worlds-sdk-3.10.5" ||
      !exports || exports->empty())
    return invalid("binding source requires the supported physical export ABI");

  const json::Object *program = manifest.getObject("program");
  auto texelFormat =
      program ? program->getString("texel_format") : std::nullopt;
  const json::Array *tensors = manifest.getArray("static_tensors");
  auto isExternalTensor = [](const json::Value &value) {
    const auto *entry = value.getAsObject();
    return entry && entry->getString("storage") == "external";
  };
  bool hasExternalTensors = tensors && llvm::any_of(*tensors, isExternalTensor);
  auto staticTensorSlot =
      program ? program->getString("static_tensor_table_slot") : std::nullopt;
  SmallVector<int64_t> staticTensorWidths, staticTensorHeights,
      externalTensorIds;
  if (hasExternalTensors) {
    if (!staticTensorSlot || staticTensorSlot->empty())
      return invalid("external static tensors require the Host table slot");
    staticTensorWidths.resize(tensors->size());
    staticTensorHeights.resize(tensors->size());
    StringRef expectedFormat =
        texelFormat == "rgba32_float" ? "rgba32_float" : "rgba32";
    for (const json::Value &value : *tensors) {
      const auto *entry = value.getAsObject();
      auto id = entry ? entry->getInteger("id") : std::nullopt;
      const auto *texture = entry ? entry->getObject("texture") : nullptr;
      auto width = texture ? texture->getInteger("width") : std::nullopt;
      auto height = texture ? texture->getInteger("height") : std::nullopt;
      if (!id || *id < 0 || static_cast<uint64_t>(*id) >= tensors->size() ||
          staticTensorWidths[*id] != 0 || !width || *width <= 0 ||
          *width > 8192 || !height || *height <= 0 || *height > 8192 ||
          texture->getString("format") != expectedFormat)
        return invalid(
            "external static tensor binding has invalid table metadata");
      staticTensorWidths[*id] = *width;
      staticTensorHeights[*id] = *height;
      if (isExternalTensor(value))
        externalTensorIds.push_back(*id);
    }
    llvm::sort(externalTensorIds);
  }

  bool hasAsync = llvm::any_of(*exports, [](const json::Value &value) {
    const auto *entry = value.getAsObject();
    auto async = entry ? entry->getBoolean("async") : std::nullopt;
    return async && *async;
  });
  std::optional<AsyncCommands> asyncCommands;
  if (hasAsync) {
    auto parsed = parseAsyncCommands(manifest);
    if (!parsed)
      return parsed.takeError();
    asyncCommands = std::move(*parsed);
  }
  const bool usesExternalFrameBudget =
      hasAsync && asyncCommands->usesExternalFrameBudget;
  const bool accountsIssuedDeviceWork =
      hasAsync && asyncCommands->issuedCopyWordCost != 0;
  const bool wordTexels = texelFormat == "rgba32_float";
  const json::Object *device = manifest.getObject("device");
  const json::Array *buffers = device ? device->getArray("buffers") : nullptr;
  bool hasBuffers = buffers && !buffers->empty();
  if (hasAsync && !hasBuffers)
    return invalid("async binding requires at least one Device buffer");
  SmallVector<PublicBufferBinding> publicBuffers;
  // The element types U# writes and reads; each gets one private transfer
  // helper that the named methods call.
  std::set<std::string> writtenTypes;
  std::set<std::string> readTypes;
  if (buffers)
    for (auto indexed : llvm::enumerate(*buffers)) {
      const json::Value &value = indexed.value();
      const json::Object *buffer = value.getAsObject();
      auto id = buffer ? buffer->getInteger("id") : std::nullopt;
      auto bytes = buffer ? buffer->getInteger("logical_bytes") : std::nullopt;
      if (!id || !bytes || *id <= 0 || *bytes < 0 || (*bytes & 3) != 0)
        return invalid("binding manifest contains an invalid Device buffer");
      auto elementType = buffer->getString("element_type");
      auto access = buffer->getString("public_access");
      if (elementType.has_value() != access.has_value())
        return invalid(
            "Device buffer public type/access must be specified together");
      if (!elementType)
        continue;
      auto name = buffer->getString("name");
      auto width = buffer->getInteger("width");
      auto height = buffer->getInteger("height");
      auto texelFormat = buffer->getString("format");
      int64_t elementBytes = *elementType == "int64" ? 8 : 4;
      if (!name ||
          (*elementType != "float32" && *elementType != "int32" &&
           *elementType != "int64") ||
          (*bytes % elementBytes) != 0 ||
          (*access != "input" && *access != "output" && *access != "inout"))
        return invalid("Device buffer has an unsupported public transfer ABI");
      // The texture accessor states the shape and format of the buffer's
      // RenderTexture.
      if (!width || !height || *width <= 0 || *height <= 0 ||
          *width > INT32_MAX || *height > INT32_MAX || !texelFormat ||
          (*texelFormat != "rgba8_unorm" && *texelFormat != "rgba32_float"))
        return invalid("public Device buffer has an unsupported texture");
      // The optional source says what the buffer holds; it is not part of
      // the public ABI fingerprint.
      std::string origin =
          "the public Device buffer <c>" + xmlDocumentationText(*name) + "</c>";
      if (const json::Value *sourceValue = buffer->get("source")) {
        const json::Object *source = sourceValue->getAsObject();
        auto kind = source ? source->getString("kind") : std::nullopt;
        auto symbol = source ? source->getString("symbol") : std::nullopt;
        const json::Array *boundTensors =
            source ? source->getArray("onnx_tensors") : nullptr;
        if (kind && *kind == "host_variable" && symbol) {
          origin = "the Host variable <c>" + xmlDocumentationText(*symbol) +
                   "</c> (UDONCL_PUBLIC)";
          // The ONNX tensors a session binds it to: one, or the input and
          // the result of an in-place Concat.
          if (boundTensors && !boundTensors->empty()) {
            origin += boundTensors->size() == 1
                          ? ", bound to the ONNX tensor "
                          : ", bound to the ONNX tensors ";
            for (auto [position, value] : llvm::enumerate(*boundTensors)) {
              auto tensor = value.getAsString();
              if (!tensor)
                return invalid("Device buffer has an invalid source");
              if (position)
                origin += position + 1 == boundTensors->size() ? " and " : ", ";
              origin += "<c>" + xmlDocumentationText(*tensor) + "</c>";
            }
          }
        } else
          return invalid("Device buffer has an invalid source");
      }
      publicBuffers.push_back(
          {indexed.index(), *bytes / 4, *bytes / elementBytes,
           publicIoName(*name, indexed.index()), elementType->str(),
           access->str(), std::move(origin), name->str(), *width, *height,
           texelFormat->str()});
      if (*access != "output")
        writtenTypes.insert(elementType->str());
      if (*access != "input")
        readTypes.insert(elementType->str());
    }
  bool hasPublicInput = !writtenTypes.empty();
  bool hasPublicOutput = !readTypes.empty();
  bool hasPublicBuffers = !publicBuffers.empty();

  std::string source;
  raw_string_ostream output(source);
  auto fingerprint = manifest.getString("public_abi_fingerprint");
  if (!fingerprint)
    return invalid("binding source requires a public ABI fingerprint");
  output
      << "// <auto-generated />\n"
      << "// udoncl-public-abi: " << *fingerprint << "\n"
      << "// udoncl-binding-namespace: " << namespaceName << "\n"
      << "// udoncl-binding-class: " << className
      << "\n"
         "using UdonSharp;\n"
         "using UnityEngine;\n"
         "using VRC.SDK3.Rendering;\n"
         "using VRC.SDKBase;\n"
         "using VRC.Udon;\n\n"
      << "namespace " << namespaceName << "\n{\n"
      << "    public sealed class " << className
      << " : UdonSharpBehaviour\n    {\n"
         "        public const int StatusSuccess = 0;\n"
         "        public const int StatusNotInitialized = -1;\n"
         "        public const int StatusBusy = -2;\n"
         "        public const int StatusInvalidArgument = -3;\n"
         "        public const int StatusAbiMismatch = -4;\n"
         "        public const int StatusExecutionFailure = -5;\n"
         "        public const int StatusDisposed = -6;\n\n"
         "        public const int AsyncDiagnosticNone = 0;\n"
         "        public const int AsyncDiagnosticMissingCommandState = 1;\n"
         "        public const int AsyncDiagnosticInconsistentIdleState = 2;\n"
         "        public const int AsyncDiagnosticMissingCommandPayload = 3;\n"
         "        public const int AsyncDiagnosticUnknownCommandKind = 4;\n"
         "        public const int AsyncDiagnosticMissingExportStatus = 5;\n"
         "        public const int AsyncDiagnosticMissingExportResult = 6;\n"
         "        public const int AsyncDiagnosticUnknownExport = 7;\n\n"
         "        [SerializeField] private UdonBehaviour program;\n"
         "        [SerializeField] private Texture2D[] staticTensors;\n";
  if (hasExternalTensors)
    output << "        private bool staticTensorsInstalled;\n";
  if (hasBuffers)
    output
        << "        [SerializeField] private int[] deviceBufferLogicalBytes;\n"
           "        [SerializeField] private RenderTexture[] deviceBuffers;\n"
           "        [SerializeField] private Material bufferCopyMaterial;\n"
           "        private Texture2D[] uploadTextures;\n";
  if (hasAsync)
    output << "        private UdonSharpBehaviour pendingAsyncReceiver;\n"
              "        private string pendingAsyncCompletionEvent;\n"
              "        private int pendingAsyncExportId;\n"
              "        private int pendingAsyncGeneration;\n"
              "        private int lastAsyncExportId;\n"
              "        private int lastAsyncStatus = StatusNotInitialized;\n"
              "        private int lastAsyncDiagnostic;\n"
              "        private int pendingAsyncObject;\n"
              "        private int pendingAsyncCompletionStatus;\n"
              "        private int asyncCommandReadbackMode;\n"
              "        private bool asyncCommandAwaited;\n"
              "        private int asyncCommandUnreportedStatus;\n"
              "        private int asyncCommandBufferIndex;\n"
              "        private int asyncCommandOffsetWords;\n"
              "        private int asyncCommandSizeWords;\n"
              "        private int asyncCommandPointerBytes;\n"
              "        private int[] asyncCommandHeap;\n"
              "        private UdonSharpBehaviour wordReadbackObserver;\n"
              "        private string wordReadbackEvent;\n"
              "        private int observedWordBufferIndex;\n";
  if (hasAsync && !usesExternalFrameBudget)
    output << "        public const int AsyncFrameBudgetMicroseconds = "
           << asyncCommands->frameBudgetMicroseconds
           << ";\n"
              "        public const int AsyncFrameContinuationLimit = "
           << asyncCommands->frameContinuationLimit
           << ";\n"
              "        public const int AsyncFrameSettingMaximum = 1000000;\n";
  if (hasAsync) {
    output << "        private bool asyncDriving;\n";
    if (!usesExternalFrameBudget)
      output << "        private bool asyncPumpRequested;\n";
    output << "        private bool asyncContinuationReady;\n";
  }
  if (usesExternalFrameBudget)
    output
        << "        public const int AsyncDiagnosticMissingBudgetProvider = "
           "8;\n"
           "        [SerializeField] private "
           "global::Udoncl.Runtime.UdonclAsyncBudgetProvider "
           "asyncBudgetProvider;\n"
           "        private global::Udoncl.Runtime.UdonclAsyncBudgetProvider "
           "pendingAsyncBudgetProvider;\n"
           "        private bool asyncEntryReady;\n"
           "        private bool asyncRetryScheduled;\n"
           "        private bool asyncExportCompletionReady;\n"
           "        private int asyncExportCompletionStatus;\n";
  if (hasAsync && !usesExternalFrameBudget)
    output <<
        // Run-time frame budget, initialized from the manifest
        // defaults above and changed through TrySetAsyncFrameBudget.
        "        private int asyncFrameBudgetMicroseconds = "
        "AsyncFrameBudgetMicroseconds;\n"
        "        private int asyncFrameContinuationLimit = "
        "AsyncFrameContinuationLimit;\n"
        "        private bool asyncFrameAdaptive;\n"
        "        private double asyncSliceEstimate;\n"
        "        private int asyncFrame = -1;\n"
        "        private int asyncFrameContinuations;\n"
        "        private double asyncFrameStart;\n"
        "        private double asyncFrameDeadline;\n"
        // Opt-in pump trace. Inert while the arrays are null: a
        // frame-pacing fixture assigns them through
        // UdonBehaviour.SetProgramVariable and reads them back.
        "        private int[] asyncTraceContinuations;\n"
        "        private int asyncTraceContinuationWords;\n"
        "        private int[] asyncTraceWindows;\n"
        "        private int asyncTraceWindowWords;\n";
  if (hasPublicOutput)
    output
        << "        private float[] pendingFloatReadback;\n"
           "        private int[] pendingIntReadback;\n"
           "        private long[] pendingLongReadback;\n"
           "        private UdonSharpBehaviour pendingReadbackReceiver;\n"
           "        private string pendingReadbackEvent;\n"
           "        private int pendingReadbackIndex;\n"
           "        private int pendingReadbackGeneration;\n"
           "        private int lastReadbackStatus = StatusNotInitialized;\n";
  if (hasPublicOutput && usesExternalFrameBudget)
    output
        << "        private global::Udoncl.Runtime.UdonclAsyncBudgetProvider "
           "pendingReadbackBudgetProvider;\n";
  output << "        private int generation = 1;\n"
            "        private bool busy;\n"
         << (hasPublicBuffers ? "        private bool readbackBusy;\n" : "")
         << "        private bool disposed;\n\n"
            "        public int TryBindProgram(UdonBehaviour value)\n"
            "        {\n"
            "            if (value == null)\n"
            "                return StatusInvalidArgument;\n"
         << (hasPublicBuffers ? "            if (busy || readbackBusy)\n"
                              : "            if (busy)\n")
         << "                return StatusBusy;\n"
            "            generation = generation == int.MaxValue ? 1 : "
            "generation + 1;\n"
            "            program = value;\n"
            "            disposed = false;\n"
         << (hasExternalTensors
                 ? "            staticTensorsInstalled = false;\n"
                 : "")
         << "            return StatusSuccess;\n"
            "        }\n\n"
            "        public bool IsInitialized()\n"
            "        {\n"
            "            return program != null && !disposed"
         << (hasExternalTensors ? " && staticTensorsInstalled" : "")
         << ";\n"
            "        }\n\n"
            "        public int TryUnbindProgram()\n"
            "        {\n"
            "            if (disposed)\n"
            "                return StatusSuccess;\n"
         << (hasPublicBuffers ? "            if (busy || readbackBusy)\n"
                              : "            if (busy)\n")
         << "                return StatusBusy;\n"
            "            generation = generation == int.MaxValue ? 1 : "
            "generation + 1;\n"
            "            disposed = true;\n"
            "            program = null;\n"
         << (hasExternalTensors
                 ? "            staticTensorsInstalled = false;\n"
                 : "")
         << "            return StatusSuccess;\n"
            "        }\n";

  std::set<std::string> methods{"IsInitialized", "TryBindProgram",
                                "TryUnbindProgram"};
  if (hasExternalTensors) {
    methods.insert("TryInstallStaticTensors");
    auto emitIntegerArray = [&](StringRef name, ArrayRef<int64_t> values) {
      output << "            int[] " << name << " = new int[] { ";
      for (auto [index, value] : llvm::enumerate(values))
        output << (index == 0 ? "" : ", ") << value;
      output << " };\n";
    };
    output
        << "\n        /// <summary>Installs the external textures in ascending "
           "static tensor ID order before the first Host call. "
           "Repeat calls must use the same texture objects.</summary>\n"
           "        public int TryInstallStaticTensors(Texture2D[] textures)\n"
           "        {\n"
           "            if (disposed)\n"
           "                return StatusDisposed;\n"
           "            if (program == null || staticTensors == null)\n"
           "                return StatusNotInitialized;\n"
        << (hasPublicBuffers ? "            if (busy || readbackBusy)\n"
                             : "            if (busy)\n")
        << "                return StatusBusy;\n"
           "            if (textures == null || textures.Length != "
        << externalTensorIds.size()
        << ")\n"
           "                return StatusInvalidArgument;\n"
           "            if (staticTensors.Length != "
        << staticTensorWidths.size()
        << ")\n"
           "                return StatusAbiMismatch;\n";
    emitIntegerArray("externalIds", externalTensorIds);
    emitIntegerArray("widths", staticTensorWidths);
    emitIntegerArray("heights", staticTensorHeights);
    output
        << R"(            Texture2D[] table = new Texture2D[staticTensors.Length];
            int externalIndex = 0;
            for (int id = 0; id < table.Length; ++id)
            {
                bool external = externalIndex < externalIds.Length && externalIds[externalIndex] == id;
                Texture2D texture = external ? textures[externalIndex++] : staticTensors[id];
                if (texture == null || texture.width != widths[id] || texture.height != heights[id]
                    || texture.format != TextureFormat.)"
        << (texelFormat == "rgba32_float" ? "RGBAFloat" : "RGBA32")
        << R"( || texture.isDataSRGB || texture.mipmapCount != 1 || texture.filterMode != FilterMode.Point)
                    return external ? StatusInvalidArgument : StatusAbiMismatch;
                table[id] = texture;
            }
)";
    std::string slot = csharpStringLiteral(*staticTensorSlot);
    output
        << "            Texture2D[] previous = ReadStaticTensorTable();\n"
        << R"(            if (previous == null || previous.Length != table.Length)
            {
                staticTensorsInstalled = false;
                return StatusAbiMismatch;
            }
            // Dispatch materials cache the immutable texture references.
            bool alreadyInstalled = staticTensorsInstalled;
            for (int index = 0; index < externalIds.Length; ++index)
                alreadyInstalled |= previous[externalIds[index]] != null;
            if (alreadyInstalled)
            {
                if (!StaticTensorTablesMatch(previous, table))
                    return StatusInvalidArgument;
                staticTensorsInstalled = true;
                return StatusSuccess;
            }
            program.SetProgramVariable()"
        << slot
        << ", table);\n"
           "            if (!StaticTensorTablesMatch(ReadStaticTensorTable(), "
           "table))\n"
           "            {\n"
           "                program.SetProgramVariable("
        << slot << ", previous);\n"
        << R"(                return StatusAbiMismatch;
            }
            staticTensorsInstalled = true;
            return StatusSuccess;
        }

        private Texture2D[] ReadStaticTensorTable()
        {
            object table = program.GetProgramVariable()"
        << slot << R"();
            if (table == null || program.GetProgramVariableType()"
        << slot << R"() != typeof(Texture2D[]))
                return null;
            return (Texture2D[])table;
        }

        private bool StaticTensorTablesMatch(Texture2D[] actual, Texture2D[] expected)
        {
            if (actual == null || actual.Length != expected.Length)
                return false;
            for (int id = 0; id < expected.Length; ++id)
                if (actual[id] != expected[id])
                    return false;
            return true;
        }
)";
  }
  if (hasAsync)
    methods.insert("GetLastAsyncDiagnostic");
  if (hasAsync && !usesExternalFrameBudget)
    methods.insert({"TrySetAsyncFrameBudget", "GetAsyncFrameBudgetMicroseconds",
                    "GetAsyncFrameContinuationLimit", "SetAsyncFrameAdaptive",
                    "IsAsyncFrameAdaptive"});
  // A public buffer's texture is created by the first transfer or export;
  // a caller of its texture accessor creates it first through this method.
  if (hasPublicBuffers) {
    methods.insert("EnsureDeviceBuffersCreated");
    output << R"(
        /// <summary>
        /// Creates the RenderTexture of every Device buffer that is not created yet.
        /// Call it before reading or sampling the texture of a public Device buffer.
        /// </summary>
        public int EnsureDeviceBuffersCreated()
        {)";
  } else if (hasBuffers)
    output << R"(
        private int EnsureDeviceBuffersCreated()
        {)";
  if (hasBuffers)
    output << R"(
            if (deviceBuffers == null)
                return StatusNotInitialized;
            for (int index = 0; index < deviceBuffers.Length; ++index)
            {
                RenderTexture buffer = deviceBuffers[index];
                if (buffer == null)
                    return StatusNotInitialized;
                if (!buffer.IsCreated() && !buffer.Create() && !buffer.IsCreated())
                    return StatusExecutionFailure;
            }
            return StatusSuccess;
        }

        private int UploadWords(int index, Color32[] pixels)
        {
            if (bufferCopyMaterial == null || deviceBuffers[index] == null)
                return StatusNotInitialized;
            if (uploadTextures == null)
                uploadTextures = new Texture2D[deviceBuffers.Length];
            Texture2D staging = uploadTextures[index];
            if (staging == null)
            {
                RenderTexture destination = deviceBuffers[index];
                staging = new Texture2D(destination.width, destination.height, TextureFormat.RGBA32, false, true);
                uploadTextures[index] = staging;
            }
            staging.SetPixels32(pixels);
            staging.Apply(false, false);
            VRCGraphics.Blit(staging, deviceBuffers[index], bufferCopyMaterial);
            return StatusSuccess;
        }
)";
  if (hasAsync)
    output << R"(
        // Writes only words [firstWord, firstWord + wordCount) of the
        // staging surface: the transfer material's range-copy mode discards
        // every other fragment, so the rest of the Device buffer keeps its
        // contents without a readback.
        private int UploadWordRange(int index, Color32[] pixels, int firstWord, int wordCount)
        {
            if (bufferCopyMaterial == null || deviceBuffers[index] == null)
                return StatusNotInitialized;
            if (uploadTextures == null)
                uploadTextures = new Texture2D[deviceBuffers.Length];
            RenderTexture destination = deviceBuffers[index];
            Texture2D staging = uploadTextures[index];
            if (staging == null)
            {
                staging = new Texture2D(destination.width, destination.height, TextureFormat.RGBA32, false, true);
                uploadTextures[index] = staging;
            }
            staging.SetPixels32(pixels);
            staging.Apply(false, false);
            bufferCopyMaterial.SetInteger("_VRC_TransferMode", 1);
            bufferCopyMaterial.SetInteger("_VRC_TransferWidth", destination.width);
            bufferCopyMaterial.SetInteger("_VRC_TransferFirst", firstWord);
            bufferCopyMaterial.SetInteger("_VRC_TransferCount", wordCount);
            bufferCopyMaterial.SetInteger("_VRC_TransferDelta", 0);
            VRCGraphics.Blit(staging, destination, bufferCopyMaterial);
            bufferCopyMaterial.SetInteger("_VRC_TransferMode", 0);
            return StatusSuccess;
        }
)";
  if (hasPublicBuffers)
    output << R"(
        // Checks a transfer of `words` words with the Device buffer at
        // `index` of deviceBuffers, a constant of the named method.
        private int ValidateTransfer(int index, int words)
        {
            if (disposed)
                return StatusDisposed;
            if (busy || readbackBusy)
                return StatusBusy;
            if (program == null || bufferCopyMaterial == null || deviceBufferLogicalBytes == null)
                return StatusNotInitialized;
            int deviceBufferStatus = EnsureDeviceBuffersCreated();
            if (deviceBufferStatus != StatusSuccess)
                return deviceBufferStatus;
            if (index >= deviceBuffers.Length || index >= deviceBufferLogicalBytes.Length || words < 0 || words != deviceBufferLogicalBytes[index] / 4)
                return StatusInvalidArgument;
            return StatusSuccess;
        }

        private Color32 PackWord(int word)
        {
            return new Color32((byte)(word & 255), (byte)((word >> 8) & 255), (byte)((word >> 16) & 255), (byte)((word >> 24) & 255));
        }

        private int UnpackWord(Color32 pixel)
        {
            return pixel.r | (pixel.g << 8) | (pixel.b << 16) | (pixel.a << 24);
        }
)";
  // The id-based transfer methods of earlier bindings stay reserved, so no
  // named method can take one of their names.
  if (hasPublicInput) {
    methods.insert("TryWriteFloatBuffer");
    methods.insert("TryWriteIntBuffer");
    methods.insert("TryWriteLongBuffer");
  }
  if (hasPublicOutput) {
    methods.insert("StartReadFloatBuffer");
    methods.insert("StartReadIntBuffer");
    methods.insert("StartReadLongBuffer");
  }
  // Private word helpers of the named methods, one per element type: each
  // takes the constant index of its Device buffer in deviceBuffers.
  if (writtenTypes.count("float32"))
    output << R"(
        private int WriteFloatWords(int index, float[] source)
        {
            if (source == null)
                return StatusInvalidArgument;
            int status = ValidateTransfer(index, source.Length);
            if (status != StatusSuccess)
                return status;
            Color32[] pixels = new Color32[deviceBuffers[index].width * deviceBuffers[index].height];
            for (int word = 0; word < source.Length; ++word)
                pixels[word] = PackWord(System.BitConverter.SingleToInt32Bits(source[word]));
            return UploadWords(index, pixels);
        }
)";
  if (writtenTypes.count("int32"))
    output << R"(
        private int WriteIntWords(int index, int[] source)
        {
            if (source == null)
                return StatusInvalidArgument;
            int status = ValidateTransfer(index, source.Length);
            if (status != StatusSuccess)
                return status;
            Color32[] pixels = new Color32[deviceBuffers[index].width * deviceBuffers[index].height];
            for (int word = 0; word < source.Length; ++word)
                pixels[word] = PackWord(source[word]);
            return UploadWords(index, pixels);
        }
)";
  if (writtenTypes.count("int64"))
    output << R"(
        private int WriteLongWords(int index, long[] source)
        {
            if (source == null)
                return StatusInvalidArgument;
            int status = ValidateTransfer(index, source.Length * 2);
            if (status != StatusSuccess)
                return status;
            Color32[] pixels = new Color32[deviceBuffers[index].width * deviceBuffers[index].height];
            for (int element = 0; element < source.Length; ++element)
            {
                long value = source[element];
                pixels[element * 2] = PackWord((int)value);
                pixels[element * 2 + 1] = PackWord((int)(value >> 32));
            }
            return UploadWords(index, pixels);
        }
)";
  if (hasPublicOutput) {
    methods.insert("GetLastReadbackStatus");
    output << R"(
        private int StartReadback(int index, int words, UdonSharpBehaviour receiver, string completionEvent)
        {
            if (receiver == null || string.IsNullOrEmpty(completionEvent))
                return StatusInvalidArgument;
            int status = ValidateTransfer(index, words);
            if (status != StatusSuccess)
                return status;
)";
    if (usesExternalFrameBudget)
      output << R"(            if (asyncBudgetProvider == null)
            {
                lastAsyncDiagnostic = AsyncDiagnosticMissingBudgetProvider;
                return StatusNotInitialized;
            }
            pendingReadbackBudgetProvider = asyncBudgetProvider;
)";
    output << R"(            readbackBusy = true;
            pendingReadbackIndex = index;
            pendingReadbackReceiver = receiver;
            pendingReadbackEvent = completionEvent;
            pendingReadbackGeneration = generation;
            lastReadbackStatus = StatusBusy;
            VRCAsyncGPUReadback.Request(deviceBuffers[index], 0, TextureFormat.RGBA32, this);
)";
    if (accountsIssuedDeviceWork && wordTexels)
      output << "            pendingReadbackBudgetProvider.ChargeDeviceWork("
                "EstimateTransferBlit(deviceBuffers[index]));\n";
    output << R"(            return StatusSuccess;
        }

        private void CompletePublicReadback(int status)
        {
            lastReadbackStatus = status;
            readbackBusy = false;
            pendingFloatReadback = null;
            pendingIntReadback = null;
            pendingLongReadback = null;
            UdonSharpBehaviour receiver = pendingReadbackReceiver;
            string completionEvent = pendingReadbackEvent;
            pendingReadbackReceiver = null;
            pendingReadbackEvent = null;
            pendingReadbackGeneration = 0;
)";
    if (usesExternalFrameBudget)
      output << "            pendingReadbackBudgetProvider = null;\n";
    output << R"(            if (receiver != null)
                receiver.SendCustomEvent(completionEvent);
        }
)";
    if (readTypes.count("float32"))
      output << R"(
        private int ReadFloatWords(int index, float[] destination, UdonSharpBehaviour receiver, string completionEvent)
        {
            if (destination == null)
                return StatusInvalidArgument;
            if (readbackBusy)
                return StatusBusy;
            pendingFloatReadback = destination;
            pendingIntReadback = null;
            pendingLongReadback = null;
            int status = StartReadback(index, destination.Length, receiver, completionEvent);
            if (status != StatusSuccess)
                pendingFloatReadback = null;
            return status;
        }
)";
    if (readTypes.count("int32"))
      output << R"(
        private int ReadIntWords(int index, int[] destination, UdonSharpBehaviour receiver, string completionEvent)
        {
            if (destination == null)
                return StatusInvalidArgument;
            if (readbackBusy)
                return StatusBusy;
            pendingIntReadback = destination;
            pendingFloatReadback = null;
            pendingLongReadback = null;
            int status = StartReadback(index, destination.Length, receiver, completionEvent);
            if (status != StatusSuccess)
                pendingIntReadback = null;
            return status;
        }
)";
    if (readTypes.count("int64"))
      output << R"(
        private int ReadLongWords(int index, long[] destination, UdonSharpBehaviour receiver, string completionEvent)
        {
            if (destination == null)
                return StatusInvalidArgument;
            if (readbackBusy)
                return StatusBusy;
            pendingLongReadback = destination;
            pendingFloatReadback = null;
            pendingIntReadback = null;
            int status = StartReadback(index, destination.Length * 2, receiver, completionEvent);
            if (status != StatusSuccess)
                pendingLongReadback = null;
            return status;
        }
)";
    output << R"(
        public int GetLastReadbackStatus()
        {
            return lastReadbackStatus;
        }
)";
  }
  for (const PublicBufferBinding &buffer : publicBuffers) {
    StringRef elementName = buffer.elementType == "float32" ? "float"
                            : buffer.elementType == "int64" ? "long"
                                                            : "int";
    StringRef arrayType = buffer.elementType == "float32" ? "float[]"
                          : buffer.elementType == "int64" ? "long[]"
                                                          : "int[]";
    StringRef helper = buffer.elementType == "float32" ? "FloatWords("
                       : buffer.elementType == "int64" ? "LongWords("
                                                       : "IntWords(";
    StringRef direction = buffer.access == "input"
                              ? "U# writes it; the Device reads it."
                          : buffer.access == "output"
                              ? "The Device writes it; U# reads it."
                              : "U# writes and reads it; so does the Device.";
    // An inout buffer has both methods.
    for (bool write : {true, false}) {
      if (buffer.access == (write ? "output" : "input"))
        continue;
      std::string method =
          (Twine(write ? "TryWrite" : "StartRead") + buffer.suffix).str();
      if (!methods.insert(method).second)
        return invalid(Twine("generated U# method collision: ") + method);
      output << "\n        /// <summary>\n"
                "        /// Device buffer of "
             << buffer.origin << ": " << buffer.elements << ' ' << elementName
             << " element" << (buffer.elements == 1 ? "" : "s") << " ("
             << buffer.elementType << ").\n"
             << "        /// " << direction << "\n"
             << "        /// </summary>";
      if (write)
        output << "\n        public int " << method << '(' << arrayType
               << " source)\n"
                  "        {\n"
                  "            return Write"
               << helper << buffer.index
               << ", source);\n"
                  "        }\n";
      else
        output << "\n        public int " << method << '(' << arrayType
               << " destination, UdonSharpBehaviour receiver, string "
                  "completionEvent)\n"
                  "        {\n"
                  "            return Read"
               << helper << buffer.index
               << ", destination, receiver, completionEvent);\n"
                  "        }\n";
    }
    // The buffer's RenderTexture, for a shader or another behaviour that
    // reads it in place, and the constants of its shape.
    std::string accessor = (Twine("Get") + buffer.suffix + "Texture").str();
    for (const std::string &name :
         {accessor, buffer.suffix + "ElementCount",
          buffer.suffix + "TextureWidth", buffer.suffix + "TextureHeight"})
      if (!methods.insert(name).second)
        return invalid(Twine("generated U# member collision: ") + name);
    std::string reference = "<see cref=\"" + accessor + "\"/>";
    StringRef texels =
        buffer.texelFormat == "rgba32_float"
            ? "each rgba32_float texel holds four 32-bit words, their bits in "
              "r, g, b and a"
            : "each rgba8_unorm texel holds one 32-bit word, its bytes in r, "
              "g, b and a (low byte first)";
    output
        << "\n        /// <summary>Elements of " << reference
        << ".</summary>\n"
           "        public const int "
        << buffer.suffix << "ElementCount = " << buffer.elements
        << ";\n"
           "        /// <summary>Width in texels of "
        << reference
        << ".</summary>\n"
           "        public const int "
        << buffer.suffix << "TextureWidth = " << buffer.width
        << ";\n"
           "        /// <summary>Height in texels of "
        << reference
        << ".</summary>\n"
           "        public const int "
        << buffer.suffix << "TextureHeight = " << buffer.height
        << ";\n\n"
           "        /// <summary>\n"
           "        /// The RenderTexture of the Device buffer of "
        << buffer.origin << ": " << buffer.elements << ' ' << elementName
        << " element" << (buffer.elements == 1 ? "" : "s") << " ("
        << buffer.elementType
        << ").\n"
           "        /// Its texels are word-packed, not an image: "
        << texels << ", and the words run row-major from texel 0."
        << (buffer.elementType == "int64"
                ? " An element is two words, low word first."
                : "")
        << "\n"
           "        /// The contents are valid only while no command is in "
           "flight: no export or readback of this binding reports "
           "StatusBusy.\n"
           "        /// Call EnsureDeviceBuffersCreated first. A write from "
           "outside the binding races with the Host.\n"
           "        /// </summary>\n"
           "        public RenderTexture "
        << accessor
        << "()\n"
           "        {\n"
           "            if (deviceBuffers == null || deviceBuffers.Length <= "
        << buffer.index
        << ")\n"
           "                return null;\n"
           "            return deviceBuffers["
        << buffer.index
        << "];\n"
           "        }\n";
  }
  SmallVector<AsyncExportBinding, 1> asyncExports;
  std::string qualifiedBindingName =
      (Twine("global::") + namespaceName + "." + className).str();
  auto emitAsyncEntrySetup = [&] {
    for (StringRef slot :
         {asyncCommands->pendingObject, asyncCommands->completionObject,
          asyncCommands->pendingYield, asyncCommands->commandKind})
      output << "            program.SetProgramVariable(\""
             << escapeString(slot) << "\", 0);\n";
    output << "            asyncCommandAwaited = false;\n"
              "            asyncCommandUnreportedStatus = StatusSuccess;\n";
  };
  for (const json::Value &value : *exports) {
    const auto *entry = value.getAsObject();
    auto publicName = entry ? entry->getString("public_name") : std::nullopt;
    auto eventName = entry ? entry->getString("udon_event") : std::nullopt;
    auto statusSlot = entry ? entry->getString("status_slot") : std::nullopt;
    auto isAsync = entry ? entry->getBoolean("async") : std::nullopt;
    auto exportId = entry ? entry->getInteger("id") : std::nullopt;
    auto *parameters = entry ? entry->getArray("parameters") : nullptr;
    if (!publicName || !eventName || !statusSlot || !isAsync || !exportId ||
        *exportId <= 0 || !parameters || !isUdonSharpIdentifier(*publicName))
      return invalid("manifest contains an invalid export binding");
    // A synchronous export declared safe to call while an async export is
    // suspended: it neither suspends nor touches the state the suspended
    // export owns, so it is not rejected with StatusBusy.
    bool allowedWhileBusy =
        entry->getBoolean("allowed_while_busy").value_or(false);
    if (allowedWhileBusy && *isAsync)
      return invalid(Twine("an async export cannot be allowed while busy: ") +
                     *publicName);
    std::string methodName =
        (Twine(*isAsync ? "Start" : "Try") + *publicName).str();
    if (!methods.insert(methodName).second)
      return invalid(Twine("generated U# method collision: ") + methodName);

    struct Parameter {
      std::string name;
      std::string type;
      std::string slot;
    };
    SmallVector<Parameter> parsedParameters;
    std::set<std::string> parameterNames;
    for (const json::Value &parameterValue : *parameters) {
      const auto *parameter = parameterValue.getAsObject();
      auto name = parameter ? parameter->getString("name") : std::nullopt;
      auto kind = parameter ? parameter->getString("kind") : std::nullopt;
      auto slot = parameter ? parameter->getString("heap_slot") : std::nullopt;
      if (!name || !kind || !slot || !isUdonSharpIdentifier(*name) ||
          !parameterNames.insert(name->str()).second)
        return invalid(Twine("invalid parameter in export: ") + *publicName);
      auto type = csharpType(*kind);
      if (!type)
        return type.takeError();
      parsedParameters.push_back({name->str(), type->str(), slot->str()});
    }

    const json::Object *result = entry->getObject("result");
    std::optional<std::string> resultType;
    std::optional<std::string> resultSlot;
    if (result) {
      auto kind = result->getString("kind");
      auto slot = result->getString("heap_slot");
      if (!kind || !slot)
        return invalid(Twine("invalid result in export: ") + *publicName);
      auto type = csharpType(*kind);
      if (!type)
        return type.takeError();
      resultType = type->str();
      resultSlot = slot->str();
      if (!parameterNames.insert("result").second)
        return invalid(Twine("result parameter collides in export: ") +
                       *publicName);
    }

    if (*isAsync) {
      AsyncExportBinding binding{
          *exportId,  publicName->str(), statusSlot->str(),
          resultType, resultSlot,        eventName->str(),
          {}};
      if (usesExternalFrameBudget)
        for (const auto [index, parameter] :
             llvm::enumerate(parsedParameters)) {
          std::string field = "pendingAsyncArgument" +
                              std::to_string(*exportId) + "_" +
                              std::to_string(index);
          output << "        private " << parameter.type << ' ' << field
                 << ";\n";
          binding.entryArguments.push_back(
              {parameter.type, parameter.slot, std::move(field)});
        }
      std::string deviceBufferStatusLocal = "__udonclDeviceBufferStatus";
      while (parameterNames.count(deviceBufferStatusLocal))
        deviceBufferStatusLocal += '_';
      std::string statusMethod = (Twine("Get") + *publicName + "Status").str();
      if (!methods.insert(statusMethod).second)
        return invalid(Twine("generated U# method collision: ") + statusMethod);
      if (resultType) {
        std::string resultMethod =
            (Twine("TryGet") + *publicName + "Result").str();
        if (!methods.insert(resultMethod).second)
          return invalid(Twine("generated U# method collision: ") +
                         resultMethod);
        output << "\n        private " << *resultType << " last" << *publicName
               << "Result;\n";
      }
      output << '\n';
      if (usesExternalFrameBudget)
        output << "        /// <summary>Accepts the export and waits for a "
                  "slice from the assigned async budget provider.</summary>\n";
      output << "        public int " << methodName << '(';
      for (auto indexed : llvm::enumerate(parsedParameters)) {
        if (indexed.index() != 0)
          output << ", ";
        output << indexed.value().type << ' ' << indexed.value().name;
      }
      if (!parsedParameters.empty())
        output << ", ";
      output << "UdonSharpBehaviour receiver, string completionEvent)\n"
                "        {\n"
                "            if (disposed)\n"
                "                return StatusDisposed;\n"
             << (hasExternalTensors ? "            if (program == null || "
                                      "!staticTensorsInstalled)\n"
                                    : "            if (program == null)\n")
             << "                return StatusNotInitialized;\n"
             << (hasPublicBuffers ? "            if (busy || readbackBusy)\n"
                                  : "            if (busy)\n")
             << "                return StatusBusy;\n"
                "            if (receiver == null || "
                "string.IsNullOrEmpty(completionEvent))\n"
                "                return StatusInvalidArgument;\n";
      if (usesExternalFrameBudget)
        output << R"(            if (this.asyncBudgetProvider == null)
            {
                this.lastAsyncDiagnostic = )"
               << qualifiedBindingName
               << R"(.AsyncDiagnosticMissingBudgetProvider;
                return StatusNotInitialized;
            }
)";
      if (hasBuffers)
        output << "            int " << deviceBufferStatusLocal
               << " = EnsureDeviceBuffersCreated();\n"
                  "            if ("
               << deviceBufferStatusLocal
               << " != StatusSuccess)\n"
                  "                return "
               << deviceBufferStatusLocal << ";\n";
      output << "            busy = true;\n"
                "            pendingAsyncReceiver = receiver;\n"
                "            pendingAsyncCompletionEvent = completionEvent;\n"
             << "            pendingAsyncExportId = " << *exportId
             << ";\n"
                "            pendingAsyncGeneration = generation;\n";
      if (usesExternalFrameBudget) {
        output << "            this.lastAsyncDiagnostic = "
               << qualifiedBindingName
               << ".AsyncDiagnosticNone;\n"
                  "            this.pendingAsyncBudgetProvider = "
                  "this.asyncBudgetProvider;\n";
        for (const auto [index, parameter] : llvm::enumerate(parsedParameters))
          output << "            this." << binding.entryArguments[index].field
                 << " = " << parameter.name << ";\n";
        output << "            this.asyncEntryReady = true;\n";
      } else {
        emitAsyncEntrySetup();
        for (const Parameter &parameter : parsedParameters)
          output << "            program.SetProgramVariable(\""
                 << escapeString(parameter.slot) << "\", " << parameter.name
                 << ");\n";
        // The export entry is the first Host slice of the local frame window.
        output << "            OpenAsyncFrameWindow();\n"
                  "            asyncFrameContinuations = "
                  "asyncFrameContinuations + 1;\n"
                  "            program.SendCustomEvent(\""
               << escapeString(*eventName)
               << "\");\n"
                  "            asyncPumpRequested = true;\n";
      }
      output << "            DriveAsyncCommands();\n"
                "            return StatusSuccess;\n"
                "        }\n\n"
             << "        public int " << statusMethod
             << "()\n"
                "        {\n"
             << "            if (busy && pendingAsyncExportId == " << *exportId
             << ")\n"
                "                return StatusBusy;\n"
             << "            return lastAsyncExportId == " << *exportId
             << " ? lastAsyncStatus : StatusNotInitialized;\n"
                "        }\n";
      if (resultType)
        output << "\n        public int TryGet" << *publicName << "Result(out "
               << *resultType
               << " result)\n"
                  "        {\n"
               << "            result = last" << *publicName << "Result;\n"
               << "            if (busy && pendingAsyncExportId == "
               << *exportId
               << ")\n"
                  "                return StatusBusy;\n"
               << "            return lastAsyncExportId == " << *exportId
               << " ? lastAsyncStatus : StatusNotInitialized;\n"
                  "        }\n";
      asyncExports.push_back(std::move(binding));
      continue;
    }

    output << "\n        public int " << methodName << '(';
    for (auto indexed : llvm::enumerate(parsedParameters)) {
      if (indexed.index() != 0)
        output << ", ";
      output << indexed.value().type << ' ' << indexed.value().name;
    }
    if (resultType) {
      if (!parsedParameters.empty())
        output << ", ";
      output << "out " << *resultType << " result";
    }
    output << ")\n        {\n";
    if (resultType)
      output << "            result = default;\n";
    output << "            if (disposed)\n"
              "                return StatusDisposed;\n"
           << (hasExternalTensors ? "            if (program == null || "
                                    "!staticTensorsInstalled)\n"
                                  : "            if (program == null)\n")
           << "                return StatusNotInitialized;\n";
    StringRef restoreBusy =
        allowedWhileBusy ? "busy = wasBusy;\n" : "busy = false;\n";
    if (!allowedWhileBusy)
      output << (hasPublicBuffers ? "            if (busy || readbackBusy)\n"
                                  : "            if (busy)\n")
             << "                return StatusBusy;\n"
                "            busy = true;\n";
    else
      output << (hasPublicBuffers ? "            if (readbackBusy)\n"
                                    "                return StatusBusy;\n"
                                  : "")
             << "            bool wasBusy = busy;\n"
                "            busy = true;\n";
    for (const Parameter &parameter : parsedParameters)
      output << "            program.SetProgramVariable(\""
             << escapeString(parameter.slot) << "\", " << parameter.name
             << ");\n";
    output << "            program.SendCustomEvent(\""
           << escapeString(*eventName) << "\");\n"
           << "            object rawStatus = program.GetProgramVariable(\""
           << escapeString(*statusSlot)
           << "\");\n"
              "            if (rawStatus == null)\n"
              "            {\n"
              "                "
           << restoreBusy
           << "                return StatusAbiMismatch;\n"
              "            }\n"
              "            int status = (int)rawStatus;\n";
    if (resultType)
      output
          << "            if (status == StatusSuccess)\n"
             "            {\n"
          << "                object rawResult = program.GetProgramVariable(\""
          << escapeString(*resultSlot)
          << "\");\n"
             "                if (rawResult == null)\n"
             "                {\n"
             "                    "
          << restoreBusy
          << "                    return StatusAbiMismatch;\n"
             "                }\n"
          << "                result = (" << *resultType
          << ")rawResult;\n"
             "            }\n";
    output << "            " << restoreBusy
           << "            return status;\n"
              "        }\n";
  }
  if (hasAsync) {
    const AsyncCommands &commands = *asyncCommands;
    output << R"(
        // Observe an existing, successful awaited read of word 0. The event
        // runs synchronously before the Host can reuse its Device resources.
        public int TryObserveAwaitedWordReadback(int physicalBufferId, UdonSharpBehaviour receiver, string eventName)
        {
            if (receiver == null)
            {
                wordReadbackObserver = null;
                wordReadbackEvent = null;
                return StatusSuccess;
            }
            if (deviceBuffers == null || physicalBufferId <= 0 || physicalBufferId > deviceBuffers.Length
                || deviceBuffers[physicalBufferId - 1] == null || string.IsNullOrEmpty(eventName))
                return StatusInvalidArgument;
            observedWordBufferIndex = physicalBufferId - 1;
            wordReadbackObserver = receiver;
            wordReadbackEvent = eventName;
            return StatusSuccess;
        }

        private void PumpAsyncCommand()
        {
            if (!busy || program == null || pendingAsyncGeneration != generation)
                return;
)";
    output
        << "            object rawKind = program.GetProgramVariable(\""
        << escapeString(commands.commandKind)
        << "\");\n"
           "            object rawPendingObject = program.GetProgramVariable(\""
        << escapeString(commands.pendingObject)
        << "\");\n"
           "            if (rawKind == null || rawPendingObject == null)\n"
           "            {\n"
           "                lastAsyncDiagnostic = "
           "AsyncDiagnosticMissingCommandState;\n"
           "                CompleteAsyncExport(StatusAbiMismatch);\n"
           "                return;\n"
           "            }\n"
           "            int kind = (int)rawKind;\n"
           "            int pendingObject = (int)rawPendingObject;\n"
           "            if (pendingObject == 0 && kind == 0)\n"
           "            {\n"
           "                CompleteAsyncExportFromProgram();\n"
           "                return;\n"
           "            }\n"
           "            pendingAsyncObject = pendingObject;\n"
           "            // A cooperative checkpoint does not depend on the\n"
           "            // published transfer: the Host resumes while a\n"
           "            // readback is in flight. Every other suspension\n"
           "            // waits for the transfer to finish.\n"
           "            bool yields = false;\n"
           "            if (pendingObject != 0)\n"
           "            {\n"
        << "                object rawYield = program.GetProgramVariable(\""
        << escapeString(commands.pendingYield)
        << "\");\n"
           "                yields = rawYield != null && (int)rawYield != 0;\n"
        << "                program.SetProgramVariable(\""
        << escapeString(commands.pendingObject) << "\", 0);\n"
        << "                program.SetProgramVariable(\""
        << escapeString(commands.pendingYield)
        << "\", 0);\n"
           "            }\n"
           "            if (kind == 0)\n"
           "            {\n"
           "                // A transfer that failed while nothing waited\n"
           "                // for it fails the next suspension that waits.\n"
           "                pendingAsyncCompletionStatus = StatusSuccess;\n"
           "                if (!yields)\n"
           "                {\n"
           "                    pendingAsyncCompletionStatus = "
           "asyncCommandUnreportedStatus;\n"
           "                    asyncCommandUnreportedStatus = "
           "StatusSuccess;\n"
           "                }\n"
           "                asyncContinuationReady = true;\n"
           "                return;\n"
           "            }\n"
           "            if (asyncCommandReadbackMode != 0)\n"
           "            {\n"
           "                // The published readback is already in flight.\n"
           "                asyncCommandAwaited = !yields;\n"
           "                if (yields)\n"
           "                {\n"
           "                    pendingAsyncCompletionStatus = "
           "StatusSuccess;\n"
           "                    asyncContinuationReady = true;\n"
           "                }\n"
           "                return;\n"
           "            }\n"
           "            asyncCommandAwaited = true;\n"
        << "            object rawBuffer = program.GetProgramVariable(\""
        << escapeString(commands.commandBuffer) << "\");\n"
        << "            object rawOffset = program.GetProgramVariable(\""
        << escapeString(commands.commandOffset) << "\");\n"
        << "            object rawSize = program.GetProgramVariable(\""
        << escapeString(commands.commandSize) << "\");\n"
        << "            object rawPointer = program.GetProgramVariable(\""
        << escapeString(commands.commandPointer) << "\");\n"
        << "            object rawHeap = program.GetProgramVariable(\""
        << escapeString(commands.rawHeap)
        << "\");\n"
           "            if (rawBuffer == null || rawOffset == null || rawSize "
           "== null || rawPointer == null || rawHeap == null)\n"
           "            {\n"
           "                lastAsyncDiagnostic = "
           "AsyncDiagnosticMissingCommandPayload;\n"
           "                FinishAsyncCommand(StatusAbiMismatch);\n"
           "                return;\n"
           "            }\n"
           "            int physicalBufferToken = (int)rawBuffer;\n"
           "            int offset = (int)rawOffset;\n"
           "            int size = (int)rawSize;\n"
           "            int pointer = (int)rawPointer;\n"
           "            int[] heap = (int[])rawHeap;\n"
           "            int index = physicalBufferToken - 1;\n"
           "            if (index < 0 || index >= deviceBuffers.Length || "
           "deviceBuffers[index] == null || "
           "offset < 0 || size <= 0 || pointer < 0 || (offset & 3) != 0 || "
           "(size & 3) != 0 || (pointer & 3) != 0 || offset > "
           "deviceBufferLogicalBytes[index] - size || pointer > heap.Length * "
           "4 - size)\n"
           "            {\n"
           "                FinishAsyncCommand(StatusInvalidArgument);\n"
           "                return;\n"
           "            }\n"
           "            asyncCommandBufferIndex = index;\n"
           "            asyncCommandOffsetWords = offset / 4;\n"
           "            asyncCommandSizeWords = size / 4;\n"
           "            asyncCommandPointerBytes = pointer;\n"
           "            asyncCommandHeap = heap;\n"
        << "            if (kind == " << commands.uploadKind
        << ")\n"
           "            {\n"
           "                Color32[] pixels = new "
           "Color32[deviceBuffers[index].width * "
           "deviceBuffers[index].height];\n"
           "                CopyHeapToPixels(pixels);\n";
    if (accountsIssuedDeviceWork) {
      output
          << R"(                bool wholeBuffer = offset == 0 && size == deviceBufferLogicalBytes[index];
                int status = wholeBuffer ? UploadWords(index, pixels)
                    : UploadWordRange(index, pixels, asyncCommandOffsetWords, asyncCommandSizeWords);
                if (status == StatusSuccess)
                {
                    issuedTransferDeviceWork = EstimateTransferBlit(deviceBuffers[index]);
)";
      if (wordTexels)
        output << R"(                    if (!wholeBuffer)
                        issuedTransferDeviceWork = AddIssuedDeviceWork(issuedTransferDeviceWork, EstimateTransferBlit(transferScratch));
)";
      output << R"(                }
                FinishAsyncCommand(status);
)";
    } else {
      output << "                if (offset == 0 && size == "
                "deviceBufferLogicalBytes[index])\n"
                "                    FinishAsyncCommand(UploadWords(index, "
                "pixels));\n"
                "                else\n"
                "                    FinishAsyncCommand(UploadWordRange(index, "
                "pixels, asyncCommandOffsetWords, asyncCommandSizeWords));\n";
    }
    output
        << "                return;\n"
           "            }\n"
        << "            if (kind == " << commands.readbackKind
        << ")\n"
           "            {\n"
           "                asyncCommandReadbackMode = 1;\n"
           "                VRCAsyncGPUReadback.Request(deviceBuffers[index], "
           "0, TextureFormat.RGBA32, this);\n";
    if (accountsIssuedDeviceWork && wordTexels)
      output << "                issuedTransferDeviceWork = "
                "EstimateTransferBlit(deviceBuffers[index]);\n";
    output << "                asyncCommandAwaited = !yields;\n"
              "                if (yields)\n"
              "                {\n"
              "                    pendingAsyncCompletionStatus = "
              "StatusSuccess;\n"
              "                    asyncContinuationReady = true;\n"
              "                }\n"
              "                return;\n"
              "            }\n"
              "            lastAsyncDiagnostic = "
              "AsyncDiagnosticUnknownCommandKind;\n"
              "            FinishAsyncCommand(StatusAbiMismatch);\n"
              "        }\n";
    output
        << R"(

        private void CopyHeapToPixels(Color32[] pixels)
        {
            for (int word = 0; word < asyncCommandSizeWords; ++word)
            {
                int heapWord = asyncCommandPointerBytes / 4 + word;
                int pixelIndex = asyncCommandOffsetWords + word;
                int value = asyncCommandHeap[heapWord];
                pixels[pixelIndex] = new Color32((byte)(value & 255), (byte)((value >> 8) & 255), (byte)((value >> 16) & 255), (byte)((value >> 24) & 255));
            }
        }

        private )"
        << (usesExternalFrameBudget ? "bool" : "void")
        << R"( CompleteAsyncCommandReadback(VRCAsyncGPUReadbackRequest request)
        {
            int mode = asyncCommandReadbackMode;
            asyncCommandReadbackMode = 0;
            RenderTexture texture = deviceBuffers[asyncCommandBufferIndex];
            Color32[] pixels = new Color32[texture.width * texture.height];
            if (!request.TryGetData(pixels, 0))
            {
                FinishAsyncCommand(StatusExecutionFailure);
                return)"
        << (usesExternalFrameBudget ? " false" : "") << R"(;
            }
            if (mode != 1)
            {
                FinishAsyncCommand(StatusAbiMismatch);
                return)"
        << (usesExternalFrameBudget ? " false" : "") << R"(;
            }
            for (int word = 0; word < asyncCommandSizeWords; ++word)
            {
                int heapWord = asyncCommandPointerBytes / 4 + word;
                Color32 pixel = pixels[asyncCommandOffsetWords + word];
                asyncCommandHeap[heapWord] = pixel.r | (pixel.g << 8) | (pixel.b << 16) | (pixel.a << 24);
            }
)";
    if (usesExternalFrameBudget)
      output
          << R"(            bool notifyObserver = wordReadbackObserver != null && asyncCommandAwaited
                && asyncCommandBufferIndex == observedWordBufferIndex
                && asyncCommandOffsetWords == 0 && asyncCommandSizeWords == 1;
            FinishAsyncCommand(StatusSuccess);
            return notifyObserver;
)";
    else
      output
          << R"(            if (wordReadbackObserver != null && asyncCommandAwaited
                && asyncCommandBufferIndex == observedWordBufferIndex
                && asyncCommandOffsetWords == 0 && asyncCommandSizeWords == 1)
                wordReadbackObserver.SendCustomEvent(wordReadbackEvent);
            FinishAsyncCommand(StatusSuccess);
)";
    output << R"(        }

        private void FinishAsyncCommand(int status)
        {
)";
    output << "            program.SetProgramVariable(\""
           << escapeString(commands.commandKind)
           << "\", 0);\n"
              "            asyncCommandHeap = null;\n"
              "            if (!asyncCommandAwaited)\n"
              "            {\n"
              "                // The Host already resumed from a checkpoint;\n"
              "                // it observes the idle command slot later.\n"
              "                if (status != StatusSuccess)\n"
              "                    asyncCommandUnreportedStatus = status;\n"
              "                return;\n"
              "            }\n"
              "            asyncCommandAwaited = false;\n"
              "            pendingAsyncCompletionStatus = status;\n"
              "            asyncContinuationReady = true;\n"
              "        }\n\n"
              "        private void DeliverAsyncCompletion()\n"
              "        {\n"
              "            if (pendingAsyncObject != 0)\n"
              "            {\n"
           << "                program.SetProgramVariable(\""
           << escapeString(commands.completionObject)
           << "\", pendingAsyncObject);\n"
           << "                program.SetProgramVariable(\""
           << escapeString(commands.completionStatus)
           << "\", pendingAsyncCompletionStatus);\n";
    if (!usesExternalFrameBudget)
      output << "                double traceStart = asyncTraceContinuations "
                "!= null ? Time.realtimeSinceStartupAsDouble : 0.0;\n";
    output << "                program.SendCustomEvent(\""
           << escapeString(commands.completionEvent) << "\");\n";
    if (!usesExternalFrameBudget)
      output << "                if (asyncTraceContinuations != null)\n"
                "                    TraceAsyncContinuation(traceStart);\n";
    output << "                program.SetProgramVariable(\""
           << escapeString(commands.completionObject)
           << "\", 0);\n"
              "            }\n"
              "            pendingAsyncObject = 0;\n"
              "            pendingAsyncCompletionStatus = 0;\n"
              "        }\n\n";
    if (usesExternalFrameBudget) {
      if (accountsIssuedDeviceWork) {
        int64_t words = wordTexels ? 4 : 1;
        int64_t wordCost = asyncCommands->issuedCopyWordCost;
        int64_t texelCost =
            wordCost > INT64_MAX / words ? INT64_MAX : wordCost * words;
        output
            << "        private long issuedTransferDeviceWork;\n\n"
            << R"(        private long EstimateTransferBlit(RenderTexture target)
        {
            long texels = (long)target.width * target.height;
            const long costPerTexel = )"
            << texelCost << R"(L;
            return texels > long.MaxValue / costPerTexel ? long.MaxValue : texels * costPerTexel;
        }

        private long AddIssuedDeviceWork(long first, long second)
        {
            return second > long.MaxValue - first ? long.MaxValue : first + second;
        }

)";
      }
      output << "        private void RunAsyncEntry()\n"
                "        {\n";
      emitAsyncEntrySetup();
      for (const AsyncExportBinding &binding : asyncExports) {
        output << "            if (pendingAsyncExportId == " << binding.id
               << ")\n"
                  "            {\n";
        for (const AsyncEntryArgument &argument : binding.entryArguments) {
          output << "                program.SetProgramVariable(\""
                 << escapeString(argument.slot) << "\", " << argument.field
                 << ");\n";
          if (argument.holdsReference())
            output << "                " << argument.field << " = null;\n";
        }
        output << "                program.SendCustomEvent(\""
               << escapeString(binding.entryEvent)
               << "\");\n"
                  "                return;\n"
                  "            }\n";
      }
      output
          << R"(            lastAsyncDiagnostic = AsyncDiagnosticUnknownExport;
            CompleteAsyncExport(StatusAbiMismatch);
        }

        private int ElapsedAsyncMicroseconds(double start)
        {
            double elapsed = (Time.realtimeSinceStartupAsDouble - start) * 1000000.0;
            return elapsed >= int.MaxValue ? int.MaxValue : (int)elapsed;
        }

        // Keep admitted Host work and its command with the same provider.
        // User completion events may accept further work once the slice ends.
        private void DriveAsyncCommands()
        {
            if (asyncDriving || asyncRetryScheduled)
                return;
            asyncDriving = true;
            while (busy && program != null && pendingAsyncGeneration == generation
                && (asyncEntryReady || asyncContinuationReady))
            {
                global::Udoncl.Runtime.UdonclAsyncBudgetProvider provider = pendingAsyncBudgetProvider;
                if (provider == null)
                {
                    // An issued readback must finish before the Host can be reused.
                    if (asyncCommandReadbackMode != 0)
                        break;
                    lastAsyncDiagnostic = AsyncDiagnosticMissingBudgetProvider;
                    NotifyAsyncExportCompleted(StatusNotInitialized);
                    continue;
                }
                if (!provider.TryBeginSlice())
                {
                    asyncRetryScheduled = true;
                    SendCustomEventDelayedFrames("_ContinueAsyncCommand", 1);
                    break;
                }
                double start = Time.realtimeSinceStartupAsDouble;
)";
      if (accountsIssuedDeviceWork)
        output << "                program.SetProgramVariable(\""
               << kIssuedDeviceWorkSlot << "\", 0L);\n"
               << "                program.SetProgramVariable(\""
               << kIssuedDeviceWorkActiveSlot << "\", true);\n"
               << "                issuedTransferDeviceWork = 0L;\n";
      output << R"(                if (asyncEntryReady)
                {
                    asyncEntryReady = false;
                    RunAsyncEntry();
                }
                else
                {
                    asyncContinuationReady = false;
                    DeliverAsyncCompletion();
                }
)";
      if (accountsIssuedDeviceWork)
        output << "                program.SetProgramVariable(\""
               << kIssuedDeviceWorkActiveSlot << "\", false);\n"
               << "                object rawIssuedWork = "
                  "program.GetProgramVariable(\""
               << kIssuedDeviceWorkSlot << R"(");
                long issuedWork = rawIssuedWork == null ? 0L : (long)rawIssuedWork;
                if (rawIssuedWork == null)
                {
                    lastAsyncDiagnostic = AsyncDiagnosticMissingCommandState;
                    CompleteAsyncExport(StatusAbiMismatch);
                }
)";
      output << R"(                if (!asyncExportCompletionReady)
                    PumpAsyncCommand();
)";
      if (accountsIssuedDeviceWork)
        output
            << R"(                issuedWork = AddIssuedDeviceWork(issuedWork, issuedTransferDeviceWork);
                int elapsed = ElapsedAsyncMicroseconds(start);
                if (issuedWork > 0L)
                    provider.ChargeDeviceWork(issuedWork);
                provider.EndSlice(elapsed);
)";
      else
        output << "                "
                  "provider.EndSlice(ElapsedAsyncMicroseconds(start));\n";
      output << R"(                if (asyncExportCompletionReady)
                    NotifyAsyncExportCompleted(asyncExportCompletionStatus);
            }
            asyncDriving = false;
        }

        public void _ContinueAsyncCommand()
        {
            if (!asyncRetryScheduled)
                return;
            asyncRetryScheduled = false;
            DriveAsyncCommands();
        }

)";
    } else {
      // Trace records: per delivered continuation (frame, 0 when it was the
      // first Host slice charged to the frame's window or 1 when it followed
      // another one, microseconds of the Udon event), and per exit of the
      // driving loop (frame, Host slices charged to the window, microseconds
      // since the window opened, reason: 1 continuation limit, 2 time budget,
      // 3 nothing ready, 4 adaptive estimate of the next slice exceeds the
      // budget).
      output << R"(        private void TraceAsyncContinuation(double start)
        {
            int word = asyncTraceContinuationWords;
            if (word + 3 > asyncTraceContinuations.Length)
                return;
            asyncTraceContinuations[word] = Time.frameCount;
            asyncTraceContinuations[word + 1] = asyncFrameContinuations > 1 ? 1 : 0;
            asyncTraceContinuations[word + 2] = (int)((Time.realtimeSinceStartupAsDouble - start) * 1000000.0);
            asyncTraceContinuationWords = word + 3;
        }

        private void TraceAsyncWindow(int reason)
        {
            int word = asyncTraceWindowWords;
            if (word + 4 > asyncTraceWindows.Length)
                return;
            asyncTraceWindows[word] = asyncFrame;
            asyncTraceWindows[word + 1] = asyncFrameContinuations;
            asyncTraceWindows[word + 2] = (int)((Time.realtimeSinceStartupAsDouble - asyncFrameStart) * 1000000.0);
            asyncTraceWindows[word + 3] = reason;
            asyncTraceWindowWords = word + 4;
        }

        // The first entry in a frame opens the frame's window. Every Host
        // slice that runs in the frame (an export entry or a continuation)
        // is charged to it, the first one included.
        private void OpenAsyncFrameWindow()
        {
            if (Time.frameCount == asyncFrame)
                return;
            asyncFrame = Time.frameCount;
            asyncFrameContinuations = 0;
            asyncFrameStart = Time.realtimeSinceStartupAsDouble;
            asyncFrameDeadline = asyncFrameStart + asyncFrameBudgetMicroseconds * 0.000001;
        }

        // The only loop that pumps commands. A continuation that is ready
        // in the same Udon event (a Device work slice or a synchronously
        // completed command) resumes here while the frame's budget lasts;
        // otherwise it waits for the next frame. The first Host slice of a
        // frame always runs, so every frame makes progress. An export
        // started from a completion event only requests a pump from the
        // running loop, so the pump never nests.
        private void DriveAsyncCommands()
        {
            if (asyncDriving)
                return;
            asyncDriving = true;
            OpenAsyncFrameWindow();
            while (true)
            {
                double sliceStart = 0.0;
                if (asyncFrameAdaptive)
                    sliceStart = Time.realtimeSinceStartupAsDouble;
                if (asyncContinuationReady)
                {
                    asyncContinuationReady = false;
                    if (asyncFrameContinuations > 0)
                    {
                        int stop = 0;
                        double now = Time.realtimeSinceStartupAsDouble;
                        if (asyncFrameContinuations >= asyncFrameContinuationLimit)
                            stop = 1;
                        else if (now >= asyncFrameDeadline)
                            stop = 2;
                        else if (asyncFrameAdaptive && now + asyncSliceEstimate > asyncFrameDeadline)
                            stop = 4;
                        if (stop != 0)
                        {
                            SendCustomEventDelayedFrames("_ContinueAsyncCommand", 1);
                            if (asyncTraceWindows != null)
                                TraceAsyncWindow(stop);
                            break;
                        }
                    }
                    asyncFrameContinuations = asyncFrameContinuations + 1;
                    DeliverAsyncCompletion();
                    asyncPumpRequested = true;
                }
                if (!asyncPumpRequested)
                {
                    if (asyncTraceWindows != null)
                        TraceAsyncWindow(3);
                    break;
                }
                asyncPumpRequested = false;
                PumpAsyncCommand();
                if (asyncFrameAdaptive)
                {
                    // Running average of one Host slice and its command.
                    double slice = Time.realtimeSinceStartupAsDouble - sliceStart;
                    if (asyncSliceEstimate <= 0.0)
                        asyncSliceEstimate = slice;
                    else
                        asyncSliceEstimate = asyncSliceEstimate + (slice - asyncSliceEstimate) * 0.25;
                }
            }
            asyncDriving = false;
        }

        // Resumes a continuation the previous frame deferred. It is charged
        // to this frame's window like any other continuation.
        public void _ContinueAsyncCommand()
        {
            if (!busy || program == null || pendingAsyncGeneration != generation)
                return;
            asyncContinuationReady = true;
            DriveAsyncCommands();
        }

        // Changes the frame budget at run time. Both limits take the
        // manifest's range (0 to AsyncFrameSettingMaximum); zero resumes one
        // Host slice per frame. The time budget applies from the next
        // frame's window, the continuation limit at once.
        public int TrySetAsyncFrameBudget(int microseconds, int continuations)
        {
            if (microseconds < 0 || microseconds > AsyncFrameSettingMaximum || continuations < 0 || continuations > AsyncFrameSettingMaximum)
                return StatusInvalidArgument;
            asyncFrameBudgetMicroseconds = microseconds;
            asyncFrameContinuationLimit = continuations;
            return StatusSuccess;
        }

        public int GetAsyncFrameBudgetMicroseconds()
        {
            return asyncFrameBudgetMicroseconds;
        }

        public int GetAsyncFrameContinuationLimit()
        {
            return asyncFrameContinuationLimit;
        }

        // Adaptive mode also stops before a slice that the running average
        // of the measured slices predicts would end past the budget.
        public void SetAsyncFrameAdaptive(bool enabled)
        {
            asyncFrameAdaptive = enabled;
            asyncSliceEstimate = 0.0;
        }

        public bool IsAsyncFrameAdaptive()
        {
            return asyncFrameAdaptive;
        }

)";
    }
    output << "        private void CompleteAsyncExportFromProgram()\n"
              "        {\n";
    for (const AsyncExportBinding &binding : asyncExports) {
      output
          << "            if (pendingAsyncExportId == " << binding.id
          << ")\n"
             "            {\n"
          << "                object rawStatus = program.GetProgramVariable(\""
          << escapeString(binding.statusSlot)
          << "\");\n"
             "                if (rawStatus == null)\n"
             "                {\n"
             "                    lastAsyncDiagnostic = "
             "AsyncDiagnosticMissingExportStatus;\n"
             "                    CompleteAsyncExport(StatusAbiMismatch);\n"
             "                    return;\n"
             "                }\n"
             "                int status = (int)rawStatus;\n";
      if (binding.resultType)
        output << "                if (status == StatusSuccess)\n"
                  "                {\n"
               << "                    object rawResult = "
                  "program.GetProgramVariable(\""
               << escapeString(*binding.resultSlot)
               << "\");\n"
                  "                    if (rawResult == null)\n"
                  "                    {\n"
                  "                        lastAsyncDiagnostic = "
                  "AsyncDiagnosticMissingExportResult;\n"
                  "                        "
                  "CompleteAsyncExport(StatusAbiMismatch);\n"
                  "                        return;\n"
                  "                    }\n"
               << "                    last" << binding.publicName
               << "Result = (" << *binding.resultType
               << ")rawResult;\n"
                  "                }\n";
      output << "                CompleteAsyncExport(status);\n"
                "                return;\n"
                "            }\n";
    }
    output << R"(            lastAsyncDiagnostic = AsyncDiagnosticUnknownExport;
            CompleteAsyncExport(StatusAbiMismatch);
        }

        public int GetLastAsyncDiagnostic()
        {
            return lastAsyncDiagnostic;
        }

        private void CompleteAsyncExport(int status)
        {
)";
    if (usesExternalFrameBudget) {
      output << R"(            asyncExportCompletionReady = true;
            asyncExportCompletionStatus = status;
        }

        private void NotifyAsyncExportCompleted(int status)
        {
            asyncExportCompletionReady = false;
            pendingAsyncBudgetProvider = null;
            asyncContinuationReady = false;
            asyncRetryScheduled = false;
)";
      for (const AsyncExportBinding &binding : asyncExports)
        for (const AsyncEntryArgument &argument : binding.entryArguments)
          if (argument.holdsReference())
            output << "            " << argument.field << " = null;\n";
      output << "            asyncEntryReady = false;\n";
    }
    output << R"(            lastAsyncExportId = pendingAsyncExportId;
            lastAsyncStatus = status;
            busy = false;
            UdonSharpBehaviour receiver = pendingAsyncReceiver;
            string completionEvent = pendingAsyncCompletionEvent;
            pendingAsyncReceiver = null;
            pendingAsyncCompletionEvent = null;
            pendingAsyncExportId = 0;
            pendingAsyncGeneration = 0;
            if (receiver != null)
                receiver.SendCustomEvent(completionEvent);
        }
)";
  }
  if (hasAsync || hasPublicOutput) {
    output << R"(
        public override void OnAsyncGpuReadbackComplete(VRCAsyncGPUReadbackRequest request)
        {
)";
    if (usesExternalFrameBudget)
      output << R"(            if (asyncCommandReadbackMode != 0)
            {
                double start = Time.realtimeSinceStartupAsDouble;
                bool notifyObserver = CompleteAsyncCommandReadback(request);
                if (pendingAsyncBudgetProvider != null)
                    pendingAsyncBudgetProvider.ChargeReadback(ElapsedAsyncMicroseconds(start));
                if (notifyObserver && wordReadbackObserver != null)
                    wordReadbackObserver.SendCustomEvent(wordReadbackEvent);
                DriveAsyncCommands();
                return;
            }
)";
    else if (hasAsync)
      output << R"(            if (asyncCommandReadbackMode != 0)
            {
                CompleteAsyncCommandReadback(request);
                DriveAsyncCommands();
                return;
            }
)";
    if (hasPublicOutput) {
      output << R"(            if (!readbackBusy)
                return;
            if (pendingReadbackGeneration != generation)
            {
                readbackBusy = false;
                pendingFloatReadback = null;
                pendingIntReadback = null;
                pendingLongReadback = null;
                pendingReadbackReceiver = null;
                pendingReadbackEvent = null;
                pendingReadbackGeneration = 0;
)";
      if (usesExternalFrameBudget)
        output << "                pendingReadbackBudgetProvider = null;\n";
      output << R"(                return;
            }
)";
      if (usesExternalFrameBudget)
        output << "            double readbackStart = "
                  "Time.realtimeSinceStartupAsDouble;\n";
      output
          << R"(            RenderTexture source = deviceBuffers[pendingReadbackIndex];
            Color32[] pixels = new Color32[source.width * source.height];
            bool success = request.TryGetData(pixels, 0);
            if (success)
            {
                int words = pendingFloatReadback != null ? pendingFloatReadback.Length : pendingIntReadback != null ? pendingIntReadback.Length : pendingLongReadback.Length * 2;
                for (int word = 0; word < words; ++word)
                {
                    int bits = UnpackWord(pixels[word]);
                    if (pendingFloatReadback != null)
                        pendingFloatReadback[word] = System.BitConverter.Int32BitsToSingle(bits);
                    else if (pendingIntReadback != null)
                        pendingIntReadback[word] = bits;
                }
                if (pendingLongReadback != null)
                    for (int element = 0; element < pendingLongReadback.Length; ++element)
                    {
                        long low = (long)UnpackWord(pixels[element * 2]) & 4294967295L;
                        long high = (long)UnpackWord(pixels[element * 2 + 1]) << 32;
                        pendingLongReadback[element] = low | high;
                    }
            }
)";
      if (usesExternalFrameBudget)
        output << R"(            if (pendingReadbackBudgetProvider != null)
                pendingReadbackBudgetProvider.ChargeReadback(ElapsedAsyncMicroseconds(readbackStart));
)";
      output
          << R"(            CompletePublicReadback(success ? StatusSuccess : StatusExecutionFailure);
)";
    } else
      output << "            return;\n";
    output << "        }\n";
  }
  output << "    }\n";
  emitBindingInspector(output, className, exports->size() - asyncExports.size(),
                       asyncExports.size(), buffers ? buffers->size() : 0,
                       publicBuffers, usesExternalFrameBudget);
  output << "}\n";
  output.flush();
  if (!texelFormat || *texelFormat == "rgba8_unorm")
    return source;
  if (*texelFormat != "rgba32_float")
    return invalid("binding source requires a supported Device texel format");
  // Without a Device buffer the binding moves no texels.
  if (!hasBuffers)
    return source;
  return adaptWordTexelTransfers(std::move(source));
}

} // namespace vrc
