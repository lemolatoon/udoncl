include "VRC/Dialect/Artifact/ArtifactAttrs.td"
include "mlir/IR/SymbolInterfaces.td"

class Artifact_Op<string mnemonic, list<Trait> traits = []>
    : Op<Artifact_Dialect, mnemonic, traits>;

class Artifact_Phase<string mnemonic>
    : Artifact_Op<mnemonic,
                  [IsolatedFromAbove, SymbolTable, SingleBlock, NoTerminator]> {
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

def Artifact_LinkedOp : Artifact_Phase<"linked"> {
  let summary = "Linked UdonHL Host, optional VRCGPU Device and package";
}

def Artifact_FinalizedOp : Artifact_Phase<"finalized"> {
  let summary = "Finalized UdonAsm Host, optional VRCGPU Device and package";
}

def Artifact_PackageOp : Artifact_Op<"package",
    [ParentOneOf<["LinkedOp", "FinalizedOp"]>, SingleBlock, NoTerminator]> {
  let summary = "Program ABI, resources and static data packaging records";
  let arguments = (ins OptionalAttr<StrAttr>:$public_abi_fingerprint,
                       OptionalAttr<DictionaryAttr>:$options,
                       OptionalAttr<Artifact_AsyncBudgetModeAttr>:$async_budget_mode);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

class Artifact_Record<string mnemonic>
    : Artifact_Op<mnemonic, [HasParent<"PackageOp">]>;

class Artifact_NamedRecord<string mnemonic> : Artifact_Record<mnemonic> {
  let arguments = (ins StrAttr:$name, OptionalAttr<DictionaryAttr>:$fields);
  let hasVerifier = 1;
}

class Artifact_NumberedRecord<string mnemonic> : Artifact_Record<mnemonic> {
  let arguments = (ins I64Attr:$id, OptionalAttr<DictionaryAttr>:$fields);
  let hasVerifier = 1;
}

def Artifact_ExportOp : Artifact_NamedRecord<"export"> {
  let summary = "Public Host export and its ABI fields";
}

def Artifact_BufferOp : Artifact_NumberedRecord<"buffer"> {
  let summary = "Device buffer and its binding and layout fields";
}

def Artifact_DispatchOp : Artifact_NumberedRecord<"dispatch"> {
  let summary = "Dispatch site or material and its binding fields";
}

def Artifact_CaptureOp : Artifact_NumberedRecord<"capture"> {
  let summary = "An explicitly selected dispatch capture";
}

def Artifact_ModelOp : Artifact_NamedRecord<"model"> {
  let summary = "Source model and its provenance";
}

def Artifact_ResourceOp : Artifact_Record<"resource"> {
  let summary = "A named resource at a portable artifact-relative path";
  let arguments = (ins StrAttr:$name, StrAttr:$kind, StrAttr:$path,
                       OptionalAttr<I64Attr>:$byte_length,
                       OptionalAttr<AnyAttr>:$data,
                       OptionalAttr<DictionaryAttr>:$fields);
  let hasVerifier = 1;
}

def Artifact_StaticTensorOp : Artifact_Record<"static_tensor"> {
  let summary = "Immutable tensor contract and its source model or data resource";
  let arguments = (ins I64Attr:$id, StrAttr:$name, I64Attr:$byte_length,
                       OptionalAttr<StrAttr>:$resource,
                       OptionalAttr<StrAttr>:$model,
                       OptionalAttr<I64Attr>:$source_id,
                       OptionalAttr<AnyAttr>:$data,
                       OptionalAttr<DictionaryAttr>:$fields);
  let hasVerifier = 1;
}

def Artifact_ShardOp : Artifact_Record<"shard"> {
  let summary = "A planned output shard";
  let arguments = (ins I64Attr:$index, StrAttr:$path, I64Attr:$byte_length);
  let hasVerifier = 1;
}

def Artifact_PlacementOp : Artifact_Record<"placement"> {
  let summary = "A consecutive range of a static tensor stored in a shard";
  let arguments = (ins I64Attr:$tensor_id, I64Attr:$shard_index,
                       I64Attr:$tensor_offset, I64Attr:$shard_offset,
                       I64Attr:$byte_length);
  let hasVerifier = 1;
}
