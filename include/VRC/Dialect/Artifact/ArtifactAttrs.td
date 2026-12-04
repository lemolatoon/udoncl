#ifndef VRC_ARTIFACT_ATTRS
#define VRC_ARTIFACT_ATTRS

include "VRC/Dialect/Artifact/ArtifactDialect.td"
include "mlir/IR/EnumAttr.td"

def Artifact_AsyncBudgetMode : I32EnumAttr<"AsyncBudgetMode",
    "Ownership of async frame budget scheduling", [
      I32EnumAttrCase<"Local", 0, "local">,
      I32EnumAttrCase<"Extern", 1, "extern">
    ]> {
  let cppNamespace = "::vrc::artifact";
  let genSpecializedAttr = 0;
}

def Artifact_AsyncBudgetModeAttr :
    EnumAttr<Artifact_Dialect, Artifact_AsyncBudgetMode, "async_budget_mode">;

#endif
