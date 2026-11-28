add_mlir_library(VRCLLVMToHighLevelMLIR DISABLE_INSTALL
  Import.cpp
  FrontendMetadata.cpp
  FunctionPointerFlow.cpp
  LinkHostLibraries.cpp
  LowerHostFunctionPointers.cpp
  LowerHostVariadics.cpp
  RewriteIntrinsicsToLibcalls.cpp
  ExpandConstantFormatPrintf.cpp
  ExpandScalarIntrinsics.cpp
  FoldUnreachableBranches.cpp
  RaiseLLVMToScalar.cpp
  RaiseLLVMMemory.cpp
  RaiseLLVMRawMemory.cpp
  SpecializeHostFunctionPointerArguments.cpp
  ZeroPoisonCallArguments.cpp
  DEPENDS VRCRecoveryPassIncGen
  LINK_LIBS PUBLIC
    VRCDialectVRC
    VRCDialectUdonHL
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRControlFlowToSCF
    MLIRDLTIDialect
    MLIRFuncDialect
    MLIRLLVMDialect
    MLIRLLVMIRToLLVMTranslation
    MLIRMathDialect
    MLIRGPUDialect
    MLIRMemRefDialect
    MLIRParser
    MLIRPass
    MLIRSCFDialect
    MLIRTargetLLVMIRImport
    MLIRTransforms
    MLIRTransformUtils
)
vrc_configure_target(VRCLLVMToHighLevelMLIR)
