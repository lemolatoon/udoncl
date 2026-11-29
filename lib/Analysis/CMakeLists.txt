add_mlir_library(VRCAnalysisHostStorage DISABLE_INSTALL
  HostGlobalAccesses.cpp
  HostStorageAllocation.cpp
  HostStorageLiveness.cpp
  HostEvaluator.cpp
  HostPointsTo.cpp
  LINK_LIBS PUBLIC VRCDialectUdonHL VRCDialectVRC MLIRArithDialect
    MLIRAnalysis MLIRControlFlowDialect MLIRFuncDialect MLIRIR
    MLIRMemRefDialect MLIRSideEffectInterfaces)
vrc_configure_target(VRCAnalysisHostStorage)
