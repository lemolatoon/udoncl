add_mlir_library(VRCTritonToGather DISABLE_INSTALL
  LinalgGather.cpp
  TritonToGather.cpp
  TritonDot.cpp
  TritonRowReduction.cpp
  TritonTensorView.cpp
  LINK_LIBS PUBLIC TritonIR VRCDialectVRCGPU MLIRGPUDialect MLIRSCFDialect
    MLIRArithDialect MLIRFuncDialect MLIRLinalgDialect MLIRLinalgTransforms
    MLIRMathDialect MLIRMemRefDialect MLIRPass MLIRTensorDialect
    MLIRTransformUtils MLIRVectorDialect
)
vrc_configure_target(VRCTritonToGather)
