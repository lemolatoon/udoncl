add_mlir_dialect_library(VRCDialectArtifact DISABLE_INSTALL ArtifactDialect.cpp ArtifactPasses.cpp
  DEPENDS VRCArtifactIncGen
  LINK_LIBS PUBLIC MLIRIR MLIRPass)
vrc_configure_target(VRCDialectArtifact)
