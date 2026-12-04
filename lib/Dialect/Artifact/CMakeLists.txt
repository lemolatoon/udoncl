add_mlir_dialect_library(VRCDialectArtifact DISABLE_INSTALL ArtifactDialect.cpp
  DEPENDS VRCArtifactIncGen
  LINK_LIBS PUBLIC MLIRIR)
vrc_configure_target(VRCDialectArtifact)
