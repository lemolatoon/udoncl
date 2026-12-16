include(CMakeFindDependencyMacro)
find_dependency(MLIR CONFIG)

include("${CMAKE_CURRENT_LIST_DIR}/TritonIRTargets.cmake")
target_include_directories(TritonIR SYSTEM INTERFACE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
