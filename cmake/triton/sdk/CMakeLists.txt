cmake_minimum_required(VERSION 3.30)
project(udoncl_triton_sdk LANGUAGES C CXX)

file(READ "${CMAKE_CURRENT_LIST_DIR}/../../triton-lock.json" triton_lock)
string(JSON VRC_LLVM_VERSION GET "${triton_lock}" llvm_version)
include("${CMAKE_CURRENT_LIST_DIR}/../../VRCFindLLVM.cmake")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/.." triton-ir)

install(TARGETS TritonIR EXPORT TritonIRTargets ARCHIVE DESTINATION lib)
install(EXPORT TritonIRTargets DESTINATION lib/cmake/UdonCLTriton)
install(FILES UdonCLTritonConfig.cmake DESTINATION lib/cmake/UdonCLTriton)
install(DIRECTORY "${UDONCL_TRITON_SOURCE_DIR}/include/triton/Dialect/Triton/IR/"
  DESTINATION include/triton/Dialect/Triton/IR
  FILES_MATCHING PATTERN "*.h" PATTERN "*.td")
install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/triton-ir/include/triton/Dialect/Triton/IR/"
  DESTINATION include/triton/Dialect/Triton/IR
  FILES_MATCHING PATTERN "*.h.inc")
install(FILES "${UDONCL_TRITON_SOURCE_DIR}/LICENSE"
  DESTINATION share/licenses/UdonCLTriton)
