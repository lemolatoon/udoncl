set(triton_source_include "${UDONCL_TRITON_SOURCE_DIR}/include")
set(triton_generated_include "${CMAKE_CURRENT_BINARY_DIR}/include")
include_directories("${triton_source_include}" "${triton_generated_include}")
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})

# Adapt the upstream dialect target to the same MLIR package as UdonCL.
function(add_triton_library target)
  cmake_parse_arguments(PARSE_ARGV 1 triton "" "" "DEPENDS;LINK_LIBS")
  add_library(${target} STATIC ${triton_UNPARSED_ARGUMENTS})
  add_dependencies(${target} ${triton_DEPENDS})
  target_link_libraries(${target} ${triton_LINK_LIBS}
    MLIRControlFlowDialect MLIRLLVMDialect MLIRTensorDialect MLIRUBDialect)
  target_include_directories(${target} PUBLIC
    "$<BUILD_INTERFACE:${triton_source_include}>"
    "$<BUILD_INTERFACE:${triton_generated_include}>"
    "$<INSTALL_INTERFACE:include>")
  target_include_directories(${target} SYSTEM PUBLIC
    "$<BUILD_INTERFACE:${MLIR_INCLUDE_DIRS}>"
    "$<BUILD_INTERFACE:${LLVM_INCLUDE_DIRS}>")
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  # Triton and ONNX both generate a global helper with this name. Give the
  # Triton copy its own name so both dialects can link into udoncl-opt.
  target_compile_definitions(${target} PRIVATE
    populateWithGenerated=populateTritonWithGenerated)
  target_compile_features(${target} PUBLIC cxx_std_20)
  llvm_update_compile_flags(${target})
  if(MSVC)
    target_compile_options(${target} PRIVATE /utf-8)
  endif()
endfunction()

add_subdirectory("${triton_source_include}/triton/Dialect/Triton/IR" "include/triton/Dialect/Triton/IR")
add_subdirectory("${UDONCL_TRITON_SOURCE_DIR}/lib/Dialect/Triton/IR" "lib/Dialect/Triton/IR")
