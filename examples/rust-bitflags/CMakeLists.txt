cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_rust_bitflags LANGUAGES NONE)

get_filename_component(_udoncl_source "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(UDONCL_BUILD_DIR "${_udoncl_source}/build/udoncl" CACHE PATH
    "Build directory containing the UdonCL tools")
find_program(UDONCLC_EXECUTABLE NAMES udonclc
  HINTS "${UDONCL_BUILD_DIR}/tools/vrccl" REQUIRED)
find_program(UDONCL_OPT_EXECUTABLE NAMES udoncl-opt
  HINTS "${UDONCL_BUILD_DIR}/tools/vrc-opt" REQUIRED)
find_program(UDONCL_TRANSLATE_EXECUTABLE NAMES udoncl-translate
  HINTS "${UDONCL_BUILD_DIR}/tools/vrc-translate" REQUIRED)
find_program(CARGO_EXECUTABLE NAMES cargo REQUIRED)
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

set(_manifest "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")
set(_llvm_ir "${CMAKE_CURRENT_BINARY_DIR}/rust-bitflags.ll")
set(_cargo_driver "${CMAKE_CURRENT_SOURCE_DIR}/build_cargo_ir.py")
add_custom_command(
  OUTPUT "${_llvm_ir}"
  COMMAND Python3::Interpreter "${_cargo_driver}"
          --cargo "${CARGO_EXECUTABLE}" --manifest "${_manifest}"
          --output "${_llvm_ir}"
  DEPENDS "${_cargo_driver}" "${CARGO_EXECUTABLE}" "${_manifest}"
          "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/lib.rs"
  COMMENT "Building LLVM IR from the Rust bitflags crate"
  VERBATIM)

set(_llvm_mlir "${CMAKE_CURRENT_BINARY_DIR}/rust-llvm.mlir")
set(_raised_mlir "${CMAKE_CURRENT_BINARY_DIR}/rust-raised.mlir")
set(_annotated_mlir "${CMAKE_CURRENT_BINARY_DIR}/rust-annotated.mlir")
set(_host_mlir "${CMAKE_CURRENT_BINARY_DIR}/rust-host.mlir")
set(_annotate "${CMAKE_CURRENT_SOURCE_DIR}/AnnotateRustHost.cmake")
add_custom_command(
  OUTPUT "${_host_mlir}"
  BYPRODUCTS "${_llvm_mlir}" "${_raised_mlir}" "${_annotated_mlir}"
  COMMAND "${UDONCL_TRANSLATE_EXECUTABLE}" --import-llvm "${_llvm_ir}"
          -o "${_llvm_mlir}"
  COMMAND "${UDONCL_OPT_EXECUTABLE}" "--symbol-privatize=exclude=toggle_mode"
          --symbol-dce --vrc-raise-llvm-to-scalar=portable-i32-bitwise
          "${_llvm_mlir}" -o "${_raised_mlir}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_raised_mlir}" "-DOUTPUT=${_annotated_mlir}"
          -P "${_annotate}"
  COMMAND "${UDONCL_OPT_EXECUTABLE}" --vrc-attach-host-annotations
          "${_annotated_mlir}" -o "${_host_mlir}"
  DEPENDS "${_llvm_ir}" "${_annotate}"
          "${UDONCL_OPT_EXECUTABLE}" "${UDONCL_TRANSLATE_EXECUTABLE}"
  COMMENT "Recovering the typed UdonCL Host from Rust LLVM IR"
  VERBATIM)

set(_artifact "${CMAKE_CURRENT_BINARY_DIR}/artifact")
set(_compile_library "${_udoncl_source}/cmake/UdonCLCompileUnityLibrary.cmake")
set(_bundle_outputs "${_artifact}/host.uasm" "${_artifact}/manifest.json"
                    "${_artifact}/binding.cs" "${_artifact}/display.shader")
add_custom_command(
  OUTPUT ${_bundle_outputs}
  COMMAND "${CMAKE_COMMAND}"
          "-DUDONCL_COMPILER=${UDONCLC_EXECUTABLE}"
          "-DUDONCL_HOST_MLIR=${_host_mlir}"
          "-DUDONCL_OUTPUT_DIRECTORY=${_artifact}"
          "-DUDONCL_BUILD_ROOT=${CMAKE_BINARY_DIR}"
          -DUDONCL_RUNTIME_VALIDATION=ON
          -P "${_compile_library}"
  DEPENDS "${_host_mlir}" "${UDONCLC_EXECUTABLE}" "${_compile_library}"
  COMMENT "Exporting the Rust bitflags Unity artifact"
  VERBATIM)
add_custom_target(rust-bitflags-unity-library DEPENDS ${_bundle_outputs})
set_property(TARGET rust-bitflags-unity-library PROPERTY UDONCL_ARTIFACT_DIRECTORY
             "${_artifact}")
