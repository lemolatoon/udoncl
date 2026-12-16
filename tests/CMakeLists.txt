find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
option(UDONCL_ENABLE_NATIVE_ONNX_TESTS
  "Run Native Device comparisons with the pinned ONNX Runtime SDK" OFF)
set(UDONCL_TRITON_PYTHON_EXECUTABLE "" CACHE STRING
  "Python interpreter containing the pinned Triton and CPU PyTorch packages")
set(UDONCL_TRITON_WSL_DISTRIBUTION "" CACHE STRING
  "Optional Windows WSL distribution containing the Triton test interpreter")
if(VRC_ENABLE_NATIVE_FRAGMENT_TESTS)
  add_subdirectory(native)
elseif(UDONCL_ENABLE_NATIVE_ONNX_TESTS OR UDONCL_TRITON_PYTHON_EXECUTABLE)
  message(FATAL_ERROR "Native reference tests require VRC_ENABLE_NATIVE_FRAGMENT_TESTS")
endif()
add_test(NAME onnxruntime-test-sdk
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnxruntime_test_sdk.py")
set_tests_properties(onnxruntime-test-sdk PROPERTIES LABELS infrastructure)
if(TARGET TritonIR)
  add_test(NAME triton-parse-ttir
    COMMAND "$<TARGET_FILE:vrc-opt>" "${CMAKE_CURRENT_SOURCE_DIR}/triton/vector_add.ttir")
endif()
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/lit/lit.site.cfg.py.in"
  "${CMAKE_CURRENT_BINARY_DIR}/lit/lit.site.cfg.py"
  @ONLY)
# The official Linux LLVM release archive installs the LLVMFileCheck library
# and its header but not the FileCheck tool. Build the upstream driver of the
# pinned LLVM commit (third_party/llvm-project) against that library; SDKs
# that export FileCheck, such as the Windows SDK, keep their own tool.
if(NOT TARGET FileCheck)
  add_llvm_executable(FileCheck
    "${PROJECT_SOURCE_DIR}/third_party/llvm-project/llvm/utils/FileCheck/FileCheck.cpp")
  target_link_libraries(FileCheck PRIVATE LLVMFileCheck LLVMSupport)
  vrc_configure_target(FileCheck)
endif()
add_test(NAME mlir-lit
  COMMAND "${CMAKE_COMMAND}" -E env
    "UDONCL_LIT_VRC_OPT=$<TARGET_FILE:vrc-opt>"
    "UDONCL_LIT_VRC_TRANSLATE=$<TARGET_FILE:vrc-translate>"
    "UDONCL_LIT_FILECHECK=$<TARGET_FILE:FileCheck>"
    "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_lit.py" -sv
    "${CMAKE_CURRENT_BINARY_DIR}/lit")
add_executable(host-storage-allocation-test
  analysis/host_storage_allocation.cpp)
target_link_libraries(host-storage-allocation-test PRIVATE
  VRCAnalysisHostStorage)
vrc_configure_target(host-storage-allocation-test)
add_test(NAME host-storage-allocation
  COMMAND host-storage-allocation-test)
add_executable(onnx-attention-tile-device-test
  analysis/onnx_attention_tile_device.cpp)
target_include_directories(onnx-attention-tile-device-test PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Conversion/ONNXToUdonHost")
target_link_libraries(onnx-attention-tile-device-test PRIVATE
  VRCONNXToUdonHost VRCConversionDevice VRCTargetHLSL)
vrc_configure_target(onnx-attention-tile-device-test)
add_test(NAME onnx-attention-tile-device
  COMMAND onnx-attention-tile-device-test)
add_executable(artifact-placement-test artifact/placement.cpp)
target_link_libraries(artifact-placement-test PRIVATE VRCDialectArtifact MLIRParser)
vrc_configure_target(artifact-placement-test)
add_test(NAME artifact-placement COMMAND artifact-placement-test)
file(READ
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/matmul_nbits.cl"
  _UDONONNX_TEST_DEVICE_SOURCE)
file(READ
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/gather.cl"
  _UDONONNX_TEST_GATHER_SOURCE)
file(READ
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/unary.cl"
  _UDONONNX_TEST_UNARY_SOURCE)
file(READ
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/reindex.cl"
  _UDONONNX_TEST_REINDEX_SOURCE)
string(APPEND _UDONONNX_TEST_DEVICE_SOURCE
  "\n${_UDONONNX_TEST_GATHER_SOURCE}\n${_UDONONNX_TEST_UNARY_SOURCE}\n${_UDONONNX_TEST_REINDEX_SOURCE}")
string(REPLACE "\\" "\\\\" _UDONONNX_TEST_DEVICE_SOURCE
  "${_UDONONNX_TEST_DEVICE_SOURCE}")
string(REPLACE "\"" "\\\"" _UDONONNX_TEST_DEVICE_SOURCE
  "${_UDONONNX_TEST_DEVICE_SOURCE}")
string(REPLACE "\n" "\\n" _UDONONNX_TEST_DEVICE_SOURCE
  "${_UDONONNX_TEST_DEVICE_SOURCE}")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE
  "${CMAKE_CURRENT_BINARY_DIR}/generated/udononnxoperators_device_source.h"
  "#define UDONONNX_DEVICE_SOURCE \"${_UDONONNX_TEST_DEVICE_SOURCE}\"\n")
set(_UDONBLAS_TEST_DEVICE_SOURCE "")
foreach(_source sgemm.cl sgemv.cl saxpy.cl sdot.cl)
  file(READ
    "${PROJECT_SOURCE_DIR}/libraries/udonblas/device/${_source}"
    _UDONBLAS_TEST_DEVICE_PART)
  string(APPEND _UDONBLAS_TEST_DEVICE_SOURCE
    "${_UDONBLAS_TEST_DEVICE_PART}\n")
endforeach()
string(REPLACE "\\" "\\\\" _UDONBLAS_TEST_DEVICE_SOURCE
  "${_UDONBLAS_TEST_DEVICE_SOURCE}")
string(REPLACE "\"" "\\\"" _UDONBLAS_TEST_DEVICE_SOURCE
  "${_UDONBLAS_TEST_DEVICE_SOURCE}")
string(REPLACE "\n" "\\n" _UDONBLAS_TEST_DEVICE_SOURCE
  "${_UDONBLAS_TEST_DEVICE_SOURCE}")
file(WRITE
  "${CMAKE_CURRENT_BINARY_DIR}/generated/udonblas_device_source.h"
  "#define UDONBLAS_DEVICE_SOURCE \"${_UDONBLAS_TEST_DEVICE_SOURCE}\"\n")
file(WRITE
  "${CMAKE_CURRENT_BINARY_DIR}/generated/udondnn_device_source.h"
  "#define UDONDNN_DEVICE_SOURCE \"udondnn-stream-runtime\"\n")
add_executable(opencl-aot-runtime
  runtime/opencl_aot.c
  "${PROJECT_SOURCE_DIR}/libraries/udonblas/src/udonblas.c"
  "${PROJECT_SOURCE_DIR}/libraries/udondnn/src/udondnn.c"
  "${PROJECT_SOURCE_DIR}/libraries/udonaten/src/udonaten.c"
  "${PROJECT_SOURCE_DIR}/lib/Runtime/OpenCL/OpenCLAOT.c"
  "${PROJECT_SOURCE_DIR}/lib/Runtime/OpenCL/DeviceMemory.c"
  "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src/udononnxruntime.c"
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/src/matmul_nbits.c")
target_compile_features(opencl-aot-runtime PRIVATE c_std_11)
set_target_properties(opencl-aot-runtime PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
target_include_directories(opencl-aot-runtime PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/libraries/udonblas/include"
  "${PROJECT_SOURCE_DIR}/libraries/udondnn/include"
  "${PROJECT_SOURCE_DIR}/libraries/udonaten/include"
  "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/include"
  "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/include"
  "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src"
  "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(opencl-aot-runtime PRIVATE
  CL_TARGET_OPENCL_VERSION=120
  UDONBLAS_AOT_DIRECT_DISPATCH=1
  UDONBLAS_DEVICE_POINTERS=1
  UDONDNN_AOT_LARGE_ONLY=1
  UDONDNN_DEVICE_POINTERS=1
  UDONCL_AOT_RUNTIME_VALIDATION=1
  UDONCL_AOT_ENABLE_DNN=1
  UDONCL_AOT_ENABLE_ONNX=1)
# The included device sources call sin and cos, which live in libm on Unix.
if(NOT WIN32)
  target_link_libraries(opencl-aot-runtime PRIVATE m)
endif()
add_test(NAME opencl-aot-runtime COMMAND opencl-aot-runtime)
add_executable(udontokenizers-runtime
  runtime/udontokenizers.c
  "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/src/udontokenizers.c")
target_compile_features(udontokenizers-runtime PRIVATE c_std_11)
set_target_properties(udontokenizers-runtime PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
target_include_directories(udontokenizers-runtime PRIVATE
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/include")
add_test(NAME udontokenizers-runtime COMMAND udontokenizers-runtime)
if(TARGET VRCOpenCLRuntime)
  add_executable(udonblas-stream-runtime
    runtime/udonblas_stream.c
    "${PROJECT_SOURCE_DIR}/libraries/udonblas/src/udonblas.c")
  target_compile_features(udonblas-stream-runtime PRIVATE c_std_11)
  set_target_properties(udonblas-stream-runtime PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_include_directories(udonblas-stream-runtime PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/libraries/udonblas/include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(udonblas-stream-runtime PRIVATE
    CL_TARGET_OPENCL_VERSION=120)
  target_link_libraries(udonblas-stream-runtime PRIVATE VRCOpenCLRuntime)
  add_test(NAME udonblas-stream-runtime COMMAND udonblas-stream-runtime)

  add_executable(udondnn-stream-runtime
    runtime/udondnn_stream.c
    "${PROJECT_SOURCE_DIR}/libraries/udondnn/src/udondnn.c")
  target_compile_features(udondnn-stream-runtime PRIVATE c_std_11)
  set_target_properties(udondnn-stream-runtime PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_include_directories(udondnn-stream-runtime PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/libraries/udondnn/include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(udondnn-stream-runtime PRIVATE
    CL_TARGET_OPENCL_VERSION=120 UDONDNN_AOT_LARGE_ONLY=1)
  target_link_libraries(udondnn-stream-runtime PRIVATE VRCOpenCLRuntime)
  add_test(NAME udondnn-stream-runtime COMMAND udondnn-stream-runtime)

  # The public UdonONNX session API: behavior on the native runtime, and its
  # signatures pinned to the mirrored ONNX Runtime C API.
  add_executable(udononnx-api
    runtime/udononnx_api.c
    runtime/udononnx_api_conformance.c
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src/udononnxruntime.c")
  target_compile_features(udononnx-api PRIVATE c_std_11)
  set_target_properties(udononnx-api PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_include_directories(udononnx-api PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src")
  target_compile_definitions(udononnx-api PRIVATE
    CL_TARGET_OPENCL_VERSION=120)
  target_link_libraries(udononnx-api PRIVATE VRCOpenCLRuntime)
  add_test(NAME udononnx-api COMMAND udononnx-api)

  add_executable(tinyllama-conversation-input
    runtime/tinyllama_conversation_input.c
    "${PROJECT_SOURCE_DIR}/tests/fixtures/onnx-transformer-tiny/conversation_input.c"
    "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/src/udontokenizers.c")
  target_compile_features(tinyllama-conversation-input PRIVATE c_std_11)
  set_target_properties(tinyllama-conversation-input PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_include_directories(tinyllama-conversation-input PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/tests/fixtures/onnx-transformer-tiny"
    "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/include")
  target_compile_definitions(tinyllama-conversation-input PRIVATE
    CL_TARGET_OPENCL_VERSION=120)
  target_link_libraries(tinyllama-conversation-input PRIVATE VRCOpenCLRuntime)
  add_test(NAME tinyllama-conversation-input
    COMMAND tinyllama-conversation-input)

  # The Conversation Host against a fake UdonONNX session that checks the
  # tensors every run binds.
  add_executable(tinyllama-conversation-host
    runtime/tinyllama_conversation_host.c
    "${PROJECT_SOURCE_DIR}/tests/fixtures/onnx-transformer-tiny/conversation_host.c")
  target_compile_features(tinyllama-conversation-host PRIVATE c_std_11)
  target_include_directories(tinyllama-conversation-host PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/include"
    "${PROJECT_SOURCE_DIR}/tests/fixtures/onnx-transformer-tiny")
  target_compile_definitions(tinyllama-conversation-host PRIVATE
    CL_TARGET_OPENCL_VERSION=120)
  target_link_libraries(tinyllama-conversation-host PRIVATE VRCOpenCLRuntime)
  add_test(NAME tinyllama-conversation-host COMMAND tinyllama-conversation-host)
endif()
add_executable(udononnx-matmul-nbits-kernel
  boundary/udononnx_matmul_nbits.cpp)
target_compile_features(udononnx-matmul-nbits-kernel PRIVATE cxx_std_20)
set_target_properties(udononnx-matmul-nbits-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
# The test requires bit-identical results between the Q4 kernel and its
# references of the same summation order (the K-tiled serial order for one
# split, the documented split-K order otherwise). The Device lowering never
# contracts (all floats are precise), so the native build must not fuse
# multiply-adds either.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  target_compile_options(udononnx-matmul-nbits-kernel PRIVATE /fp:precise)
elseif(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  target_compile_options(udononnx-matmul-nbits-kernel PRIVATE
    /clang:-ffp-contract=off)
else()
  target_compile_options(udononnx-matmul-nbits-kernel PRIVATE
    -ffp-contract=off)
endif()
add_test(NAME udononnx-matmul-nbits-kernel
  COMMAND udononnx-matmul-nbits-kernel)
add_executable(udonblas-arena-sgemm-kernel
  boundary/udonblas_arena_sgemm.cpp)
target_compile_features(udonblas-arena-sgemm-kernel PRIVATE cxx_std_20)
set_target_properties(udonblas-arena-sgemm-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udonblas-arena-sgemm-kernel
  COMMAND udonblas-arena-sgemm-kernel)
add_executable(udononnx-reindex-kernel
  boundary/udononnx_reindex.cpp)
target_compile_features(udononnx-reindex-kernel PRIVATE cxx_std_20)
set_target_properties(udononnx-reindex-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udononnx-reindex-kernel
  COMMAND udononnx-reindex-kernel)
add_executable(udonaten-argmax-kernel
  boundary/udonaten_argmax.cpp)
target_compile_features(udonaten-argmax-kernel PRIVATE cxx_std_20)
set_target_properties(udonaten-argmax-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udonaten-argmax-kernel
  COMMAND udonaten-argmax-kernel)
add_executable(udonaten-normal-kernel
  boundary/udonaten_normal.cpp)
target_compile_features(udonaten-normal-kernel PRIVATE cxx_std_20)
set_target_properties(udonaten-normal-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udonaten-normal-kernel
  COMMAND udonaten-normal-kernel)
add_executable(udondnn-large-convolution-kernel
  boundary/udondnn_large_convolution.cpp)
target_compile_features(udondnn-large-convolution-kernel PRIVATE cxx_std_20)
set_target_properties(udondnn-large-convolution-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udondnn-large-convolution-kernel
  COMMAND udondnn-large-convolution-kernel)
add_executable(udondnn-large-pointwise-kernel
  boundary/udondnn_large_pointwise.cpp)
target_compile_features(udondnn-large-pointwise-kernel PRIVATE cxx_std_20)
set_target_properties(udondnn-large-pointwise-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udondnn-large-pointwise-kernel
  COMMAND udondnn-large-pointwise-kernel)
add_executable(udondnn-large-pooling-kernel
  boundary/udondnn_large_pooling.cpp)
target_compile_features(udondnn-large-pooling-kernel PRIVATE cxx_std_20)
set_target_properties(udondnn-large-pooling-kernel PROPERTIES
  CXX_EXTENSIONS OFF)
add_test(NAME udondnn-large-pooling-kernel
  COMMAND udondnn-large-pooling-kernel)
add_test(NAME dialect-roundtrip
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/dialects/check.py"
    $<TARGET_FILE:vrc-opt>
)

if(TARGET VRCTritonToGather)
  add_test(NAME triton-lower-to-gather
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/triton/lower_to_gather.py"
      "$<TARGET_FILE:vrc-opt>")
endif()
add_test(NAME udon-scalar-codegen
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/codegen/udon.py"
    $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrc-translate>
    "${PROJECT_BINARY_DIR}/tests/udon-scalar"
)
add_test(NAME onnx-rms-norm-device-variant
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/rms_norm_import.py"
    $<TARGET_FILE:vrc-opt>)
add_test(NAME llvm-import
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/recovery/check.py"
    $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
)

# Use tools from the exact SDK that provided the linked libraries, never PATH.
function(vrc_find_test_tool variable tool)
  # Do not retain a tool path from an SDK selected by an earlier configure.
  find_program(vrc_sdk_tool NAMES "${tool}"
    HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  set(${variable} "${vrc_sdk_tool}" PARENT_SCOPE)
endfunction()
vrc_find_test_tool(VRC_TEST_CLANG clang)
vrc_find_test_tool(VRC_TEST_LLVM_LINK llvm-link)
option(UDONCL_TEST_TRITON_PYTHON
  "Test the Triton Python exporter with the selected Python3 interpreter" OFF)
if(UDONCL_TEST_TRITON_PYTHON AND
    (NOT TARGET VRCTritonToGather OR NOT CMAKE_GENERATOR MATCHES "^Ninja"))
  message(FATAL_ERROR "UDONCL_TEST_TRITON_PYTHON requires Triton support and Ninja")
endif()
if(TARGET VRCTritonToGather AND CMAKE_GENERATOR MATCHES "^Ninja")
  add_test(NAME triton-ttir-sdk-consumer
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/cmake_consumer.py"
      --ttir-only --compiler $<TARGET_FILE:vrccl> --opt $<TARGET_FILE:vrc-opt>
      --clang "${VRC_TEST_CLANG}" --llvm-link "${VRC_TEST_LLVM_LINK}"
      --ninja "${CMAKE_MAKE_PROGRAM}")
  if(UDONCL_TEST_TRITON_PYTHON)
    add_test(NAME triton-python-export
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/export_ttir.py")
    add_test(NAME triton-python-sdk-consumer
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/cmake_consumer.py"
        --python "${Python3_EXECUTABLE}"
        --compiler $<TARGET_FILE:vrccl> --opt $<TARGET_FILE:vrc-opt>
        --clang "${VRC_TEST_CLANG}" --llvm-link "${VRC_TEST_LLVM_LINK}"
        --ninja "${CMAKE_MAKE_PROGRAM}")
  endif()
endif()
vrc_find_test_tool(VRC_TEST_LLVM_OPT opt)
vrc_find_test_tool(VRC_TEST_LLI lli)
vrc_find_test_tool(VRC_TEST_MLIR_OPT mlir-opt)
vrc_find_test_tool(VRC_TEST_MLIR_TRANSLATE mlir-translate)
find_file(VRC_TEST_ASYNC_RUNTIME
  NAMES mlir_async_runtime.dll libmlir_async_runtime.so
        libmlir_async_runtime.dylib
  HINTS "${LLVM_TOOLS_BINARY_DIR}" ${LLVM_LIBRARY_DIRS}
  NO_DEFAULT_PATH REQUIRED)
add_test(NAME opencl-frontend-metadata
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/frontend/opencl.py"
    $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_OPT}"
    "${PROJECT_BINARY_DIR}/tests/opencl"
)
add_test(NAME host-to-async-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_to_async.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_to_async.mlir"
)
add_test(NAME static-device-resource-discovery
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resources.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resources.mlir"
)
add_test(NAME static-device-resource-discovery-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resources_invalid.mlir"
)
add_test(NAME static-device-resource-context-plan
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_context_plan.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_context_plan.mlir"
)
add_test(NAME static-device-resource-context-plan-diagnostics
  COMMAND vrc-opt
    --vrc-plan-static-device-resource-context-specialization
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_context_plan_invalid.mlir"
)
add_test(NAME static-allocation-context-specialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_allocation_context_specialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_allocation_context_specialization.mlir"
)
add_test(NAME static-allocation-context-specialization-diagnostics
  COMMAND vrc-opt --vrc-specialize-static-allocation-contexts
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_allocation_context_specialization_invalid.mlir"
)
add_test(NAME static-device-resource-requirements
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_requirements.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_requirements.mlir"
)
add_test(NAME static-device-resource-requirements-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-infer-static-device-resource-requirements --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_requirements_invalid.mlir"
)
add_test(NAME static-device-resource-provenance
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_provenance.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_provenance.mlir"
)
add_test(NAME static-device-resource-provenance-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-propagate-device-resource-provenance --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_provenance_invalid.mlir"
)
add_test(NAME static-device-resource-provenance-missing-discovery
  COMMAND vrc-opt --vrc-propagate-device-resource-provenance
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_provenance_missing_discovery.mlir"
)
add_test(NAME static-device-resource-persistence
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_persistence.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_persistence.mlir"
)
add_test(NAME static-device-resource-persistence-diagnostics
  COMMAND vrc-opt --vrc-analyze-static-device-resource-persistence
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_persistence_invalid.mlir"
)
add_test(NAME static-device-resource-inventory
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_inventory.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_inventory.mlir"
)
add_test(NAME static-device-resource-inventory-diagnostics
  COMMAND vrc-opt --vrc-build-static-device-resource-inventory
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_inventory_invalid.mlir"
)
add_test(NAME static-kernel-bindings
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_kernel_bindings.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_kernel_bindings.mlir"
)
add_test(NAME static-kernel-bindings-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-propagate-device-resource-provenance
    --vrc-resolve-static-kernel-bindings --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_kernel_bindings_invalid.mlir"
)
add_test(NAME static-dispatch-bindings
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_bindings.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_bindings.mlir"
)
add_test(NAME static-dispatch-bindings-diagnostics
  COMMAND vrc-opt --vrc-resolve-static-kernel-bindings --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_bindings_invalid.mlir"
)
add_test(NAME static-transfer-bindings
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_transfer_bindings.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_transfer_bindings.mlir"
)
add_test(NAME static-transfer-bindings-diagnostics
  COMMAND vrc-opt --vrc-resolve-static-transfer-bindings --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_transfer_bindings_invalid.mlir"
)
add_test(NAME static-public-resource-aliases
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_public_resource_aliases.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_public_resource_aliases.mlir"
)
add_test(NAME static-public-resource-aliases-diagnostics
  COMMAND vrc-opt --vrc-resolve-static-public-resource-aliases --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_public_resource_aliases_invalid.mlir"
)
add_test(NAME static-unity-buffer-reconciliation
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_reconciliation.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_reconciliation.mlir"
)
add_test(NAME static-unity-buffer-reconciliation-diagnostics
  COMMAND vrc-opt --vrc-reconcile-static-unity-buffers --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_reconciliation_invalid.mlir"
)
add_test(NAME static-unity-buffer-layout-plan
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_layout_plan.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_layout_plan.mlir"
)
add_test(NAME static-unity-buffer-layout-plan-diagnostics
  COMMAND vrc-opt --vrc-plan-static-unity-buffer-layout --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_buffer_layout_plan_invalid.mlir"
)
add_test(NAME unity-texture-assignment
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/unity_texture_assignment.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/unity_texture_assignment.mlir"
)
add_test(NAME unity-texture-assignment-diagnostics
  COMMAND vrc-opt --vrc-allocate-unity-textures --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/unity_texture_assignment_invalid.mlir"
)
add_test(NAME static-logical-buffer-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_logical_buffer_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_logical_buffer_materialization.mlir"
)
add_test(NAME host-rematerialization-inventory
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_rematerialization_inventory.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_rematerialization_inventory.mlir"
)
add_test(NAME host-backend-literal-exposure
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_backend_literal_exposure.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_backend_literal_exposure.mlir"
)
add_test(NAME literal-materialization-contract
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/literal_materialization_contract.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/literal_materialization_contract.mlir"
)
add_test(NAME host-storage-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_storage_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/host_storage_materialization.mlir"
)
add_test(NAME host-literal-materialization-codegen
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/host_literal_materialization.py"
    $<TARGET_FILE:vrc-opt>
)
add_test(NAME host-literal-resident-allocation
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/host_literal_resident_allocation.py"
    $<TARGET_FILE:vrc-opt>
)
add_test(NAME host-backend-literal-dispatch
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/codegen/host_backend_literal_dispatch.py"
    $<TARGET_FILE:vrc-opt>
)
add_test(NAME static-dispatch-resource-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_resource_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_resource_materialization.mlir"
)
add_test(NAME static-dispatch-resource-materialization-diagnostics
  COMMAND vrc-opt --vrc-materialize-static-dispatch-resources
    --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_dispatch_resource_materialization_invalid.mlir"
)
add_test(NAME static-unity-resource-lowering-readiness
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_resource_lowering_readiness.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_resource_lowering_readiness.mlir"
)
add_test(NAME static-unity-resource-lowering-readiness-diagnostics
  COMMAND vrc-opt --vrc-assess-static-unity-resource-lowering
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_unity_resource_lowering_readiness_invalid.mlir"
)
add_test(NAME static-physical-allocation-specialization-plan
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_specialization_plan.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_specialization_plan.mlir"
)
add_test(NAME static-physical-allocation-specialization-plan-diagnostics
  COMMAND vrc-opt --vrc-plan-static-physical-allocation-specialization
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_specialization_plan_invalid.mlir"
)
add_test(NAME static-physical-allocation-path-specialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_path_specialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_specialization_plan.mlir"
)
add_test(NAME static-physical-allocation-path-specialization-diagnostics
  COMMAND vrc-opt --vrc-specialize-static-physical-allocation-paths
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_path_specialization_invalid.mlir"
)
add_test(NAME static-physical-allocation-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_specialization_plan.mlir"
)
add_test(NAME static-physical-allocation-materialization-diagnostics
  COMMAND vrc-opt --vrc-materialize-static-physical-allocations
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_allocation_materialization_invalid.mlir"
)
add_test(NAME static-physical-resolve-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_resolve_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_physical_resolve_materialization.mlir"
)
add_test(NAME checked-assigned-buffer-resolve-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/checked_assigned_buffer_resolve_lowering.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/checked_assigned_buffer_resolve_lowering.mlir"
)
add_test(NAME fixed-physical-release-materialization
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/fixed_physical_release_materialization.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/fixed_physical_release_materialization.mlir"
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/fixed_physical_release_materialization_generic.mlir"
)
add_test(NAME dead-physical-allocation-fallback-elimination
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/dead_physical_allocation_fallback_elimination.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/dead_physical_allocation_fallback_elimination.mlir"
)
add_test(NAME static-device-resource-switch
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_switch.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_switch.mlir"
)
add_test(NAME static-device-resource-known-control-flow
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_known_control_flow.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_known_control_flow.mlir"
)
add_test(NAME static-device-resource-branch-chain
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_branch_chain.py"
    $<TARGET_FILE:vrc-opt>
)
add_test(NAME static-device-resource-local-cells
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_local_cells.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_local_cells.mlir"
)
add_test(NAME static-device-resource-local-cell-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-propagate-device-resource-provenance --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_local_cells_invalid.mlir"
)
add_test(NAME static-device-resource-global-cells
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_global_cells.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_global_cells.mlir"
)
add_test(NAME static-device-resource-global-cell-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-propagate-device-resource-provenance --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_global_cells_invalid.mlir"
)
add_test(NAME static-cl-mem-array
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_cl_mem_array.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_cl_mem_array.mlir"
)
add_test(NAME static-cl-mem-array-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-propagate-device-resource-provenance --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_cl_mem_array_invalid.mlir"
)
add_test(NAME static-annotated-public-resources
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_annotated_public_resources.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_annotated_public_resources.mlir"
)
add_test(NAME static-annotated-public-resources-diagnostics
  COMMAND vrc-opt --vrc-discover-static-device-resources
    --vrc-infer-static-device-resource-requirements
    --vrc-propagate-device-resource-provenance
    --vrc-classify-annotated-public-device-resources --split-input-file
    --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_annotated_public_resources_invalid.mlir"
)
add_test(NAME static-device-resource-device-memory
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_device_memory.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_device_memory.mlir"
)
add_test(NAME static-device-resource-device-create
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_device_create.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_device_create.mlir"
)
add_test(NAME static-device-resource-buffer-view
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_buffer_view.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_buffer_view.mlir"
)
add_test(NAME static-device-resource-output-cell
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_output_cell.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_output_cell.mlir"
)
add_test(NAME static-device-resource-aggregate-pointer
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_aggregate_pointer.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/static_device_resource_aggregate_pointer.mlir"
)
if(WIN32)
  add_library(native-async-support SHARED frontend/native_async_support.c)
  set_target_properties(native-async-support PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  set(VRC_TEST_NATIVE_ASYNC_SUPPORT $<TARGET_FILE:native-async-support>)
else()
  set(VRC_TEST_NATIVE_ASYNC_SUPPORT "")
endif()
add_test(NAME native-async-coroutine-execution
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/native_async.py"
    $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}"
    "${VRC_TEST_LLVM_OPT}" "${VRC_TEST_LLI}"
    "${VRC_TEST_ASYNC_RUNTIME}"
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/native_async.mlir"
    "${VRC_TEST_NATIVE_ASYNC_SUPPORT}"
)
add_test(NAME llvm-high-level-recovery
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/recovery/raise.py"
    $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}" "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/recovery"
)
add_test(NAME llvm-recovery-diagnostics
  COMMAND vrc-opt --vrc-raise-llvm-to-scalar --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/recovery/invalid.mlir"
)
add_test(NAME llvm-memory-recovery
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/recovery/memory.py"
    $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}" "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/memory"
)
add_test(NAME llvm-memory-diagnostics
  COMMAND vrc-opt --vrc-raise-llvm-memory --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/recovery/memory-invalid.mlir"
)
# One recovered LLVM fixture each, run natively against its original.
foreach(fixture IN ITEMS byte-offset-table two-dimensional-table
                        equality-latch start-latch)
  add_test(NAME llvm-recovery-${fixture}
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/recovery/differential.py"
      $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
      "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}" "${VRC_TEST_CLANG}"
      "${PROJECT_BINARY_DIR}/tests/recovery-${fixture}"
      "${CMAKE_CURRENT_SOURCE_DIR}/recovery/${fixture}.ll"
      "${CMAKE_CURRENT_SOURCE_DIR}/recovery/${fixture}-harness.c")
endforeach()
add_test(NAME host-runtime-lowering
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/host_runtime.py"
    $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrccl>
    "${PROJECT_BINARY_DIR}/tests/host-runtime"
)
add_test(NAME host-device-boundary-diagnostics
  COMMAND vrc-opt --split-input-file --verify-diagnostics
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/invalid.mlir"
)
add_test(NAME c-boundary-example
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/c_example.py"
    $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}" "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/c-boundary"
)
add_test(NAME udononnx-matmul-nbits-q4-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udononnx_matmul_nbits_q4_bundle.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udononnx-matmul-nbits-q4"
)
add_test(NAME udonblas-arena-sgemm-variants-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udonblas_arena_sgemm_variants_bundle.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udonblas-arena-sgemm-variants"
)
add_test(NAME udononnx-gather-block-quantized-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udononnx_gather_block_quantized_bundle.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udononnx-gather-block-quantized"
)
add_test(NAME unity-synthesized-kernel-bundle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/unity_synthesized_dispatch.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/unity-synthesized-kernel"
)
add_test(NAME unity-device-texture-layout
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/device_layout_chain.py"
    $<TARGET_FILE:vrccl> "${PROJECT_BINARY_DIR}/tests/unity-device-texture-layout"
)
set(device_texture_transpose_renderer)
if(TARGET VRCNativeOpenCLRuntime)
  add_executable(device-texture-transpose-runner boundary/device_texture_transpose.cpp)
  target_compile_features(device-texture-transpose-runner PRIVATE cxx_std_20)
  set_target_properties(device-texture-transpose-runner PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(device-texture-transpose-runner PRIVATE VRCNativeOpenCLRuntime)
  set(device_texture_transpose_renderer $<TARGET_FILE:device-texture-transpose-runner>)
endif()
set(device_texture_transpose_triton)
if(TARGET VRCTritonToGather)
  set(device_texture_transpose_triton --triton-optimizer $<TARGET_FILE:vrc-opt>)
endif()
add_test(NAME unity-device-texture-transpose
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/device_texture_transpose.py"
    $<TARGET_FILE:vrccl> "${PROJECT_BINARY_DIR}/tests/unity-device-texture-transpose"
    ${device_texture_transpose_renderer} ${device_texture_transpose_triton}
)
unset(device_texture_transpose_renderer)
unset(device_texture_transpose_triton)
add_test(NAME artifact-checkpoint
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/artifact_checkpoint.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
    $<TARGET_FILE:udoncl-onnx-frontend>
    "${PROJECT_BINARY_DIR}/tests/artifact-checkpoint"
)
set_tests_properties(artifact-checkpoint PROPERTIES TIMEOUT 300)
add_test(NAME unity-device-kernel-derivation
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/unity_device_kernel_derivation.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/unity-device-kernel-derivation"
)
if(TARGET VRCTritonToGather)
  set(triton_output_renderer)
  if(VRC_ENABLE_NATIVE_FRAGMENT_TESTS)
    add_executable(triton-output-runner triton/multi_output_runner.cpp)
    target_compile_features(triton-output-runner PRIVATE cxx_std_20)
    set_target_properties(triton-output-runner PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(triton-output-runner PRIVATE VRCNativeOpenCLRuntime)
    set(triton_output_renderer $<TARGET_FILE:triton-output-runner>)
  endif()
  add_test(NAME triton-multi-output
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/multi_output.py"
      $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrccl>
      "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
      "${PROJECT_BINARY_DIR}/tests/triton-multi-output" ${triton_output_renderer})
  add_test(NAME triton-in-place
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/in_place.py"
      $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrccl>
      "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
      "${PROJECT_BINARY_DIR}/tests/triton-in-place" ${triton_output_renderer})
  set(triton_reduction_sdk)
  if(CMAKE_GENERATOR MATCHES "^Ninja")
    list(APPEND triton_reduction_sdk "${CMAKE_MAKE_PROGRAM}"
      "${PROJECT_SOURCE_DIR}/cmake" "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}")
  endif()
  add_test(NAME triton-long-row-sum-launch
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/long_row_sum_launch.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      "${PROJECT_BINARY_DIR}/tests/triton-long-row-sum-launch" ${triton_reduction_sdk})
  unset(triton_output_renderer)
endif()
add_test(NAME opencl-user-kernel-declarations
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/opencl_user_kernels.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
    "${PROJECT_BINARY_DIR}/tests/opencl-user-kernel-declarations"
)
add_test(NAME large-gather-device-lowering
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/large_gather.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/large-gather"
)
add_test(NAME udondnn-large-pooling-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udondnn_large_pooling.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udondnn-large-pooling"
)
add_test(NAME udondnn-large-convolution-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udondnn_large_convolution.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udondnn-large-convolution"
)
add_test(NAME udondnn-large-pointwise-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udondnn_large_pointwise.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}/tests/udondnn-large-pointwise"
)
add_test(NAME mnist-cnn-native
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/mnist_cnn.py"
    "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/mnist-cnn"
)
add_test(NAME tinyllama-real-onnx-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_real_onnx.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/tinyllama-real-onnx"
)
set_tests_properties(tinyllama-real-onnx-oracle PROPERTIES TIMEOUT 600)

add_test(NAME onnx-oracle-sidecar
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_oracle_sidecar.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/onnx-oracle-sidecar"
)
# The generic ONNX operator cases operator tests build: every builder's
# graph checks and its ONNX Runtime outputs match a NumPy evaluation.
add_test(NAME onnx-op-cases-selftest
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_op_cases.py" --self-test
    "${PROJECT_BINARY_DIR}/tests/onnx-op-cases"
)
add_test(NAME onnx-cpp-lowering
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_cpp_lowering.py"
    $<TARGET_FILE:vrc-opt>
    "${CMAKE_CURRENT_SOURCE_DIR}/frontend/onnx_to_udon_host.mlir"
    $<TARGET_FILE:udoncl-onnx-frontend>
    "${PROJECT_BINARY_DIR}/tests/onnx-cpp-lowering"
)
add_test(NAME tinyllama-real-onnx-frontend
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_onnx_frontend.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/tinyllama-real-onnx-frontend"
    $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(tinyllama-real-onnx-frontend PROPERTIES TIMEOUT 600)
add_test(NAME mnist-unity-reference
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/mnist_reference.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/mnist-unity-reference"
)
set_tests_properties(mnist-unity-reference PROPERTIES
  PASS_REGULAR_EXPRESSION "mnist_reference=written predicted=8 ")
add_test(NAME prebuilt-sdk-installer
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/install_llvm.py"
)
add_test(NAME onnx-mlir-frontend-installer
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/install_onnx_mlir.py"
)
add_test(NAME onnx-mlir-pipeline
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/compile_onnx_mlir.py"
)
add_test(NAME tinyllama-model-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_tinyllama_onnx.py"
)
add_test(NAME tinyllama-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_tinyllama_tokenizer.py"
)
add_test(NAME lfm2-model-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_lfm2_onnx.py"
)
add_test(NAME sd15-vae-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_sd15_vae.py"
)
add_test(NAME sd15-weights-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_sd15_weights.py"
)
add_test(NAME sd-vae-example
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/sd_vae_example.py"
)
add_test(NAME sd-text-encoder-example
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/sd_text_encoder_example.py"
)
add_test(NAME lfm2-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_lfm2_tokenizer.py"
)
add_test(NAME clip-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/fetch_clip_tokenizer.py"
)
add_test(NAME tinyllama-prefill-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/validate_tinyllama_prefill_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-focused-driver
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/tinyllama_focused_driver.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-conversation-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/validate_tinyllama_conversation_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-chat-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/validate_tinyllama_chat_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME lfm2-chat-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/validate_lfm2_chat_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tokenizer-table-compiler
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/compile_tokenizer_tables.py"
)
add_test(NAME byte-level-split-classes
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/byte_level_split_classes.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tokenizer-normalizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tokenizer_normalizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-tokenizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_tokenizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-tokenizer-tables"
)
add_test(NAME lfm2-tokenizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_tokenizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-tables"
)
add_test(NAME tinyllama-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME lfm2-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-normalizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_normalizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-normalizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-normalized-encode-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_normalized_encode_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-normalized-encode-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-words-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_words_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-words-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-end-of-word-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_end_of_word_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-end-of-word-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-post-processor-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_post_processor_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-post-processor-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME clip-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/clip_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/clip-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-padding-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udontokenizers_padding_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-padding-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME lfm2-tokenizer-chat
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_tokenizer_chat.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-chat"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-cmake-byte-level
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udontokenizers_cmake_byte_level.py"
    --root "${PROJECT_SOURCE_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/udontokenizers-cmake-byte-level"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --c-compiler "${CMAKE_C_COMPILER}"
    --udonclc $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(udontokenizers-cmake-byte-level PROPERTIES TIMEOUT 300)
add_test(NAME tinyllama-conversation-text
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_conversation_text.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-conversation-text"
    "${CMAKE_C_COMPILER}"
)
# The minimal TinyLlama chat Host (tests/fixtures/tinyllama-chat) against a fake
# OpenCL and UdonONNX session, with the real tokenizer tables.
add_test(NAME tinyllama-chat-host
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/tinyllama_chat_host.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-chat-host"
    "${CMAKE_C_COMPILER}"
)
# The LFM2 chat Host (examples/lfm2-chat) against a fake OpenCL and UdonONNX
# session with the conv state of the model, the real tokenizer tables and
# the real ArgMax kernel.
add_test(NAME lfm2-chat-host
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_chat_host.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-chat-host"
    "${CMAKE_C_COMPILER}"
)
# Publish each pinned cache entry once before any parallel LFM2 consumers.
add_test(NAME lfm2-prepare-model
  COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/scripts/fetch_lfm2_onnx.py")
set_tests_properties(lfm2-prepare-model PROPERTIES TIMEOUT 1800
  FIXTURES_SETUP lfm2-pinned-model)
add_test(NAME lfm2-prepare-tokenizer
  COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/scripts/fetch_lfm2_tokenizer.py")
set_tests_properties(lfm2-prepare-tokenizer PROPERTIES TIMEOUT 1800
  FIXTURES_SETUP lfm2-pinned-tokenizer)
# The ONNX Runtime chat oracle of the real-model lfm2-chat Unity gate
# (scripts/tinyllama_gates.py), pinned against lfm2_real_onnx.py's reply.
add_test(NAME lfm2-chat-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_chat_oracle_check.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-chat-oracle"
)
set_tests_properties(lfm2-chat-oracle PROPERTIES TIMEOUT 1800
  FIXTURES_REQUIRED "lfm2-pinned-model;lfm2-pinned-tokenizer")
set_tests_properties(lfm2-tokenizer-tables lfm2-tokenizer-oracle
  lfm2-tokenizer-chat udontokenizers-cmake-byte-level lfm2-chat-host
  PROPERTIES FIXTURES_REQUIRED lfm2-pinned-tokenizer)
add_test(NAME water-md-reference
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md_reference.py"
    --header "${PROJECT_SOURCE_DIR}/examples/water-md/water_md.h"
)
set_tests_properties(water-md-reference PROPERTIES TIMEOUT 600)
# The CartPole example's policy (examples/cartpole), trained from its fixed
# seed; the script fails unless ONNX Runtime reproduces the trained logits and
# the policy survives the held-out pushes.
add_test(NAME cartpole-policy
  COMMAND Python3::Interpreter
    "${PROJECT_SOURCE_DIR}/examples/cartpole/train_policy.py"
    --output "${PROJECT_BINARY_DIR}/tests/cartpole-policy"
)
set_tests_properties(cartpole-policy PROPERTIES TIMEOUT 300
  FIXTURES_SETUP cartpole-policy)
# The CartPole example built as a user CMake project on that policy, the
# members of its generated binding, and the U# exhibit's calls into it.
add_test(NAME cartpole-example-unity-library
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/cartpole_example.py"
    --model "${PROJECT_BINARY_DIR}/tests/cartpole-policy/cartpole.onnx"
    --output "${PROJECT_BINARY_DIR}/tests/cartpole-example"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --compiler $<TARGET_FILE:vrccl>
    --optimizer $<TARGET_FILE:vrc-opt>
    --frontend $<TARGET_FILE:udoncl-onnx-frontend>
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(cartpole-example-unity-library PROPERTIES TIMEOUT 1800
  FIXTURES_REQUIRED cartpole-policy)
add_test(NAME build-parallelism
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/parallel.py"
)
add_test(NAME repository-line-endings
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/line_endings.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME format-script-batches
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/format_script.py"
)
add_test(NAME commit-validation-service
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/precheck_service.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precheck-triton-sdk
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/precheck_triton_sdk.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precommit-unity-menus
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/precommit_unity_menus.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precommit-lifecycle-cleanup
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/precommit_lifecycle_cleanup.py"
    "${PROJECT_SOURCE_DIR}"
)
set_tests_properties(precommit-lifecycle-cleanup PROPERTIES TIMEOUT 300)
add_test(NAME unity-device-fixture-staging
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/unity_device_fixtures.py"
)
set_tests_properties(unity-device-fixture-staging PROPERTIES LABELS infrastructure)
add_test(NAME commit-validation-cleanup
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/precheck_cleanup.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-gate-script
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/tinyllama_gates.py"
    "${PROJECT_SOURCE_DIR}"
)
set_tests_properties(tinyllama-gate-script PROPERTIES TIMEOUT 120)
add_test(NAME onnx-q4-assigned-buffer-component
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_q4_component.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/onnx-q4-component"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(onnx-q4-assigned-buffer-component PROPERTIES TIMEOUT 120)
add_test(NAME onnx-rms-assigned-buffer-component
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_rms_component.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/onnx-rms-component"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(onnx-rms-assigned-buffer-component PROPERTIES TIMEOUT 120)
add_test(NAME onnx-transpose-assigned-buffer-component
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_transpose_component.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/onnx-transpose-component"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(onnx-transpose-assigned-buffer-component PROPERTIES TIMEOUT 120)
add_test(NAME onnx-session-bindings
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_session_bindings.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/onnx-session-bindings"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(onnx-session-bindings PROPERTIES TIMEOUT 300)
add_test(NAME onnx-user-kernel
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/onnx_user_kernel.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/onnx-user-kernel"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(onnx-user-kernel PROPERTIES TIMEOUT 300)
add_test(NAME static-initialization-artifact
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/static_initialization.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/static-initialization"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(static-initialization-artifact PROPERTIES TIMEOUT 180)
add_test(NAME public-buffers
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/public_buffers.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/public-buffers"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(public-buffers PROPERTIES TIMEOUT 300)
add_test(NAME host-buffer-plan
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_buffer_plan.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/host-buffer-plan"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(host-buffer-plan PROPERTIES TIMEOUT 300)
add_test(NAME host-annotations
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_annotations.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-annotations"
)
set_tests_properties(host-annotations PROPERTIES TIMEOUT 120)
add_test(NAME host-libc
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_libc.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-libc"
)
set_tests_properties(host-libc PROPERTIES TIMEOUT 120)
add_test(NAME host-narrow-integers
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_narrow_integers.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-narrow-integers"
)
set_tests_properties(host-narrow-integers PROPERTIES TIMEOUT 120)
add_test(NAME host-bulk-memory
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_bulk_memory.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-bulk-memory"
)
set_tests_properties(host-bulk-memory PROPERTIES TIMEOUT 120)
add_test(NAME host-typed-heaps
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_typed_heaps.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-typed-heaps"
)
set_tests_properties(host-typed-heaps PROPERTIES TIMEOUT 300)
add_test(NAME host-variadics
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_variadics.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-variadics"
)
set_tests_properties(host-variadics PROPERTIES TIMEOUT 120)
add_test(NAME host-noinline
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_noinline.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-noinline"
)
set_tests_properties(host-noinline PROPERTIES TIMEOUT 120)
add_test(NAME host-function-pointers
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_function_pointers.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-function-pointers"
)
set_tests_properties(host-function-pointers PROPERTIES TIMEOUT 120)
add_test(NAME host-link-libraries
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_link_libraries.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/hll"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(host-link-libraries PROPERTIES TIMEOUT 300)
# UdonLibC: the behavior of its Picolibc code, compiled natively with the
# UdonLibC configuration, and a Unity library that links it through the
# installed package.
include("${PROJECT_SOURCE_DIR}/libraries/udonlibc/UdonLibCSources.cmake")
set(udonlibc_native_arguments)
foreach(source IN LISTS UDONLIBC_PICOLIBC_SOURCES)
  list(APPEND udonlibc_native_arguments --source "${source}")
endforeach()
foreach(source IN LISTS UDONLIBC_SOURCES)
  list(APPEND udonlibc_native_arguments --udonlibc-source "${source}")
endforeach()
foreach(source IN LISTS UDONLIBC_PICOLIBC_WRAPPER_SOURCES)
  list(APPEND udonlibc_native_arguments --picolibc-wrapper-source "${source}")
endforeach()
foreach(include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  list(APPEND udonlibc_native_arguments --include "${include}")
endforeach()
foreach(include IN LISTS UDONLIBC_PICOLIBC_PRIVATE_INCLUDE_DIRECTORIES)
  list(APPEND udonlibc_native_arguments --private-include "${include}")
endforeach()
foreach(definition IN LISTS UDONLIBC_COMPILE_DEFINITIONS)
  list(APPEND udonlibc_native_arguments --definition "${definition}")
endforeach()
foreach(source IN LISTS UDONLIBC_HEAP_SOURCES)
  list(APPEND udonlibc_native_arguments --heap-source "${source}")
endforeach()
foreach(source IN LISTS UDONLIBC_STDIO_BUFFER_SOURCES)
  list(APPEND udonlibc_native_arguments --stdio-buffer-source "${source}")
endforeach()
foreach(source IN LISTS UDONLIBC_STDIO_DEBUGLOG_SOURCES)
  list(APPEND udonlibc_native_arguments --stdio-debuglog-source "${source}")
endforeach()
add_test(NAME udonlibc-native
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_native.py"
    --clang "${VRC_TEST_CLANG}"
    --root "${PROJECT_SOURCE_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-native"
    ${udonlibc_native_arguments}
)
set_tests_properties(udonlibc-native PROPERTIES TIMEOUT 120)
# The printf family in Udon: Host C linked with the UdonLibC link libraries
# and run with the Udon assembly interpreter.
set(udonlibc_printf_arguments)
foreach(include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  list(APPEND udonlibc_printf_arguments
       --udonlibc-include "${PROJECT_SOURCE_DIR}/${include}")
endforeach()
foreach(definition IN LISTS UDONLIBC_COMPILE_DEFINITIONS)
  list(APPEND udonlibc_printf_arguments --definition "${definition}")
endforeach()
list(APPEND udonlibc_printf_arguments --link-library
     "${PROJECT_BINARY_DIR}/libraries/udonlibc/udonlibc.mlirbc")
foreach(stubs IN LISTS UDONLIBC_EXTERN_STUBS)
  get_filename_component(stubs_name "${stubs}" NAME_WE)
  list(APPEND udonlibc_printf_arguments --link-library
       "${PROJECT_BINARY_DIR}/libraries/udonlibc/udonlibc-${stubs_name}.mlirbc")
endforeach()
# The Byte heap test also measures a placed buffer with UdonLibC's strlen.
add_test(NAME host-byte-heap
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_byte_heap.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-byte-heap"
    ${udonlibc_printf_arguments}
)
set_tests_properties(host-byte-heap PROPERTIES TIMEOUT 120)
# Out-of-line functions called on several buffers, cloned per combination of
# the objects they reach so that the buffers are placed in the typed heaps.
add_test(NAME host-object-clones
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_object_clones.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-object-clones"
    ${udonlibc_printf_arguments}
)
set_tests_properties(host-object-clones PROPERTIES TIMEOUT 300)
# Once-allocations of a constant size as static objects of the typed heaps,
# next to allocations that stay in UdonLibC's nano-malloc.
add_test(NAME host-once-allocations
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/host_once_allocations.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-once-allocations"
    ${udonlibc_printf_arguments}
)
set_tests_properties(host-once-allocations PROPERTIES TIMEOUT 300)
add_test(NAME udonlibc-printf
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_printf.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-printf"
    ${udonlibc_printf_arguments}
)
set_tests_properties(udonlibc-printf PROPERTIES TIMEOUT 600)
# Constant-format printf calls expanded into the UdonLibC output primitives,
# compared with the generic path of the same Host C.
add_test(NAME udonlibc-printf-expand
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_printf_expand.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-printf-expand"
    ${udonlibc_printf_arguments}
)
set_tests_properties(udonlibc-printf-expand PROPERTIES TIMEOUT 600)
# qsort, qsort_r and bsearch in Udon with constant comparators, which are
# specialized, and with a comparator chosen at run time.
add_test(NAME udonlibc-sort
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_sort.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-sort"
    ${udonlibc_printf_arguments}
)
set_tests_properties(udonlibc-sort PROPERTIES TIMEOUT 600)
# User streams (FDEV_SETUP_STREAM, fdevopen) in Udon next to the standard
# streams and the constant-format printf expansion.
add_test(NAME udonlibc-streams
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_streams.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-streams"
    ${udonlibc_printf_arguments}
)
set_tests_properties(udonlibc-streams PROPERTIES TIMEOUT 600)
add_test(NAME udonlibc-cmake-package
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonlibc_package.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/ulc"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(udonlibc-cmake-package PROPERTIES TIMEOUT 300)
# UdonHostUtils: the behavior of its C sources, compiled natively, and a
# Unity library that links it through the installed package.
include("${PROJECT_SOURCE_DIR}/libraries/udonhostutils/UdonHostUtilsSources.cmake")
set(udonhostutils_native_arguments)
foreach(source IN LISTS UDONHOSTUTILS_SOURCES)
  list(APPEND udonhostutils_native_arguments --source "${source}")
endforeach()
foreach(include IN LISTS UDONHOSTUTILS_INCLUDE_DIRECTORIES)
  list(APPEND udonhostutils_native_arguments --include "${include}")
endforeach()
add_test(NAME udonhostutils-native
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonhostutils_native.py"
    --clang "${VRC_TEST_CLANG}"
    --root "${PROJECT_SOURCE_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/udonhostutils-native"
    ${udonhostutils_native_arguments}
)
set_tests_properties(udonhostutils-native PROPERTIES TIMEOUT 120)
add_test(NAME udonhostutils-cmake-package
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/udonhostutils_package.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/uhu"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(udonhostutils-cmake-package PROPERTIES TIMEOUT 300)
add_test(NAME cmake-package-consumer
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/cmake_package.py"
    --source "${PROJECT_SOURCE_DIR}/examples/hello-kernel"
    --output "${PROJECT_BINARY_DIR}/tests/cmake-package"
    --project-build "${PROJECT_BINARY_DIR}"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(cmake-package-consumer PROPERTIES TIMEOUT 300
  FIXTURES_SETUP cmake-package-artifacts)
add_test(NAME generated-package-examples
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/build/package_examples.py")
add_test(NAME cmake-finalized-artifact
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/cmake_finalized_artifact.py"
    --output "${PROJECT_BINARY_DIR}/tests/cmake-finalized-artifact"
    --project-build "${PROJECT_BINARY_DIR}"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
)
set_tests_properties(cmake-finalized-artifact PROPERTIES TIMEOUT 300)
# The real LFM2 chat example (examples/lfm2-chat, q4 model, 32768 tokens)
# built against the installed SDK through Udon assembly.
add_test(NAME lfm2-chat-unity-library
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/build/lfm2_chat_unity_library.py"
    --root "${PROJECT_SOURCE_DIR}"
    --project-build "${PROJECT_BINARY_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/lfm2-chat-unity-library"
    --cmake "${CMAKE_COMMAND}"
    --generator "${CMAKE_GENERATOR}"
    --make-program "${CMAKE_MAKE_PROGRAM}"
    --clang "${VRC_TEST_CLANG}"
    --llvm-link "${VRC_TEST_LLVM_LINK}"
    --onnx-frontend $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(lfm2-chat-unity-library PROPERTIES TIMEOUT 2400
  FIXTURES_REQUIRED "lfm2-pinned-model;lfm2-pinned-tokenizer")

if(VRC_ENABLE_NATIVE_FRAGMENT_TESTS)
  if(NOT WIN32)
    find_package(Vulkan REQUIRED)
    find_program(VRC_GLSLANG_VALIDATOR glslangValidator REQUIRED)
  endif()
  add_test(NAME native-fragment-execution
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/native_fragment.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/native-fragment")
  set_tests_properties(native-fragment-execution PROPERTIES TIMEOUT 600)
  add_test(NAME opencl-host-execution
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/opencl_host.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/opencl-host")
  set_tests_properties(opencl-host-execution PROPERTIES TIMEOUT 600)
  add_test(NAME md-crystal-execution
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/md_crystal.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/md-crystal")
  set_tests_properties(md-crystal-execution PROPERTIES TIMEOUT 600)
  add_test(NAME udonblas-device-execution
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udonblas_device.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/udonblas-device")
  set_tests_properties(udonblas-device-execution PROPERTIES TIMEOUT 600)
  add_test(NAME udondnn-device-execution
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/boundary/udondnn_device.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/udondnn-device")
  set_tests_properties(udondnn-device-execution PROPERTIES TIMEOUT 600)
  add_executable(synthesized-gather-kernel boundary/synthesized_gather.cpp)
  target_compile_features(synthesized-gather-kernel PRIVATE cxx_std_20)
  set_target_properties(synthesized-gather-kernel PROPERTIES
    CXX_EXTENSIONS OFF)
  target_link_libraries(synthesized-gather-kernel PRIVATE
    VRCNativeOpenCLRuntime)
  add_test(NAME synthesized-gather-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/synthesized_gather.py"
      $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
      $<TARGET_FILE:synthesized-gather-kernel>
      "${PROJECT_BINARY_DIR}/tests/synthesized-gather")
  set_tests_properties(synthesized-gather-execution PROPERTIES TIMEOUT 600)
  add_executable(opencl-user-kernel-runner
    boundary/opencl_user_kernel_execution.cpp)
  target_compile_features(opencl-user-kernel-runner PRIVATE cxx_std_20)
  set_target_properties(opencl-user-kernel-runner PROPERTIES
    CXX_EXTENSIONS OFF)
  target_link_libraries(opencl-user-kernel-runner PRIVATE
    VRCNativeOpenCLRuntime)
  add_test(NAME opencl-user-kernel-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/opencl_user_kernel_execution.py"
      --cmake "${CMAKE_COMMAND}"
      --generator "${CMAKE_GENERATOR}"
      --make-program "${CMAKE_MAKE_PROGRAM}"
      --compiler $<TARGET_FILE:vrccl>
      --clang "${VRC_TEST_CLANG}"
      --llvm-link "${VRC_TEST_LLVM_LINK}"
      --runner $<TARGET_FILE:opencl-user-kernel-runner>
      --output "${PROJECT_BINARY_DIR}/tests/opencl-user-kernel-execution")
  set_tests_properties(opencl-user-kernel-execution PROPERTIES TIMEOUT 600)
  # The water MD example's Device kernels: built as a Unity library through
  # the package, then run on the native renderer against the NumPy reference.
  add_executable(water-md-runner boundary/water_md_runner.cpp)
  target_compile_features(water-md-runner PRIVATE cxx_std_20)
  set_target_properties(water-md-runner PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(water-md-runner PRIVATE VRCNativeOpenCLRuntime)
  add_test(NAME water-md-unity-library
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md.py" build
      --cmake "${CMAKE_COMMAND}"
      --generator "${CMAKE_GENERATOR}"
      --make-program "${CMAKE_MAKE_PROGRAM}"
      --compiler $<TARGET_FILE:vrccl>
      --clang "${VRC_TEST_CLANG}"
      --llvm-link "${VRC_TEST_LLVM_LINK}"
      --output "${PROJECT_BINARY_DIR}/tests/water-md")
  set_tests_properties(water-md-unity-library PROPERTIES TIMEOUT 1800
    FIXTURES_SETUP water-md-artifact)
  add_test(NAME water-md-kernels
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md.py" kernels
      --runner $<TARGET_FILE:water-md-runner>
      --output "${PROJECT_BINARY_DIR}/tests/water-md")
  set_tests_properties(water-md-kernels PROPERTIES TIMEOUT 1800
    FIXTURES_REQUIRED water-md-artifact)
  add_test(NAME water-md-dynamics
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md.py" dynamics
      --runner $<TARGET_FILE:water-md-runner>
      --output "${PROJECT_BINARY_DIR}/tests/water-md")
  set_tests_properties(water-md-dynamics PROPERTIES TIMEOUT 1800
    FIXTURES_REQUIRED water-md-artifact)
  # The water MD example itself: its Unity library through the package to
  # Udon Assembly, then its Host C linked natively over an OpenCL API that
  # draws the artifact's kernel shaders on the native renderer.
  add_executable(water-md-host-runner boundary/water_md_host_runner.cpp
    "${PROJECT_SOURCE_DIR}/examples/water-md/host.c")
  target_compile_features(water-md-host-runner PRIVATE cxx_std_20)
  set_target_properties(water-md-host-runner PROPERTIES
    CXX_EXTENSIONS OFF C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_include_directories(water-md-host-runner PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(water-md-host-runner PRIVATE VRCNativeOpenCLRuntime)
  add_test(NAME water-md-example-unity-library
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md_host.py" build
      --cmake "${CMAKE_COMMAND}"
      --generator "${CMAKE_GENERATOR}"
      --make-program "${CMAKE_MAKE_PROGRAM}"
      --compiler $<TARGET_FILE:vrccl>
      --clang "${VRC_TEST_CLANG}"
      --llvm-link "${VRC_TEST_LLVM_LINK}"
      --output "${PROJECT_BINARY_DIR}/tests/water-md-example")
  set_tests_properties(water-md-example-unity-library PROPERTIES TIMEOUT 1800
    FIXTURES_SETUP water-md-example-artifact)
  add_test(NAME vpm-package
    COMMAND Python3::Interpreter
      "${PROJECT_SOURCE_DIR}/scripts/package_example_artifacts.py"
      --build-dir "${PROJECT_BINARY_DIR}")
  set_tests_properties(vpm-package PROPERTIES TIMEOUT 300
    FIXTURES_REQUIRED "cmake-package-artifacts;water-md-example-artifact")
  add_test(NAME water-md-host
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md_host.py" host
      --runner $<TARGET_FILE:water-md-host-runner>
      --kernel-runner $<TARGET_FILE:water-md-runner>
      --output "${PROJECT_BINARY_DIR}/tests/water-md-example")
  set_tests_properties(water-md-host PROPERTIES TIMEOUT 1800
    FIXTURES_REQUIRED water-md-example-artifact)
  # Long runs of the Host: the default target holds the ice block, and a
  # heated corner leaves the far cells ice.
  add_test(NAME water-md-ice-holds
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md_host.py" host
      --runner $<TARGET_FILE:water-md-host-runner>
      --kernel-runner $<TARGET_FILE:water-md-runner>
      --check ice_holds
      --output "${PROJECT_BINARY_DIR}/tests/water-md-example")
  set_tests_properties(water-md-ice-holds PROPERTIES TIMEOUT 3600
    FIXTURES_REQUIRED water-md-example-artifact)
  # At the default gravity and friction the melted block slumps and spreads
  # over the floor.
  add_test(NAME water-md-liquid-slumps
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/water_md_host.py" host
      --runner $<TARGET_FILE:water-md-host-runner>
      --kernel-runner $<TARGET_FILE:water-md-runner>
      --check liquid_slumps
      --output "${PROJECT_BINARY_DIR}/tests/water-md-example")
  set_tests_properties(water-md-liquid-slumps PROPERTIES TIMEOUT 1800
    FIXTURES_REQUIRED water-md-example-artifact)
  # Check that the Water MD Package Sample uses the generated binding API.
  add_test(NAME water-md-sample
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/build/validate_water_md_sample.py"
      "${PROJECT_SOURCE_DIR}"
      "${PROJECT_BINARY_DIR}/tests/water-md-example/unity/udoncl/water-md-unity-library/artifact")
  set_tests_properties(water-md-sample PROPERTIES TIMEOUT 300
    FIXTURES_REQUIRED water-md-example-artifact)
  # Minimal Host C programs of Host lowering bugs (tests/build/host_lowering):
  # each builds as a Unity library through the package, and the same Host C,
  # linked natively, runs over an OpenCL API that draws the artifact's kernel
  # shaders on the native renderer.
  foreach(case IN ITEMS two_buffers constant_table constant_rows
                        equality_latch clear_kernel buffer_helper two_rows
                        kernel_names)
    string(REPLACE "_" "-" name "host-lowering-${case}")
    add_executable(${name}-runner boundary/host_lowering_runner.cpp
      "${CMAKE_CURRENT_SOURCE_DIR}/build/host_lowering/${case}.c")
    target_compile_features(${name}-runner PRIVATE cxx_std_20)
    set_target_properties(${name}-runner PROPERTIES
      CXX_EXTENSIONS OFF C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
    target_include_directories(${name}-runner PRIVATE
      "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
      "${PROJECT_SOURCE_DIR}/include")
    target_link_libraries(${name}-runner PRIVATE VRCNativeOpenCLRuntime)
    add_test(NAME ${name}
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/host_lowering.py" ${case}
        --cmake "${CMAKE_COMMAND}"
        --generator "${CMAKE_GENERATOR}"
        --make-program "${CMAKE_MAKE_PROGRAM}"
        --compiler $<TARGET_FILE:vrccl>
        --clang "${VRC_TEST_CLANG}"
        --llvm-link "${VRC_TEST_LLVM_LINK}"
        --runner $<TARGET_FILE:${name}-runner>
        --output "${PROJECT_BINARY_DIR}/tests/${name}")
    set_tests_properties(${name} PROPERTIES TIMEOUT 1200)
  endforeach()
  add_executable(raw-word-texel-kernel boundary/raw_word_texel.cpp)
  target_compile_features(raw-word-texel-kernel PRIVATE cxx_std_20)
  set_target_properties(raw-word-texel-kernel PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(raw-word-texel-kernel PRIVATE VRCNativeOpenCLRuntime)
  add_test(NAME raw-word-texel-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/raw_word_texel.py"
      $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
      $<TARGET_FILE:raw-word-texel-kernel>
      "${PROJECT_BINARY_DIR}/tests/raw-word-texel")
  set_tests_properties(raw-word-texel-execution PROPERTIES TIMEOUT 600)
  # Four-word RGBA32 signed-integer texels; the D3D11 renderer supports them.
  if(WIN32)
    add_executable(word-texel-kernel boundary/word_texel.cpp)
    target_compile_features(word-texel-kernel PRIVATE cxx_std_20)
    set_target_properties(word-texel-kernel PROPERTIES CXX_EXTENSIONS OFF)
    target_link_libraries(word-texel-kernel PRIVATE VRCNativeOpenCLRuntime)
    add_test(NAME word-texel-execution
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/word_texel.py"
        $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}"
        $<TARGET_FILE:word-texel-kernel>
        "${PROJECT_BINARY_DIR}/tests/word-texel")
    set_tests_properties(word-texel-execution PROPERTIES TIMEOUT 1800)
    # A user kernel whose word lanes take different branches, built as a
    # Unity library with rgba32_float texels and checked against the CPU.
    add_executable(word-texel-lane-merge-runner
      boundary/word_texel_lane_merge.cpp)
    target_compile_features(word-texel-lane-merge-runner PRIVATE cxx_std_20)
    set_target_properties(word-texel-lane-merge-runner PROPERTIES
      CXX_EXTENSIONS OFF)
    target_link_libraries(word-texel-lane-merge-runner PRIVATE
      VRCNativeOpenCLRuntime)
    add_test(NAME word-texel-lane-merge-execution
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/word_texel_lane_merge.py"
        --cmake "${CMAKE_COMMAND}"
        --generator "${CMAKE_GENERATOR}"
        --make-program "${CMAKE_MAKE_PROGRAM}"
        --compiler $<TARGET_FILE:vrccl>
        --clang "${VRC_TEST_CLANG}"
        --llvm-link "${VRC_TEST_LLVM_LINK}"
        --runner $<TARGET_FILE:word-texel-lane-merge-runner>
        --output "${PROJECT_BINARY_DIR}/tests/word-texel-lane-merge")
    set_tests_properties(word-texel-lane-merge-execution PROPERTIES
      TIMEOUT 600)
  endif()
  if(WIN32)
    # Hand-written HLSL kernels: the D3D11 renderer compiles them directly.
    add_executable(native-resident-memory boundary/native_resident_memory.cpp)
    target_compile_features(native-resident-memory PRIVATE cxx_std_20)
    set_target_properties(native-resident-memory PROPERTIES
      CXX_EXTENSIONS OFF)
    target_link_libraries(native-resident-memory PRIVATE
      VRCNativeOpenCLRuntime)
    add_test(NAME native-resident-memory
      COMMAND $<TARGET_FILE:native-resident-memory>
        "${PROJECT_BINARY_DIR}/tests/native-resident-memory")
    set_tests_properties(native-resident-memory PROPERTIES TIMEOUT 300)
  endif()
  add_executable(onnx-fusion-kernels boundary/onnx_fusion.cpp)
  target_compile_features(onnx-fusion-kernels PRIVATE cxx_std_20)
  set_target_properties(onnx-fusion-kernels PROPERTIES CXX_EXTENSIONS OFF)
  target_link_libraries(onnx-fusion-kernels PRIVATE VRCNativeOpenCLRuntime)
  add_test(NAME onnx-fusion-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_fusion.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> "${VRC_TEST_CLANG}"
      $<TARGET_FILE:onnx-fusion-kernels>
      "${PROJECT_BINARY_DIR}/tests/onnx-fusion")
  set_tests_properties(onnx-fusion-execution PROPERTIES TIMEOUT 600)
  # The bounded decoder fixture run as the generated Host dispatches it,
  # against ONNX Runtime.
  add_executable(onnx-host-trace boundary/onnx_host_trace.cpp)
  target_compile_features(onnx-host-trace PRIVATE cxx_std_20)
  set_target_properties(onnx-host-trace PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(onnx-host-trace PRIVATE /fp:precise)
  endif()
  target_link_libraries(onnx-host-trace PRIVATE VRCNativeOpenCLRuntime)
  if(TARGET TritonIR)
    add_test(NAME triton-masked-vector-add-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/masked_vector_add_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-masked-vector-add-execution")
    add_test(NAME triton-row-sum-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/row_sum_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-row-sum-execution")
    add_test(NAME triton-long-row-sum-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/long_row_sum_execution.py"
        $<TARGET_FILE:vrc-opt> "${PROJECT_BINARY_DIR}/tests/triton-long-row-sum-execution"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:onnx-host-trace>)
    add_test(NAME triton-dot-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/dot_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-dot-execution")
    add_test(NAME triton-tiled-dot-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/tiled_dot_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-tiled-dot-execution")
    add_test(NAME triton-tensor-view-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/tensor_view_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-tensor-view-execution")
    add_test(NAME triton-indirect-gather-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/indirect_gather_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-indirect-gather-execution")
  endif()
  if(WIN32 AND TARGET VRCTritonToGather)
    add_test(NAME triton-lfm2-argmax-execution
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/triton/lfm2_argmax_execution.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt> $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/triton-lfm2-argmax")
  endif()
  # The Device libraries an ONNX Host dispatches, compiled and linked as
  # udoncl_add_device_library does for a Unity artifact
  # (_udoncl_compile_source_target in cmake/UdonCLConfig.cmake): one module
  # in the runner's directory (or its parent, for a multi-config
  # generator), from which onnx_native_harness.py imports the HLSL
  # of every library kernel a Host dispatches, as udonclc does for Unity.
  if(WIN32)
    file(GLOB onnx_trace_device_sources CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/libraries/udonblas/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udondnn/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udonaten/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/*.cl")
    list(SORT onnx_trace_device_sources)
    set(onnx_trace_device_objects)
    set(onnx_trace_device_directory
      "${CMAKE_CURRENT_BINARY_DIR}/onnx-host-trace-device")
    foreach(source IN LISTS onnx_trace_device_sources)
      cmake_path(GET source PARENT_PATH library)
      cmake_path(GET library PARENT_PATH library)
      cmake_path(GET library FILENAME library)
      cmake_path(GET source STEM stem)
      set(object "${onnx_trace_device_directory}/${library}-${stem}.bc")
      add_custom_command(
        OUTPUT "${object}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${onnx_trace_device_directory}"
        COMMAND "${VRC_TEST_CLANG}" -target spir-unknown-unknown -x cl
          -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone
          -fomit-frame-pointer -ffp-contract=off -emit-llvm -c "${source}"
          -o "${object}"
        DEPENDS "${source}"
        COMMENT "Compiling Device library source ${source}"
        VERBATIM)
      list(APPEND onnx_trace_device_objects "${object}")
    endforeach()
    add_custom_command(
      OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/onnx-host-trace-device.bc"
      COMMAND "${VRC_TEST_LLVM_LINK}" ${onnx_trace_device_objects}
        -o "${CMAKE_CURRENT_BINARY_DIR}/onnx-host-trace-device.bc"
      DEPENDS ${onnx_trace_device_objects}
      COMMENT "Linking the Device libraries of onnx-host-trace"
      VERBATIM)
    add_custom_target(onnx-host-trace-device DEPENDS
      "${CMAKE_CURRENT_BINARY_DIR}/onnx-host-trace-device.bc")
    add_dependencies(onnx-host-trace onnx-host-trace-device)
    # Hand-written HLSL kernels: the D3D11 renderer compiles them directly.
    add_test(NAME onnx-trace-resident
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_trace_resident.py"
        $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/onnx-trace-resident")
    set_tests_properties(onnx-trace-resident PROPERTIES TIMEOUT 600)
    # Library kernels drawn from the HLSL Unity gets for them, against
    # their CPU builds and ONNX Runtime.
    add_test(NAME onnx-trace-library-kernels
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_trace_library_kernels.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
        $<TARGET_FILE:udoncl-onnx-frontend>
        $<TARGET_FILE:onnx-host-trace>
        "${PROJECT_BINARY_DIR}/tests/onnx-trace-library-kernels")
    set_tests_properties(onnx-trace-library-kernels PROPERTIES TIMEOUT 900)
    add_test(NAME onnx-tiled-attention-execution
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_tiled_attention.py"
        $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
        $<TARGET_FILE:udoncl-onnx-frontend>
        $<TARGET_FILE:onnx-host-trace> "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
        "${PROJECT_BINARY_DIR}/tests/onnx-tiled-attention")
    set_tests_properties(onnx-tiled-attention-execution PROPERTIES TIMEOUT 900)
  endif()
  # Natively compiled Host C programs with UdonONNX sessions
  # (boundary/onnx_native_host.h): the UdonONNX runtime, the OpenCL AOT
  # runtime and the Host libraries over replayed model files.
  add_library(onnx-native-host STATIC
    boundary/onnx_native_host.cpp
    boundary/onnx_native_normal.c
    "${PROJECT_SOURCE_DIR}/lib/Runtime/OpenCL/OpenCLAOT.c"
    "${PROJECT_SOURCE_DIR}/lib/Runtime/OpenCL/DeviceMemory.c"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src/udononnxruntime.c"
    "${PROJECT_SOURCE_DIR}/libraries/udonblas/src/udonblas.c"
    "${PROJECT_SOURCE_DIR}/libraries/udondnn/src/udondnn.c"
    "${PROJECT_SOURCE_DIR}/libraries/udonaten/src/udonaten.c"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/src/matmul_nbits.c")
  target_compile_features(onnx-native-host PUBLIC cxx_std_20)
  set_target_properties(onnx-native-host PROPERTIES
    CXX_EXTENSIONS OFF C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(onnx-native-host PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>)
  endif()
  target_include_directories(onnx-native-host PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/boundary"
    "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/libraries/udonblas/include"
    "${PROJECT_SOURCE_DIR}/libraries/udondnn/include"
    "${PROJECT_SOURCE_DIR}/libraries/udonaten/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/include"
    "${PROJECT_SOURCE_DIR}/libraries/udononnxruntime/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(onnx-native-host PUBLIC
    CL_TARGET_OPENCL_VERSION=120
    UDONBLAS_AOT_DIRECT_DISPATCH=1
    UDONBLAS_DEVICE_POINTERS=1
    UDONDNN_AOT_LARGE_ONLY=1
    UDONDNN_DEVICE_POINTERS=1
    UDONCL_AOT_RUNTIME_VALIDATION=1
    UDONCL_AOT_ENABLE_DNN=1
    UDONCL_AOT_ENABLE_ONNX=1)
  target_link_libraries(onnx-native-host PUBLIC VRCNativeOpenCLRuntime)
  if(NOT WIN32)
    target_link_libraries(onnx-native-host PUBLIC m)
  endif()
  add_executable(onnx-native-sessions runtime/onnx_native_sessions.c)
  set_target_properties(onnx-native-sessions PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
  target_link_libraries(onnx-native-sessions PRIVATE onnx-native-host)
  # Two models of one Host, found by name and chained, natively against
  # ONNX Runtime.
  add_test(NAME onnx-native-sessions
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_native_sessions.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      $<TARGET_FILE:onnx-native-sessions>
      "${PROJECT_BINARY_DIR}/tests/onnx-native-sessions")
  set_tests_properties(onnx-native-sessions PROPERTIES TIMEOUT 600)
  # The SD 1.5 pipeline of examples/sd/native_pipeline, natively, when the
  # CLIP tokenizer files are given. It needs the SD weights and the GPU, so
  # run_pipeline.py runs it and no test does.
  set(UDONCL_SD_TOKENIZER_DIRECTORY "" CACHE PATH
    "CLIP tokenizer files (scripts/fetch_clip_tokenizer.py): builds sd-pipeline-native")
  if(UDONCL_SD_TOKENIZER_DIRECTORY)
    set(_sd_tokenizer "${CMAKE_CURRENT_BINARY_DIR}/sd-pipeline-tokenizer")
    add_custom_command(
      OUTPUT "${_sd_tokenizer}/clip_tokenizer.c"
             "${_sd_tokenizer}/clip_tokenizer.h"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_sd_tokenizer}"
      COMMAND "${Python3_EXECUTABLE}"
              "${PROJECT_SOURCE_DIR}/scripts/compile_tokenizer_tables.py"
              "${UDONCL_SD_TOKENIZER_DIRECTORY}" --output "${_sd_tokenizer}"
              --symbol clip_tokenizer
      DEPENDS "${PROJECT_SOURCE_DIR}/scripts/compile_tokenizer_tables.py"
              "${UDONCL_SD_TOKENIZER_DIRECTORY}/tokenizer.json"
      VERBATIM)
    add_executable(sd-pipeline-native
      "${PROJECT_SOURCE_DIR}/examples/sd/native_pipeline/sd_pipeline.c"
      "${PROJECT_SOURCE_DIR}/examples/sd/native_pipeline/sd_pipeline_main.c"
      "${_sd_tokenizer}/clip_tokenizer.c"
      "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/src/udontokenizers.c")
    set_target_properties(sd-pipeline-native PROPERTIES
      C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
    target_include_directories(sd-pipeline-native PRIVATE
      "${_sd_tokenizer}"
      "${PROJECT_SOURCE_DIR}/libraries/udontokenizers/include")
    target_link_libraries(sd-pipeline-native PRIVATE onnx-native-host)
  endif()
  add_test(NAME onnx-bounded-kv-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_bounded_kv.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-bounded-kv")
  set_tests_properties(onnx-bounded-kv-execution PROPERTIES TIMEOUT 900)
  # Small graphs of the ONNX Runtime contrib operators of the LFM2 decoder,
  # rewritten into supported operators and run natively against ONNX
  # Runtime.
  add_test(NAME onnx-contrib-rewrites-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_contrib_rewrites.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-contrib-rewrites")
  set_tests_properties(onnx-contrib-rewrites-execution PROPERTIES TIMEOUT 900)
  # Single Conv graphs: the ones the Device convolution kernel computes
  # are run natively against ONNX Runtime.
  add_test(NAME onnx-conv-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_conv.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-conv")
  set_tests_properties(onnx-conv-execution PROPERTIES TIMEOUT 600)
  # LayerNormalization, InstanceNormalization and exported GroupNorm, with
  # rows in one and in two passes, against ONNX Runtime.
  add_test(NAME onnx-normalization-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_normalization.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-normalization")
  set_tests_properties(onnx-normalization-execution PROPERTIES TIMEOUT 900)
  # Nearest Resize by integer factors, up to the largest Device buffer,
  # against ONNX Runtime, and the rejected variants.
  add_test(NAME onnx-resize-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_resize.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-resize")
  set_tests_properties(onnx-resize-execution PROPERTIES TIMEOUT 900)
  # MatMuls beyond the arena SGEMM kernels (outputs, K, broadcast batches)
  # against ONNX Runtime.
  add_test(NAME onnx-matmul-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_matmul.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-matmul")
  set_tests_properties(onnx-matmul-execution PROPERTIES TIMEOUT 900)
  # Div as a synthesized per-element node against ONNX Runtime.
  add_test(NAME onnx-div-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_div.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-div")
  set_tests_properties(onnx-div-execution PROPERTIES TIMEOUT 600)
  # DequantizeLinear of constant int8/uint8 tensors as a synthesized
  # per-element node, fused into the weight reads of its readers, against
  # ONNX Runtime; the unsupported variants are rejected.
  add_test(NAME onnx-dequantize-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_dequantize.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-dequantize")
  set_tests_properties(onnx-dequantize-execution PROPERTIES TIMEOUT 600)
  # Erf as a synthesized per-element node against ONNX Runtime.
  add_test(NAME onnx-erf-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_erf.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-erf")
  set_tests_properties(onnx-erf-execution PROPERTIES TIMEOUT 600)
  # Gemm (transposes, alpha, beta and every bias broadcast) through
  # udoncl-decompose-onnx-gemm against ONNX Runtime.
  add_test(NAME onnx-gemm-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_gemm.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-gemm")
  set_tests_properties(onnx-gemm-execution PROPERTIES TIMEOUT 600)
  # ReduceMean (opsets 13 and 18) as a synthesized row reduction against
  # ONNX Runtime; the unsupported variants are rejected.
  add_test(NAME onnx-reduce-mean-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_reduce_mean.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-reduce-mean")
  set_tests_properties(onnx-reduce-mean-execution PROPERTIES TIMEOUT 600)
  # The per-element primitives of a decomposed normalization (Sub, Pow,
  # Sqrt) as synthesized nodes against ONNX Runtime.
  add_test(NAME onnx-elementwise-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_elementwise.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-elementwise")
  set_tests_properties(onnx-elementwise-execution PROPERTIES TIMEOUT 600)
  # Graph outputs that are graph inputs or repeat an output are copied into
  # their bound buffers.
  add_test(NAME onnx-graph-outputs-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_graph_outputs.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-graph-outputs")
  set_tests_properties(onnx-graph-outputs-execution PROPERTIES TIMEOUT 600)
  # Attention scores beyond one Device buffer, computed in head chunks by
  # udoncl-split-onnx-oversized-batched-products, against ONNX Runtime.
  add_test(NAME onnx-attention-split-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_attention_split.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-attention-split")
  set_tests_properties(onnx-attention-split-execution PROPERTIES TIMEOUT 1800)
  # A Gather beyond the library kernel as a synthesized re-indexing node.
  add_test(NAME onnx-gather-execution
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/onnx_gather.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${PROJECT_BINARY_DIR}/tests/onnx-gather")
  set_tests_properties(onnx-gather-execution PROPERTIES TIMEOUT 600)
  # The trained CartPole policy (Gemm, Relu, Gemm) compiled as an ONNX Host
  # library and run natively against the ONNX Runtime logits and actions of
  # its training report, an exact logit tie included.
  add_test(NAME cartpole-native
    COMMAND Python3::Interpreter
      "${PROJECT_SOURCE_DIR}/examples/cartpole/check_native.py"
      --model "${PROJECT_BINARY_DIR}/tests/cartpole-policy/cartpole.onnx"
      --report "${PROJECT_BINARY_DIR}/tests/cartpole-policy/report.json"
      --compiler $<TARGET_FILE:vrccl>
      --optimizer $<TARGET_FILE:vrc-opt>
      --frontend $<TARGET_FILE:udoncl-onnx-frontend>
      --runner $<TARGET_FILE:onnx-host-trace>
      --output "${PROJECT_BINARY_DIR}/tests/cartpole-native")
  set_tests_properties(cartpole-native PROPERTIES TIMEOUT 600
    FIXTURES_REQUIRED cartpole-policy)
  # The real LFM2.5-1.2B-JP q4 graph, compiled by udoncl_add_onnx_host_library
  # for a 32768-token conversation, decoding the ORT oracle reply one token
  # per run natively against ONNX Runtime.
  add_test(NAME lfm2-real-onnx-native
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/boundary/lfm2_real_onnx.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      $<TARGET_FILE:udoncl-onnx-frontend>
      $<TARGET_FILE:onnx-host-trace>
      "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
      "${CMAKE_COMMAND}" "${CMAKE_MAKE_PROGRAM}"
      "${PROJECT_BINARY_DIR}/tests/lfm2-real-onnx")
  set_tests_properties(lfm2-real-onnx-native PROPERTIES TIMEOUT 2400
    FIXTURES_REQUIRED lfm2-pinned-model)
endif()
