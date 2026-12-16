find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
add_test(NAME repository-test-layout
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/test_layout.py")
set_tests_properties(repository-test-layout PROPERTIES LABELS infrastructure)
option(UDONCL_ENABLE_NATIVE_ONNX_TESTS
  "Run Native Device comparisons with the pinned ONNX Runtime SDK" OFF)
option(UDONCL_ENABLE_LFM2_LOGIT_ORACLE
  "Compare the full pinned LFM2 decoder logits with CPU ONNX Runtime" OFF)
set(UDONCL_TRITON_PYTHON_EXECUTABLE "" CACHE STRING
  "Python interpreter containing the pinned Triton and CPU PyTorch packages")
set(UDONCL_TRITON_WSL_DISTRIBUTION "" CACHE STRING
  "Optional Windows WSL distribution containing the Triton test interpreter")
if(VRC_ENABLE_NATIVE_FRAGMENT_TESTS)
  add_subdirectory(native)
  add_test(NAME native-sdk-artifact
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/native_sdk_artifact.py"
      "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/native-sdk-artifact")
  set_tests_properties(native-sdk-artifact PROPERTIES
    LABELS infrastructure TIMEOUT 300)
elseif(UDONCL_ENABLE_NATIVE_ONNX_TESTS OR UDONCL_TRITON_PYTHON_EXECUTABLE)
  message(FATAL_ERROR "Native reference tests require VRC_ENABLE_NATIVE_FRAGMENT_TESTS")
endif()
add_test(NAME onnxruntime-test-sdk
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnxruntime_test_sdk.py")
set_tests_properties(onnxruntime-test-sdk PROPERTIES LABELS infrastructure)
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
add_executable(artifact-placement-test infrastructure/artifact_placement.cpp)
target_link_libraries(artifact-placement-test PRIVATE VRCDialectArtifact MLIRParser)
vrc_configure_target(artifact-placement-test)
add_test(NAME artifact-placement COMMAND artifact-placement-test)
set_tests_properties(artifact-placement PROPERTIES LABELS infrastructure)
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
  infrastructure/runtime/opencl_aot.c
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
  infrastructure/runtime/udontokenizers.c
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
    infrastructure/runtime/udonblas_stream.c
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
    infrastructure/runtime/udondnn_stream.c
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
    infrastructure/runtime/udononnx_api.c
    infrastructure/runtime/udononnx_api_conformance.c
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

endif()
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
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/cmake_consumer.py"
      --ttir-only --compiler $<TARGET_FILE:vrccl> --opt $<TARGET_FILE:vrc-opt>
      --clang "${VRC_TEST_CLANG}" --llvm-link "${VRC_TEST_LLVM_LINK}"
      --ninja "${CMAKE_MAKE_PROGRAM}")
  if(UDONCL_TEST_TRITON_PYTHON)
    add_test(NAME triton-python-export
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/export_ttir.py")
    add_test(NAME triton-python-sdk-consumer
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/cmake_consumer.py"
        --python "${Python3_EXECUTABLE}"
        --compiler $<TARGET_FILE:vrccl> --opt $<TARGET_FILE:vrc-opt>
        --clang "${VRC_TEST_CLANG}" --llvm-link "${VRC_TEST_LLVM_LINK}"
        --ninja "${CMAKE_MAKE_PROGRAM}")
  endif()
endif()
vrc_find_test_tool(VRC_TEST_LLVM_OPT opt)
vrc_find_test_tool(VRC_TEST_MLIR_OPT mlir-opt)
vrc_find_test_tool(VRC_TEST_MLIR_TRANSLATE mlir-translate)
add_test(NAME mlir-lit
  COMMAND "${CMAKE_COMMAND}" -E env
    "UDONCL_LIT_VRC_OPT=$<TARGET_FILE:vrc-opt>"
    "UDONCL_LIT_VRCCL=$<TARGET_FILE:vrccl>"
    "UDONCL_LIT_VRC_TRANSLATE=$<TARGET_FILE:vrc-translate>"
    "UDONCL_LIT_FILECHECK=$<TARGET_FILE:FileCheck>"
    "UDONCL_LIT_CLANG=${VRC_TEST_CLANG}"
    "UDONCL_LIT_MLIR_OPT=${VRC_TEST_MLIR_OPT}"
    "UDONCL_LIT_MLIR_TRANSLATE=${VRC_TEST_MLIR_TRANSLATE}"
    "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_lit.py" -sv
    "${CMAKE_CURRENT_BINARY_DIR}/lit")
add_test(NAME opencl-frontend-metadata
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/opencl_frontend_metadata.py"
    $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_OPT}"
    "${PROJECT_BINARY_DIR}/tests/opencl"
)
add_test(NAME unity-host-artifact-abi
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/unity_host_artifact_abi.py"
    $<TARGET_FILE:vrccl>
    "${PROJECT_BINARY_DIR}/tests/unity-host-artifact-abi"
)
set_tests_properties(unity-host-artifact-abi PROPERTIES LABELS infrastructure)
add_test(NAME c-boundary-example
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/c_example.py"
    $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-translate> $<TARGET_FILE:vrc-opt>
    "${VRC_TEST_MLIR_OPT}" "${VRC_TEST_MLIR_TRANSLATE}" "${VRC_TEST_CLANG}"
    "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/c-boundary"
)
add_test(NAME artifact-checkpoint
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/artifact_checkpoint.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
    $<TARGET_FILE:udoncl-onnx-frontend>
    "${PROJECT_BINARY_DIR}/tests/artifact-checkpoint"
)
set_tests_properties(artifact-checkpoint PROPERTIES TIMEOUT 300)
if(TARGET VRCTritonToGather)
  add_test(NAME triton-multi-output
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/multi_output.py"
      $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrccl>
      "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
      "${PROJECT_BINARY_DIR}/tests/triton-multi-output")
  add_test(NAME triton-in-place
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/in_place.py"
      $<TARGET_FILE:vrc-opt> $<TARGET_FILE:vrccl>
      "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
      "${PROJECT_BINARY_DIR}/tests/triton-in-place")
  set(triton_reduction_sdk)
  if(CMAKE_GENERATOR MATCHES "^Ninja")
    list(APPEND triton_reduction_sdk "${CMAKE_MAKE_PROGRAM}"
      "${PROJECT_SOURCE_DIR}/cmake" "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}")
  endif()
  add_test(NAME triton-long-row-sum-launch
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/triton/long_row_sum_launch.py"
      $<TARGET_FILE:vrccl> $<TARGET_FILE:vrc-opt>
      "${PROJECT_BINARY_DIR}/tests/triton-long-row-sum-launch" ${triton_reduction_sdk})
endif()
add_test(NAME opencl-user-kernel-declarations
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/opencl_user_kernels.py"
    $<TARGET_FILE:vrccl> "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
    "${PROJECT_BINARY_DIR}/tests/opencl-user-kernel-declarations"
)
add_test(NAME tinyllama-real-onnx-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/unity/tinyllama_real_onnx.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/tinyllama-real-onnx"
)
set_tests_properties(tinyllama-real-onnx-oracle PROPERTIES TIMEOUT 600)

add_test(NAME onnx-oracle-sidecar
  COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_oracle_sidecar.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/onnx-oracle-sidecar"
)
add_test(NAME tinyllama-real-onnx-frontend
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tinyllama_onnx_frontend.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/tinyllama-real-onnx-frontend"
    $<TARGET_FILE:udoncl-onnx-frontend>
)
set_tests_properties(tinyllama-real-onnx-frontend PROPERTIES TIMEOUT 600)
add_test(NAME mnist-unity-reference
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/unity/mnist_reference.py"
    "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}/tests/mnist-unity-reference"
)
set_tests_properties(mnist-unity-reference PROPERTIES
  PASS_REGULAR_EXPRESSION "mnist_reference=written predicted=8 ")
add_test(NAME prebuilt-sdk-installer
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/install_llvm.py"
)
add_test(NAME onnx-mlir-frontend-installer
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/install_onnx_mlir.py"
)
add_test(NAME onnx-rewritten-initializer-lifetime
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_rewritten_initializer_lifetime.py"
    $<TARGET_FILE:udoncl-onnx-frontend>
    "${PROJECT_BINARY_DIR}/tests/onnx-rewritten-initializer-lifetime")
set_tests_properties(onnx-rewritten-initializer-lifetime PROPERTIES
  LABELS infrastructure TIMEOUT 180)
add_test(NAME onnx-mlir-pipeline
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/compile_onnx_mlir.py"
)
add_test(NAME tinyllama-model-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_tinyllama_onnx.py"
)
add_test(NAME tinyllama-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_tinyllama_tokenizer.py"
)
add_test(NAME lfm2-model-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_lfm2_onnx.py"
)
add_test(NAME sd15-vae-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_sd15_vae.py"
)
add_test(NAME sd15-weights-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_sd15_weights.py"
)
add_test(NAME sd-vae-example
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/sd_vae_example.py"
)
add_test(NAME sd-text-encoder-example
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/sd_text_encoder_example.py"
)
add_test(NAME lfm2-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_lfm2_tokenizer.py"
)
add_test(NAME clip-tokenizer-cache
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/fetch_clip_tokenizer.py"
)
add_test(NAME tinyllama-prefill-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/validate_tinyllama_prefill_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-focused-driver
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tinyllama_focused_driver.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-conversation-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/validate_tinyllama_conversation_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-chat-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/validate_tinyllama_chat_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME lfm2-chat-artifact-validator
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/validate_lfm2_chat_artifact.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tokenizer-table-compiler
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/compile_tokenizer_tables.py"
)
add_test(NAME byte-level-split-classes
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/byte_level_split_classes.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tokenizer-normalizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tokenizer_normalizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-tokenizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tinyllama_tokenizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-tokenizer-tables"
)
add_test(NAME lfm2-tokenizer-tables
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/lfm2_tokenizer_tables.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-tables"
)
add_test(NAME tinyllama-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tinyllama_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/tinyllama-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME lfm2-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/lfm2_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-normalizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_normalizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-normalizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-normalized-encode-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_normalized_encode_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-normalized-encode-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-words-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_words_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-words-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-end-of-word-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_end_of_word_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-end-of-word-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-post-processor-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_post_processor_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-post-processor-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME clip-tokenizer-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/clip_tokenizer_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/clip-tokenizer-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-padding-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_padding_oracle.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/udontokenizers-padding-oracle"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME lfm2-tokenizer-chat
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/lfm2_tokenizer_chat.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-tokenizer-chat"
    "${CMAKE_C_COMPILER}"
)
add_test(NAME udontokenizers-cmake-byte-level
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udontokenizers_cmake_byte_level.py"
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
# (scripts/tinyllama_gates.py), pinned against the Native LFM2 comparison.
add_test(NAME lfm2-chat-oracle
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/unity/lfm2_chat_oracle_check.py"
    "${PROJECT_SOURCE_DIR}"
    "${PROJECT_BINARY_DIR}/tests/lfm2-chat-oracle"
)
set_tests_properties(lfm2-chat-oracle PROPERTIES TIMEOUT 1800
  FIXTURES_REQUIRED "lfm2-pinned-model;lfm2-pinned-tokenizer")
set_tests_properties(lfm2-tokenizer-tables lfm2-tokenizer-oracle
  lfm2-tokenizer-chat udontokenizers-cmake-byte-level
  PROPERTIES FIXTURES_REQUIRED lfm2-pinned-tokenizer)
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/cartpole_example.py"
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
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/parallel.py"
)
add_test(NAME repository-line-endings
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/line_endings.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME format-script-batches
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/format_script.py"
)
add_test(NAME commit-validation-service
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precheck_service.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME commit-validation-tips
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precheck_tips.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precheck-triton-sdk
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precheck_triton_sdk.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precommit-unity-menus
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precommit_unity_menus.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME precommit-lifecycle-cleanup
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precommit_lifecycle_cleanup.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/precheck_cleanup.py"
    "${PROJECT_SOURCE_DIR}"
)
add_test(NAME tinyllama-gate-script
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/tinyllama_gates.py"
    "${PROJECT_SOURCE_DIR}"
)
set_tests_properties(tinyllama-gate-script PROPERTIES TIMEOUT 120)
add_test(NAME onnx-q4-assigned-buffer-component
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_q4_component.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_rms_component.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_transpose_component.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_session_bindings.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_user_kernel.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/static_initialization.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/public_buffers.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/host_buffer_plan.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/host_annotations.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-annotations"
)
set_tests_properties(host-annotations PROPERTIES TIMEOUT 120)
add_test(NAME host-link-libraries
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/host_link_libraries.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udonlibc_native.py"
    --clang "${VRC_TEST_CLANG}"
    --root "${PROJECT_SOURCE_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/udonlibc-native"
    ${udonlibc_native_arguments}
)
set_tests_properties(udonlibc-native PROPERTIES TIMEOUT 120)
# Build the UdonLibC Host semantics artifact used by the Unity SDK tests.
set(host_semantics_library_arguments)
foreach(include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  list(APPEND host_semantics_library_arguments
       --udonlibc-include "${PROJECT_SOURCE_DIR}/${include}")
endforeach()
foreach(definition IN LISTS UDONLIBC_COMPILE_DEFINITIONS)
  list(APPEND host_semantics_library_arguments --definition "${definition}")
endforeach()
list(APPEND host_semantics_library_arguments --link-library
     "${PROJECT_BINARY_DIR}/libraries/udonlibc/udonlibc.mlirbc")
foreach(stubs IN LISTS UDONLIBC_EXTERN_STUBS)
  get_filename_component(stubs_name "${stubs}" NAME_WE)
  list(APPEND host_semantics_library_arguments --link-library
       "${PROJECT_BINARY_DIR}/libraries/udonlibc/udonlibc-${stubs_name}.mlirbc")
endforeach()
add_test(NAME host-semantics-artifact
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/unity/build_host_semantics.py"
    --compiler $<TARGET_FILE:vrccl>
    --clang "${VRC_TEST_CLANG}"
    --include "${PROJECT_SOURCE_DIR}/include"
    --output "${PROJECT_BINARY_DIR}/tests/host-semantics"
    ${host_semantics_library_arguments})
set_tests_properties(host-semantics-artifact PROPERTIES LABELS infrastructure)
add_test(NAME udonlibc-cmake-package
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udonlibc_package.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udonhostutils_native.py"
    --clang "${VRC_TEST_CLANG}"
    --root "${PROJECT_SOURCE_DIR}"
    --output "${PROJECT_BINARY_DIR}/tests/udonhostutils-native"
    ${udonhostutils_native_arguments}
)
set_tests_properties(udonhostutils-native PROPERTIES TIMEOUT 120)
add_test(NAME udonhostutils-cmake-package
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/udonhostutils_package.py"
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
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/cmake_package.py"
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
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/package_examples.py")
add_test(NAME cmake-finalized-artifact
  COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/cmake_finalized_artifact.py"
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
    "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/lfm2_chat_unity_library.py"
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
  add_test(NAME opencl-user-kernel-artifacts
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/opencl_user_kernel_artifacts.py"
      --cmake "${CMAKE_COMMAND}"
      --generator "${CMAKE_GENERATOR}"
      --make-program "${CMAKE_MAKE_PROGRAM}"
      --compiler $<TARGET_FILE:vrccl>
      --clang "${VRC_TEST_CLANG}"
      --llvm-link "${VRC_TEST_LLVM_LINK}"
      --output "${PROJECT_BINARY_DIR}/tests/opencl-user-kernel-artifacts")
  set_tests_properties(opencl-user-kernel-artifacts PROPERTIES
    LABELS infrastructure TIMEOUT 600 FIXTURES_SETUP opencl-user-kernel-artifacts)
  # Package the Unity artifact of the real Water MD sample.
  add_test(NAME water-md-example-unity-library
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/build_water_md_package.py"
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
  # Check that the Water MD Package Sample uses the generated binding API.
  add_test(NAME water-md-sample
    COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/validate_water_md_sample.py"
      "${PROJECT_SOURCE_DIR}"
      "${PROJECT_BINARY_DIR}/tests/water-md-example/unity/udoncl/water-md-unity-library/artifact")
  set_tests_properties(water-md-sample PROPERTIES TIMEOUT 300
    FIXTURES_REQUIRED water-md-example-artifact)
  # Link the Device sources used by the Unity attention artifact ABI test.
  if(WIN32)
    file(GLOB onnx_artifact_device_sources CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/libraries/udonblas/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udondnn/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udonaten/device/*.cl"
      "${PROJECT_SOURCE_DIR}/libraries/udononnxoperators/device/*.cl")
    list(SORT onnx_artifact_device_sources)
    set(onnx_artifact_device_objects)
    set(onnx_artifact_device_directory
      "${CMAKE_CURRENT_BINARY_DIR}/onnx-artifact-device")
    foreach(source IN LISTS onnx_artifact_device_sources)
      cmake_path(GET source PARENT_PATH library)
      cmake_path(GET library PARENT_PATH library)
      cmake_path(GET library FILENAME library)
      cmake_path(GET source STEM stem)
      set(object "${onnx_artifact_device_directory}/${library}-${stem}.bc")
      add_custom_command(
        OUTPUT "${object}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${onnx_artifact_device_directory}"
        COMMAND "${VRC_TEST_CLANG}" -target spir-unknown-unknown -x cl
          -cl-std=CL1.2 -cl-kernel-arg-info -O0 -Xclang -disable-O0-optnone
          -fomit-frame-pointer -ffp-contract=off -emit-llvm -c "${source}"
          -o "${object}"
        DEPENDS "${source}"
        COMMENT "Compiling Device library source ${source}"
        VERBATIM)
      list(APPEND onnx_artifact_device_objects "${object}")
    endforeach()
    add_custom_command(
      OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/onnx-artifact-device.bc"
      COMMAND "${VRC_TEST_LLVM_LINK}" ${onnx_artifact_device_objects}
        -o "${CMAKE_CURRENT_BINARY_DIR}/onnx-artifact-device.bc"
      DEPENDS ${onnx_artifact_device_objects}
      COMMENT "Linking the Device libraries of the ONNX artifact"
      VERBATIM)
    add_custom_target(onnx-artifact-device ALL DEPENDS
      "${CMAKE_CURRENT_BINARY_DIR}/onnx-artifact-device.bc")
    add_test(NAME onnx-tiled-attention-artifact
      COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/infrastructure/onnx_tiled_attention.py"
        $<TARGET_FILE:vrccl>
        $<TARGET_FILE:udoncl-onnx-frontend>
        "${CMAKE_CURRENT_BINARY_DIR}/onnx-artifact-device.bc" "${VRC_TEST_CLANG}" "${VRC_TEST_LLVM_LINK}"
        "${PROJECT_BINARY_DIR}/tests/onnx-tiled-attention")
    set_tests_properties(onnx-tiled-attention-artifact PROPERTIES
      LABELS infrastructure TIMEOUT 900)
  endif()
  if(UDONCL_ENABLE_LFM2_LOGIT_ORACLE)
    add_test(NAME lfm2-real-onnx-native
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/native/onnx/lfm2/compare.py"
        "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/lfm2-real-onnx")
    set_tests_properties(lfm2-real-onnx-native PROPERTIES TIMEOUT 2400
      FIXTURES_REQUIRED "lfm2-pinned-model;lfm2-pinned-tokenizer"
      LABELS focused RUN_SERIAL TRUE)
  endif()
  if(WIN32)
    add_test(NAME sd-native-pipeline-smoke
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/native/onnx/sd_pipeline_smoke.py"
        "${PROJECT_BINARY_DIR}" "${PROJECT_BINARY_DIR}/tests/sd-native-pipeline-smoke")
    set_tests_properties(sd-native-pipeline-smoke PROPERTIES
      LABELS focused RUN_SERIAL TRUE TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
endif()

set_tests_properties(
  artifact-checkpoint
  build-parallelism
  clip-tokenizer-cache
  cmake-finalized-artifact
  commit-validation-cleanup
  commit-validation-service
  format-script-batches
  generated-package-examples
  lfm2-model-cache
  lfm2-tokenizer-cache
  onnx-mlir-frontend-installer
  onnx-mlir-pipeline
  onnx-oracle-sidecar
  prebuilt-sdk-installer
  precheck-triton-sdk
  precommit-lifecycle-cleanup
  precommit-unity-menus
  repository-line-endings
  sd15-vae-cache
  sd15-weights-cache
  tinyllama-focused-driver
  tinyllama-gate-script
  tinyllama-model-cache
  tinyllama-tokenizer-cache
  tokenizer-table-compiler
  PROPERTIES LABELS infrastructure)
