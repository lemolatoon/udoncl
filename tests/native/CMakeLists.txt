include(FetchContent)
set(BUILD_GMOCK OFF)
set(INSTALL_GTEST OFF)
set(gtest_force_shared_crt ON)
FetchContent_Declare(googletest
  URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.18.0
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
  DOWNLOAD_EXTRACT_TIMESTAMP FALSE
  SYSTEM EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_library(udoncl-device-test-support STATIC support/DeviceTest.cpp)
target_include_directories(udoncl-device-test-support PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/support")
target_link_libraries(udoncl-device-test-support PUBLIC GTest::gtest
  PRIVATE LLVMSupport)
vrc_configure_target(udoncl-device-test-support)
file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" native_test_python)
target_compile_definitions(udoncl-device-test-support PRIVATE
  UDONCL_TEST_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
  UDONCL_TEST_BUILD_DIR="${PROJECT_BINARY_DIR}"
  UDONCL_TEST_COMPILER="$<TARGET_FILE:vrccl>"
  UDONCL_TEST_OPTIMIZER="$<TARGET_FILE:vrc-opt>"
  UDONCL_TEST_TRANSLATOR="$<TARGET_FILE:vrc-translate>"
  UDONCL_TEST_ONNX_FRONTEND="$<TARGET_FILE:udoncl-onnx-frontend>"
  UDONCL_TEST_CLANG="${LLVM_TOOLS_BINARY_DIR}/clang${CMAKE_EXECUTABLE_SUFFIX}"
  UDONCL_TEST_LLVM_LINK="${LLVM_TOOLS_BINARY_DIR}/llvm-link${CMAKE_EXECUTABLE_SUFFIX}"
  UDONCL_TEST_CMAKE="${CMAKE_COMMAND}"
  UDONCL_TEST_PYTHON="${native_test_python}"
  UDONCL_TEST_NATIVE_RUNTIME="$<TARGET_FILE:VRCNativeHostRuntime>"
  UDONCL_TEST_NATIVE_LINK_LIBRARY="$<TARGET_LINKER_FILE:VRCNativeHostRuntime>"
  UDONCL_TEST_ASYNC_RUNTIME="$<TARGET_FILE:mlir_async_runtime>"
  UDONCL_TEST_ASYNC_LINK_LIBRARY="$<TARGET_LINKER_FILE:mlir_async_runtime>")

add_executable(native-test-support-test
  ../infrastructure/native_test_support.cpp)
target_link_libraries(native-test-support-test PRIVATE
  udoncl-device-test-support GTest::gtest_main)
gtest_add_tests(TARGET native-test-support-test TEST_LIST native_support_tests)
set_tests_properties(${native_support_tests} PROPERTIES LABELS infrastructure)

add_executable(native-device-bridge-test support/native_device_bridge_test.cpp)
target_include_directories(native-device-bridge-test PRIVATE
  "${PROJECT_SOURCE_DIR}/lib/Runtime/NativeHost")
target_link_libraries(native-device-bridge-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeHostRuntime mlir_async_runtime)
gtest_add_tests(TARGET native-device-bridge-test TEST_LIST native_bridge_tests)
set_tests_properties(${native_bridge_tests} PROPERTIES
  LABELS infrastructure ENVIRONMENT "UDONCL_NATIVE_COMPLETION=deferred")
if(WIN32)
  set_tests_properties(${native_bridge_tests} PROPERTIES ENVIRONMENT_MODIFICATION
    "PATH=path_list_prepend:$<TARGET_FILE_DIR:VRCNativeHostRuntime>;PATH=path_list_prepend:$<TARGET_FILE_DIR:mlir_async_runtime>")
endif()

add_subdirectory(opencl)

if(UDONCL_ENABLE_NATIVE_ONNX_TESTS OR TARGET VRCTritonToGather)
  target_sources(udoncl-device-test-support PRIVATE support/ModelDeviceTest.cpp)
endif()
if(UDONCL_ENABLE_NATIVE_ONNX_TESTS)
  add_subdirectory(onnx)
endif()
if(UDONCL_TRITON_PYTHON_EXECUTABLE)
  if(NOT TARGET VRCTritonToGather)
    message(FATAL_ERROR "The Native Triton reference tests require the Triton SDK")
  endif()
  if(UDONCL_TRITON_WSL_DISTRIBUTION)
    if(NOT WIN32)
      message(FATAL_ERROR "A Triton WSL distribution requires Windows")
    endif()
  elseif(IS_ABSOLUTE "${UDONCL_TRITON_PYTHON_EXECUTABLE}")
    if(NOT EXISTS "${UDONCL_TRITON_PYTHON_EXECUTABLE}")
      message(FATAL_ERROR "Missing Triton interpreter: ${UDONCL_TRITON_PYTHON_EXECUTABLE}")
    endif()
  else()
    find_program(triton_reference_python
      NAMES "${UDONCL_TRITON_PYTHON_EXECUTABLE}" NO_CACHE REQUIRED)
    set(UDONCL_TRITON_PYTHON_EXECUTABLE "${triton_reference_python}")
  endif()
endif()
if(TARGET VRCTritonToGather)
  add_subdirectory(triton)
endif()
