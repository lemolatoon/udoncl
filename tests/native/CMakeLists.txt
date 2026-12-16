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
  UDONCL_TEST_PYTHON="${Python3_EXECUTABLE}")

add_executable(native-test-support-test
  ../infrastructure/native_test_support.cpp)
target_link_libraries(native-test-support-test PRIVATE
  udoncl-device-test-support GTest::gtest_main)
gtest_add_tests(TARGET native-test-support-test TEST_LIST native_support_tests)
set_tests_properties(${native_support_tests} PROPERTIES LABELS infrastructure)
