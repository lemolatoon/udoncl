add_executable(native-triton-test TritonTest.cpp)
target_link_libraries(native-triton-test PRIVATE udoncl-device-test-support
  GTest::gtest_main VRCNativeOpenCLRuntime)
vrc_configure_target(native-triton-test)
add_dependencies(native-triton-test vrccl vrc-opt VRCNativeHostRuntime)
target_compile_definitions(native-triton-test PRIVATE
  UDONCL_TEST_TRITON_PYTHON="${UDONCL_TRITON_PYTHON_EXECUTABLE}")
if(UDONCL_TRITON_PYTHON_EXECUTABLE)
  target_compile_definitions(native-triton-test PRIVATE
    UDONCL_TEST_TRITON_PYTHON_ENABLED)
endif()
if(UDONCL_TRITON_PYTHON_EXECUTABLE AND UDONCL_TRITON_WSL_DISTRIBUTION)
  find_program(wsl_executable NAMES wsl.exe REQUIRED)
  target_compile_definitions(native-triton-test PRIVATE
    UDONCL_TEST_WSL_EXECUTABLE="${wsl_executable}"
    UDONCL_TEST_WSL_DISTRIBUTION="${UDONCL_TRITON_WSL_DISTRIBUTION}")
endif()
gtest_add_tests(TARGET native-triton-test
  EXTRA_ARGS --gtest_fail_if_no_test_selected TEST_LIST native_triton_cases)
set_tests_properties(${native_triton_cases} PROPERTIES LABELS "native;triton")
if(NOT UDONCL_TRITON_PYTHON_EXECUTABLE)
  # Source discovery includes compiled-out tests even without the interpreter.
  set(triton_python_cases ${native_triton_cases})
  list(FILTER triton_python_cases EXCLUDE REGEX
    "^TritonTest[.](Lfm2ArgMax|(Budgeted)?LongRow)")
  set_tests_properties(${triton_python_cases} PROPERTIES DISABLED TRUE)
endif()
