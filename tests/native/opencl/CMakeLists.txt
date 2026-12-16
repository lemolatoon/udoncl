add_executable(native-opencl-test OpenCLTest.cpp)
target_link_libraries(native-opencl-test PRIVATE
  udoncl-device-test-support GTest::gtest_main)
add_dependencies(native-opencl-test vrccl VRCNativeHostRuntime)
gtest_add_tests(TARGET native-opencl-test TEST_LIST native_opencl_tests)
set_tests_properties(${native_opencl_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 300)
