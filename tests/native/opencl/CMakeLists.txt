add_executable(native-opencl-test OpenCLTest.cpp)
target_link_libraries(native-opencl-test PRIVATE
  udoncl-device-test-support GTest::gtest_main)
add_dependencies(native-opencl-test vrccl VRCNativeHostRuntime)
gtest_add_tests(TARGET native-opencl-test TEST_LIST native_opencl_tests)
set_tests_properties(${native_opencl_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 300)
set_tests_properties(WaterMdTest.RestoresTheTemperatureGridAfterPremelting
  PROPERTIES RUN_SERIAL TRUE TIMEOUT 660)
set_tests_properties(LongWaterMdTest.IceHoldsAndOnlyTheHeatedCornerMelts
  PROPERTIES RUN_SERIAL TRUE SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]" TIMEOUT 14500)
set_tests_properties(LongWaterMdTest.LiquidSpreadsAndSlumpsOnTheFloor
  PROPERTIES RUN_SERIAL TRUE SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]" TIMEOUT 3700)
