add_executable(native-md-crystal-test MdCrystalDeviceTest.cpp MdCrystalCpuReference.c)
target_include_directories(native-md-crystal-test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/infrastructure/fixtures/md-crystal")
target_link_libraries(native-md-crystal-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime)
add_dependencies(native-md-crystal-test vrccl)
set_property(SOURCE MdCrystalCpuReference.c APPEND PROPERTY COMPILE_OPTIONS
  "$<$<C_COMPILER_ID:MSVC>:/fp:strict>"
  "$<$<NOT:$<C_COMPILER_ID:MSVC>>:-ffp-contract=off>")
gtest_add_tests(TARGET native-md-crystal-test TEST_LIST md_crystal_tests)
set_tests_properties(${md_crystal_tests} PROPERTIES LABELS "native;opencl" TIMEOUT 300)
set_tests_properties(MdCrystalDeviceTest.MeltsFlowsAndRefreezes PROPERTIES TIMEOUT 600)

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

add_executable(native-device-renderer-test DeviceWordTest.cpp ResidentDeviceTest.cpp)
target_link_libraries(native-device-renderer-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime)
add_dependencies(native-device-renderer-test vrccl)
gtest_add_tests(TARGET native-device-renderer-test TEST_LIST renderer_tests)
set_tests_properties(${renderer_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 300 SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")

add_executable(native-water-device-test WaterDeviceTest.cpp)
target_link_libraries(native-water-device-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime LLVMSupport)
gtest_add_tests(TARGET native-water-device-test TEST_LIST water_device_tests)
set_tests_properties(${water_device_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 600 FIXTURES_REQUIRED water-md-example-artifact)
