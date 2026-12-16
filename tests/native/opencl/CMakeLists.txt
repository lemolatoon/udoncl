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

add_executable(native-device-renderer-test
  DeviceTextureTransposeTest.cpp
  DeviceWordTest.cpp OpenCLRuntimeTest.cpp PackedWordTexelTest.cpp
  ResidentDeviceTest.cpp SynthesizedGatherTest.cpp UserKernelArtifactDeviceTest.cpp
  "${PROJECT_SOURCE_DIR}/tests/infrastructure/runtime/opencl.c")
target_include_directories(native-device-renderer-test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers")
target_compile_definitions(native-device-renderer-test PRIVATE CL_TARGET_OPENCL_VERSION=120)
target_link_libraries(native-device-renderer-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime LLVMSupport)
add_dependencies(native-device-renderer-test vrccl)
gtest_add_tests(TARGET native-device-renderer-test TEST_LIST renderer_tests)
if(NOT TARGET VRCTritonToGather)
  set_tests_properties(DeviceTextureTransposeTest.TritonAndSynthesizedConsumersAgree
    PROPERTIES DISABLED TRUE)
endif()
set_tests_properties(${renderer_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 300 SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]")
set_tests_properties(
  PackedWordTexelTest.SgemmVector PackedWordTexelTest.SgemmQk
  PackedWordTexelTest.Q4Partial PROPERTIES RUN_SERIAL TRUE TIMEOUT 600)
set_tests_properties(
  UserKernelArtifactDeviceTest.SamplesSaxpyPreservesTheTail
  UserKernelArtifactDeviceTest.OpenCLKernelsComposeWithinThePackage
  UserKernelArtifactDeviceTest.OpenCLAndGpuMlirKernelsComposeWithinThePackage
  PROPERTIES FIXTURES_REQUIRED opencl-user-kernel-artifacts)

add_executable(native-blas-device-test BlasDeviceTest.cpp
  "${PROJECT_SOURCE_DIR}/libraries/udonblas/src/udonblas.c")
target_include_directories(native-blas-device-test PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
  "${PROJECT_SOURCE_DIR}/libraries/udonblas/include"
  "${PROJECT_BINARY_DIR}/tests/generated")
target_compile_definitions(native-blas-device-test PRIVATE CL_TARGET_OPENCL_VERSION=120)
target_link_libraries(native-blas-device-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime)
add_dependencies(native-blas-device-test vrccl)
gtest_add_tests(TARGET native-blas-device-test TEST_LIST blas_device_tests)
set_tests_properties(${blas_device_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 300)

add_executable(native-water-device-test WaterDeviceTest.cpp)
target_link_libraries(native-water-device-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime LLVMSupport)
gtest_add_tests(TARGET native-water-device-test TEST_LIST water_device_tests)
set_tests_properties(${water_device_tests} PROPERTIES LABELS "native;opencl"
  TIMEOUT 600 FIXTURES_REQUIRED water-md-example-artifact)

add_executable(native-dnn-device-test DnnDeviceTest.cpp
  "${PROJECT_SOURCE_DIR}/libraries/udondnn/src/udondnn.c"
  "${PROJECT_SOURCE_DIR}/libraries/udonaten/src/udonaten.c")
target_include_directories(native-dnn-device-test PRIVATE
  "${PROJECT_SOURCE_DIR}/libraries/udondnn/tests"
  "${PROJECT_SOURCE_DIR}/libraries/udondnn/include"
  "${PROJECT_SOURCE_DIR}/libraries/udonaten/include"
  "${PROJECT_SOURCE_DIR}/third_party/OpenCL-Headers"
  "${PROJECT_BINARY_DIR}/tests/generated")
target_compile_definitions(native-dnn-device-test PRIVATE CL_TARGET_OPENCL_VERSION=120)
target_link_libraries(native-dnn-device-test PRIVATE
  udoncl-device-test-support GTest::gtest_main VRCNativeOpenCLRuntime)
add_dependencies(native-dnn-device-test vrccl)
gtest_add_tests(TARGET native-dnn-device-test TEST_LIST dnn_device_tests)
set_tests_properties(${dnn_device_tests} PROPERTIES LABELS "native;opencl"
  RESOURCE_LOCK native-dnn-renderer TIMEOUT 300)
