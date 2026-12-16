include("${PROJECT_SOURCE_DIR}/cmake/UdonCLTestOnnxRuntime.cmake")

add_executable(native-onnx-test OnnxTest.cpp OnnxReference.cpp OnnxDeviceTest.cpp
  OnnxLinkedSessionsTest.cpp BoundedKVTest.cpp CartPoleTest.cpp SdVaeTest.cpp)
target_compile_features(native-onnx-test PRIVATE cxx_std_20)
target_link_libraries(native-onnx-test PRIVATE udoncl-device-test-support
  GTest::gtest_main UdonCLTest::ONNXRuntime LLVMSupport)
vrc_configure_target(native-onnx-test)
add_dependencies(native-onnx-test vrccl udoncl-onnx-frontend VRCNativeHostRuntime)
if(WIN32)
  add_custom_command(TARGET native-onnx-test POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_FILE:UdonCLTest::ONNXRuntime>" "$<TARGET_FILE_DIR:native-onnx-test>"
    VERBATIM)
endif()
gtest_add_tests(TARGET native-onnx-test TEST_LIST native_onnx_cases)
set_tests_properties(${native_onnx_cases} PROPERTIES LABELS "native;onnx")
# The device-limit cases link several large Native Host variants.
set_tests_properties(OnnxTest.ResizeNearestMaximumDeviceBuffer
  OnnxTest.ContribMatMulNBitsFullPackedZeroPointProjection
  PROPERTIES RUN_SERIAL TRUE)
set_tests_properties(BoundedKVTest.PreservesResidentCacheAcrossResetAndGrowth PROPERTIES TIMEOUT 900)
set_tests_properties(OnnxTest.TiledAttentionEightTiles
  OnnxTest.TiledAttentionThirtyTwoTiles PROPERTIES TIMEOUT 600)
set_tests_properties(CartPoleTest.MatchesTrainedPolicy PROPERTIES
  FIXTURES_REQUIRED cartpole-policy TIMEOUT 900)
set_tests_properties(SdVaeTest.DecodesTheFullPinnedImage PROPERTIES
  SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]" RUN_SERIAL TRUE TIMEOUT 3600)
set_tests_properties(OnnxTest.AttentionSplitsUnevenHeadChunks PROPERTIES
  RUN_SERIAL TRUE TIMEOUT 1800)
set_tests_properties(OnnxTest.MatMulBeyondLibraryAttentionScores PROPERTIES
  RUN_SERIAL TRUE TIMEOUT 1500)
if(WIN32)
  # Cold WARP shader compilation for these cases uses substantial memory.
  set_tests_properties(
    OnnxTest.ContribBoundedGroupedAttentionEmptyPast
    OnnxTest.ContribBoundedGroupedAttentionInteriorPast
    OnnxTest.ContribBoundedGroupedAttentionMaximumPast
    PROPERTIES RUN_SERIAL TRUE)
endif()
