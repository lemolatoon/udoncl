include_guard(GLOBAL)

set(UDONCL_ONNXRUNTIME_TEST_ROOT "${PROJECT_SOURCE_DIR}/.deps/onnxruntime-test"
  CACHE PATH "Pinned ONNX Runtime CPU SDK for Native Device tests")
cmake_path(ABSOLUTE_PATH UDONCL_ONNXRUNTIME_TEST_ROOT
  BASE_DIRECTORY "${PROJECT_SOURCE_DIR}" NORMALIZE OUTPUT_VARIABLE ort_test_root)

set(ort_test_include "${ort_test_root}/include")
set(ort_test_lib "${ort_test_root}/lib")
if(WIN32)
  set(ort_test_runtime "${ort_test_lib}/onnxruntime.dll")
  set(ort_test_import "${ort_test_lib}/onnxruntime.lib")
  set(ort_test_required_libraries "${ort_test_runtime}" "${ort_test_import}")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(ort_test_runtime "${ort_test_lib}/libonnxruntime.so")
  set(ort_test_required_libraries "${ort_test_runtime}" "${ort_test_lib}/libonnxruntime.so.1")
else()
  message(FATAL_ERROR "Native ONNX reference tests require Linux or Windows x64")
endif()

foreach(ort_test_file IN ITEMS
    "${ort_test_root}/.udoncl-onnxruntime-test.json"
    "${ort_test_include}/onnxruntime_cxx_api.h"
    ${ort_test_required_libraries})
  if(NOT EXISTS "${ort_test_file}")
    message(FATAL_ERROR
      "Missing Native ONNX reference dependency ${ort_test_file}. Run python scripts/install_onnxruntime_test.py.")
  endif()
endforeach()

add_library(UdonCLTest::ONNXRuntime SHARED IMPORTED GLOBAL)
set_target_properties(UdonCLTest::ONNXRuntime PROPERTIES
  IMPORTED_LOCATION "${ort_test_runtime}"
  INTERFACE_INCLUDE_DIRECTORIES "${ort_test_include}")
if(WIN32)
  set_property(TARGET UdonCLTest::ONNXRuntime PROPERTY IMPORTED_IMPLIB "${ort_test_import}")
endif()
