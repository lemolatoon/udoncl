cmake_minimum_required(VERSION 3.24)
project(udoncl_host_link_libraries_test LANGUAGES NONE)

# A Host C that only declares sqrtf and round_down links their definitions
# from Host link libraries: MLIR modules of Udon extern stubs named by the
# UDONCL_HOST_LINK_LIBRARIES of an INTERFACE target (libm.mlir) and of the
# aggregate Host library that uses it (round.mlir). The Unity library is
# built with and without the OpenCL runtime.
find_package(UdonCL 0.1 CONFIG REQUIRED)

add_library(test_libm INTERFACE)
set(libm "${CMAKE_CURRENT_SOURCE_DIR}/libm.mlir")
if(UDONCL_TEST_RELATIVE_LINK_LIBRARY)
  set(libm "libm.mlir")
endif()
set_property(TARGET test_libm PROPERTY UDONCL_HOST_LINK_LIBRARIES "${libm}")
add_library(test_math INTERFACE)
set_property(TARGET test_math PROPERTY UDONCL_HOST_LIBRARIES test_libm)
set_property(TARGET test_math PROPERTY UDONCL_HOST_LINK_LIBRARIES
             "${CMAKE_CURRENT_SOURCE_DIR}/round.mlir")

udoncl_add_host_library(root_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c")
udoncl_add_unity_library(libm_unity HOST_LIBRARIES root_host test_math)
udoncl_add_unity_library(libm_rt
  HOST_LIBRARIES root_host test_math UdonCL::OpenCLRuntime)
