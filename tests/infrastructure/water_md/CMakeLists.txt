cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_water_md_kernels LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# The Device kernels of examples/water-md, built as a Unity library through
# the UdonCL package. The Host is a minimal test driver that launches every
# kernel once with its NDRange; the example's own Host comes later.
set(WATER_MD_TEXEL_FORMAT "rgba32_float" CACHE STRING
    "Device texel format of the water MD kernels")
cmake_path(ABSOLUTE_PATH CMAKE_CURRENT_SOURCE_DIR NORMALIZE OUTPUT_VARIABLE _here)
cmake_path(GET _here PARENT_PATH _tests_build)
cmake_path(GET _tests_build PARENT_PATH _tests)
cmake_path(GET _tests PARENT_PATH _root)
set(_example "${_root}/examples/water-md")
udoncl_add_host_library(water_md_test_host host.c)
udoncl_add_device_library(water_md_device "${_example}/device.cl")
udoncl_add_unity_library(water-md-kernels
  HOST_LIBRARIES water_md_test_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES water_md_device
  DEVICE_TEXEL_FORMAT "${WATER_MD_TEXEL_FORMAT}")
