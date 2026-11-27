cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_water_md LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# Four float words per texel: every Device buffer of the example is an
# RGBA32 float texture. The native tests on Linux (Lavapipe, RGBA8 word
# texels only) override it.
set(WATER_MD_TEXEL_FORMAT "rgba32_float" CACHE STRING
    "Device texel format of the water MD library")

# The Host C (host.c) launches the OpenCL C kernels of device.cl through the
# standard OpenCL API, which the linked UdonCL OpenCL runtime implements. It
# names the program (UDONCL_PROGRAM), its exports (UDONCL_EXPORT) and the
# public state buffer `particles` (UDONCL_PUBLIC) the display reads.
udoncl_add_host_library(water_md_host host.c)
udoncl_add_device_library(water_md_device device.cl)
udoncl_add_unity_library(water-md-unity-library
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES water_md_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES water_md_device
  DEVICE_TEXEL_FORMAT "${WATER_MD_TEXEL_FORMAT}")
