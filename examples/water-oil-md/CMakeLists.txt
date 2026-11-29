cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_water_oil_md LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

udoncl_add_host_library(water_oil_md_host host.c initial_state.h model.h)
udoncl_add_device_library(water_oil_md_device device.cl model.h)
udoncl_add_unity_library(water-oil-md-unity-library
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES water_oil_md_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES water_oil_md_device
  DEVICE_TEXEL_FORMAT rgba32_float)
