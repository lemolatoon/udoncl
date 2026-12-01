cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_water_oil_md_prototype LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

udoncl_add_host_library(water_oil_probe_host host.c state.h)
udoncl_add_device_library(water_oil_probe_device device.cl state.h)
udoncl_add_unity_library(water-oil-md-android-probe
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES water_oil_probe_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES water_oil_probe_device
  DEVICE_TEXEL_FORMAT rgba32_float)
