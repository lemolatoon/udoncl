cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_word_texel_lane_merge LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# A user OpenCL C kernel whose word lanes take different branches, built with
# four words per RGBA32 float texel: one fragment computes four words.
udoncl_add_host_library(lane_merge_host host.c)
udoncl_add_device_library(lane_merge_device kernels.cl)
udoncl_add_unity_library(word-texel-lane-merge
  HOST_LIBRARIES lane_merge_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES lane_merge_device
  DEVICE_TEXEL_FORMAT rgba32_float)
