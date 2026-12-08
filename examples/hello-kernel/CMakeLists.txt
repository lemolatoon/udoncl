cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_hello_kernel LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

udoncl_add_host_library(hello_host
  host.c
  host_support.c
  include/hello_host.h)
target_include_directories(hello_host INTERFACE include)
udoncl_add_host_library(hello_host_extra host_extra.c)

# The program and exports come from UDONCL_PROGRAM and UDONCL_EXPORT.
udoncl_add_unity_library(hello-unity-library
  HOST_LIBRARIES hello_host hello_host_extra)
