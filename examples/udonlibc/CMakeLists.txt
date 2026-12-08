cmake_minimum_required(VERSION 3.30...4.2)
project(udonlibc_example LANGUAGES NONE)

find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)

udoncl_add_host_library(udonlibc_example_host host.c)
target_link_libraries(udonlibc_example_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(udonlibc-example
  BINDING_CLASS UdonLibCMedianBinding
  HOST_LIBRARIES udonlibc_example_host)
