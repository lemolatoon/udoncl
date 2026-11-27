cmake_minimum_required(VERSION 3.24)
project(udoncl_udonlibc_package_test LANGUAGES NONE)

# A Host C that uses <string.h> links UdonLibC::libc through the installed
# package: its sources are compiled with the UdonLibC headers and udonclc
# links the library functions the Host calls. A Host that does not name
# UdonLibC::libc does not see the headers.
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)

udoncl_add_host_library(string_host_sources "${CMAKE_CURRENT_SOURCE_DIR}/host.c")
add_library(string_host INTERFACE)
set_property(TARGET string_host PROPERTY UDONCL_HOST_LIBRARIES
             string_host_sources UdonLibC::libc)
udoncl_add_unity_library(string_unity HOST_LIBRARIES string_host)

udoncl_add_host_library(plain_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c")
udoncl_add_unity_library(plain_unity HOST_LIBRARIES plain_host)
