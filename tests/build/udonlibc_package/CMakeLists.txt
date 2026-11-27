cmake_minimum_required(VERSION 3.24)
project(udoncl_udonlibc_package_test LANGUAGES NONE)

# A Host C that uses the C library links UdonLibC::libc through the installed
# package: its sources are compiled with the UdonLibC headers and udonclc
# links the library functions the Host calls. A Host that does not name
# UdonLibC::libc does not see the headers.
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)

# The usual CMake form: the Host library links UdonLibC::libc.
udoncl_add_host_library(string_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/library_calls.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdlib_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/math_host.c")
target_link_libraries(string_host INTERFACE UdonLibC::libc)
udoncl_add_unity_library(string_unity HOST_LIBRARIES string_host)

# An aggregate Host library that names UdonLibC::libc next to its sources.
udoncl_add_host_library(aggregate_host_sources
                        "${CMAKE_CURRENT_SOURCE_DIR}/host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/library_calls.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/stdlib_host.c"
                        "${CMAKE_CURRENT_SOURCE_DIR}/math_host.c")
add_library(aggregate_host INTERFACE)
set_property(TARGET aggregate_host PROPERTY UDONCL_HOST_LIBRARIES
             aggregate_host_sources UdonLibC::libc)
udoncl_add_unity_library(aggregate_unity HOST_LIBRARIES aggregate_host)

udoncl_add_host_library(plain_host "${CMAKE_CURRENT_SOURCE_DIR}/host.c")
udoncl_add_unity_library(plain_unity HOST_LIBRARIES plain_host)
