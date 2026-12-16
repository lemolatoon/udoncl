cmake_minimum_required(VERSION 3.24)
project(udoncl_udonhostutils_package_test LANGUAGES NONE)

# A Host C that uses the Udon-specific helpers links UdonHostUtils::utils
# through the installed package: its sources are compiled with the
# <udonhost/...> headers and udonclc links the helpers the Host calls. A
# Host that does not name UdonHostUtils::utils does not see the headers.
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonHostUtils 0.1 CONFIG REQUIRED)

udoncl_add_host_library(utf_host "${CMAKE_CURRENT_SOURCE_DIR}/utf_host.c")
target_link_libraries(utf_host INTERFACE UdonHostUtils::utils)
udoncl_add_unity_library(utf_unity HOST_LIBRARIES utf_host)

# The bridges to the Udon int[] and string of an export.
udoncl_add_host_library(array_host "${CMAKE_CURRENT_SOURCE_DIR}/array_host.c")
target_link_libraries(array_host INTERFACE UdonHostUtils::utils)
udoncl_add_unity_library(array_unity HOST_LIBRARIES array_host)

# The typed sorts: System.Array.Sort on the raw heap.
udoncl_add_host_library(sort_int_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/sort_host.c")
target_link_libraries(sort_int_host INTERFACE UdonHostUtils::utils)
udoncl_add_unity_library(sort_int_unity HOST_LIBRARIES sort_int_host)
udoncl_add_host_library(sort_float_host
                        "${CMAKE_CURRENT_SOURCE_DIR}/sort_host.c")
target_link_libraries(sort_float_host INTERFACE UdonHostUtils::utils)
target_compile_definitions(sort_float_host INTERFACE SORT_FLOAT)
udoncl_add_unity_library(sort_float_unity HOST_LIBRARIES sort_float_host)

udoncl_add_host_library(plain_host "${CMAKE_CURRENT_SOURCE_DIR}/utf_host.c")
udoncl_add_unity_library(plain_unity HOST_LIBRARIES plain_host)
