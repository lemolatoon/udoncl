include_guard(GLOBAL)
include(CMakeFindDependencyMacro)

find_dependency(UdonCL 0.1 CONFIG)

# UdonLibC is the C standard library of Host C (docs/architecture/host-libc.md):
# Picolibc built once, with UdonCL, into the Host link library
# udonlibc.mlirbc. UdonLibC::libc carries its headers, its compile
# definitions and the link library. A Host library uses it by naming it next
# to its sources in an aggregate Host library, so that its sources are
# compiled with the UdonLibC headers:
#
#   udoncl_add_host_library(app_sources host.c)
#   add_library(app INTERFACE)
#   set_property(TARGET app PROPERTY UDONCL_HOST_LIBRARIES
#                app_sources UdonLibC::libc)
#   udoncl_add_unity_library(app_unity HOST_LIBRARIES app)
#
# udonclc links only the library functions the Host uses.
get_filename_component(_UDONLIBC_CONFIG_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(_UDONLIBC_INSTALL_PREFIX "${_UDONLIBC_CONFIG_DIR}/../../.." ABSOLUTE)
get_filename_component(_UDONLIBC_SOURCE_HINT "${_UDONLIBC_CONFIG_DIR}/.." ABSOLUTE)

if(EXISTS "${_UDONLIBC_INSTALL_PREFIX}/share/udonlibc/include/picolibc.h")
  set(_UDONLIBC_ROOT "${_UDONLIBC_INSTALL_PREFIX}/share/udonlibc")
  set(_UDONLIBC_INCLUDE_DIRS "${_UDONLIBC_ROOT}/include")
  set(_UDONLIBC_DEFAULT_LINK_LIBRARY "${_UDONLIBC_ROOT}/udonlibc.mlirbc")
  set(_UDONLIBC_SOURCES_FILE "${_UDONLIBC_ROOT}/UdonLibCSources.cmake")
else()
  set(_UDONLIBC_INCLUDE_DIRS
      "${_UDONLIBC_SOURCE_HINT}/libraries/udonlibc/include"
      "${_UDONLIBC_SOURCE_HINT}/third_party/picolibc/libc/include")
  set(_UDONLIBC_DEFAULT_LINK_LIBRARY
      "${_UDONLIBC_SOURCE_HINT}/build/udoncl/libraries/udonlibc/udonlibc.mlirbc")
  set(_UDONLIBC_SOURCES_FILE
      "${_UDONLIBC_SOURCE_HINT}/libraries/udonlibc/UdonLibCSources.cmake")
endif()

set(UDONLIBC_LINK_LIBRARY "${UDONLIBC_LINK_LIBRARY}" CACHE FILEPATH
    "Path to the UdonLibC Host link library (udonlibc.mlirbc)")
if(NOT UDONLIBC_LINK_LIBRARY)
  set(UDONLIBC_LINK_LIBRARY "${_UDONLIBC_DEFAULT_LINK_LIBRARY}" CACHE FILEPATH
      "Path to the UdonLibC Host link library (udonlibc.mlirbc)" FORCE)
endif()
if(NOT EXISTS "${UDONLIBC_LINK_LIBRARY}")
  message(FATAL_ERROR
    "UdonLibC link library does not exist: ${UDONLIBC_LINK_LIBRARY}. Build "
    "the udonlibc target of UdonCL or set UDONLIBC_LINK_LIBRARY.")
endif()
# UDONLIBC_COMPILE_DEFINITIONS
include("${_UDONLIBC_SOURCES_FILE}")

if(NOT TARGET udonlibc_libc)
  udoncl_add_host_library(udonlibc_libc)
  target_include_directories(udonlibc_libc INTERFACE ${_UDONLIBC_INCLUDE_DIRS})
  target_compile_definitions(udonlibc_libc INTERFACE
    ${UDONLIBC_COMPILE_DEFINITIONS})
  set_property(TARGET udonlibc_libc PROPERTY UDONCL_HOST_LINK_LIBRARIES
               "${UDONLIBC_LINK_LIBRARY}")
endif()
if(NOT TARGET UdonLibC::libc)
  add_library(UdonLibC::libc ALIAS udonlibc_libc)
endif()

set(UdonLibC_VERSION 0.1.0)
set(UdonLibC_INCLUDE_DIRS "${_UDONLIBC_INCLUDE_DIRS}")
set(UdonLibC_FOUND TRUE)
