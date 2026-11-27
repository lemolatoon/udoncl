include_guard(GLOBAL)
include(CMakeFindDependencyMacro)

find_dependency(UdonCL 0.1 CONFIG)

# UdonHostUtils holds the Udon-specific helpers of Host C
# (docs/architecture/host-libc.md), apart from the C standard library
# UdonLibC: UTF-8 and UTF-16 conversions (<udonhost/utf.h>) and bridges
# between C buffers and the Udon int[] and string (<udonhost/array.h>), and
# typed sorts over System.Array.Sort (<udonhost/sort.h>). They are built
# once, with UdonCL, into the Host link library udonhostutils.mlirbc and the
# extern stub libraries next to it (udonhostutils-sort.mlirbc).
# UdonHostUtils::utils carries its headers and the link library. A Host
# library links it like any CMake library:
#
#   udoncl_add_host_library(app host.c)
#   target_link_libraries(app INTERFACE UdonHostUtils::utils)
#   udoncl_add_unity_library(app_unity HOST_LIBRARIES app)
#
# udonclc links only the helpers the Host uses. UdonHostUtils does not need
# UdonLibC.
get_filename_component(_UDONHOSTUTILS_CONFIG_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(_UDONHOSTUTILS_INSTALL_PREFIX "${_UDONHOSTUTILS_CONFIG_DIR}/../../.." ABSOLUTE)
get_filename_component(_UDONHOSTUTILS_SOURCE_HINT "${_UDONHOSTUTILS_CONFIG_DIR}/.." ABSOLUTE)

if(EXISTS "${_UDONHOSTUTILS_INSTALL_PREFIX}/share/udonhostutils/include/udonhost/utf.h")
  set(_UDONHOSTUTILS_ROOT "${_UDONHOSTUTILS_INSTALL_PREFIX}/share/udonhostutils")
  set(_UDONHOSTUTILS_INCLUDE_DIRS "${_UDONHOSTUTILS_ROOT}/include")
  set(_UDONHOSTUTILS_DEFAULT_LINK_LIBRARY
      "${_UDONHOSTUTILS_ROOT}/udonhostutils.mlirbc")
else()
  set(_UDONHOSTUTILS_INCLUDE_DIRS
      "${_UDONHOSTUTILS_SOURCE_HINT}/libraries/udonhostutils/include")
  set(_UDONHOSTUTILS_DEFAULT_LINK_LIBRARY
      "${_UDONHOSTUTILS_SOURCE_HINT}/build/udoncl/libraries/udonhostutils/udonhostutils.mlirbc")
endif()

set(UDONHOSTUTILS_LINK_LIBRARY "${UDONHOSTUTILS_LINK_LIBRARY}" CACHE FILEPATH
    "Path to the UdonHostUtils Host link library (udonhostutils.mlirbc)")
if(NOT UDONHOSTUTILS_LINK_LIBRARY)
  set(UDONHOSTUTILS_LINK_LIBRARY "${_UDONHOSTUTILS_DEFAULT_LINK_LIBRARY}"
      CACHE FILEPATH
      "Path to the UdonHostUtils Host link library (udonhostutils.mlirbc)"
      FORCE)
endif()
if(NOT EXISTS "${UDONHOSTUTILS_LINK_LIBRARY}")
  message(FATAL_ERROR
    "UdonHostUtils link library does not exist: "
    "${UDONHOSTUTILS_LINK_LIBRARY}. Build the udonhostutils target of UdonCL "
    "or set UDONHOSTUTILS_LINK_LIBRARY.")
endif()
# The Udon extern stub libraries (UDONHOSTUTILS_EXTERN_STUBS of
# UdonHostUtilsSources.cmake) are built and installed next to
# udonhostutils.mlirbc.
get_filename_component(_UDONHOSTUTILS_LINK_DIR "${UDONHOSTUTILS_LINK_LIBRARY}"
                       DIRECTORY)
set(_UDONHOSTUTILS_LINK_LIBRARIES "${UDONHOSTUTILS_LINK_LIBRARY}")
foreach(_name IN ITEMS sort)
  set(_library "${_UDONHOSTUTILS_LINK_DIR}/udonhostutils-${_name}.mlirbc")
  if(NOT EXISTS "${_library}")
    message(FATAL_ERROR
      "UdonHostUtils link library does not exist: ${_library}. Build the "
      "udonhostutils target of UdonCL.")
  endif()
  list(APPEND _UDONHOSTUTILS_LINK_LIBRARIES "${_library}")
endforeach()

if(NOT TARGET udonhostutils_utils)
  udoncl_add_host_library(udonhostutils_utils)
  target_include_directories(udonhostutils_utils INTERFACE
    ${_UDONHOSTUTILS_INCLUDE_DIRS})
  set_property(TARGET udonhostutils_utils PROPERTY UDONCL_HOST_LINK_LIBRARIES
               ${_UDONHOSTUTILS_LINK_LIBRARIES})
endif()
if(NOT TARGET UdonHostUtils::utils)
  add_library(UdonHostUtils::utils ALIAS udonhostutils_utils)
endif()

set(UdonHostUtils_VERSION 0.1.0)
set(UdonHostUtils_INCLUDE_DIRS "${_UDONHOSTUTILS_INCLUDE_DIRS}")
set(UdonHostUtils_FOUND TRUE)
