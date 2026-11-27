include_guard(GLOBAL)
include(CMakeFindDependencyMacro)

find_dependency(UdonCL 0.1 CONFIG)

# UdonLibC is the C standard library of Host C (docs/architecture/host-libc.md):
# Picolibc built once, with UdonCL, into the Host link library
# udonlibc.mlirbc. UdonLibC::libc carries its headers, its compile
# definitions and the link library. A Host library links it like any CMake
# library, and its sources are compiled with the UdonLibC headers:
#
#   udoncl_add_host_library(app host.c)
#   target_link_libraries(app INTERFACE UdonLibC::libc)
#   udoncl_add_unity_library(app_unity HOST_LIBRARIES app)
#
# An aggregate Host library may also name it next to its sources
# (UDONCL_HOST_LIBRARIES app_sources UdonLibC::libc).
# udonclc links only the library functions the Host uses.
#
# malloc, free, calloc and realloc are Picolibc's nano-malloc in the link
# library. They take memory from sbrk, which UdonLibC::heap defines over a
# static arena of UDONLIBC_HEAP_BYTES bytes (default 65536). It links
# UdonLibC::libc, and its Host C source joins the unit of the linking Host
# library, whose definitions set the size:
#
#   target_link_libraries(app INTERFACE UdonLibC::heap)
#   target_compile_definitions(app INTERFACE UDONLIBC_HEAP_BYTES=16384)
#
# UdonLibC::stdio_buffer is the stdio buffer backend: Host C sources that
# define the stdio hooks udonlibc_write and udonlibc_read over ring buffers
# and export udonlibc_stdio_drain, udonlibc_stdio_pending and
# udonlibc_stdio_feed to U#. It links UdonLibC::libc, and its sources join
# the unit of the linking Host library, whose definitions apply to them
# (UDONLIBC_STDIO_BUFFER_BYTES, default 4096 bytes per stream):
#
#   target_link_libraries(app INTERFACE UdonLibC::stdio_buffer)
#   target_compile_definitions(app INTERFACE UDONLIBC_STDIO_BUFFER_BYTES=1024)
#
# UdonLibC::stdio_debuglog is the Debug.Log backend: Host C sources that
# define the stdio hooks to log each line of stdout with
# UnityEngine.Debug.Log and each line of stderr with Debug.LogError. Its
# sources join the unit of the linking Host library too
# (UDONLIBC_STDIO_DEBUGLOG_LINE_BYTES, default 256 bytes per line). A Host
# links at most one backend:
#
#   target_link_libraries(app INTERFACE UdonLibC::stdio_debuglog)
get_filename_component(_UDONLIBC_CONFIG_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(_UDONLIBC_INSTALL_PREFIX "${_UDONLIBC_CONFIG_DIR}/../../.." ABSOLUTE)
get_filename_component(_UDONLIBC_SOURCE_HINT "${_UDONLIBC_CONFIG_DIR}/.." ABSOLUTE)

if(EXISTS "${_UDONLIBC_INSTALL_PREFIX}/share/udonlibc/include/picolibc.h")
  set(_UDONLIBC_ROOT "${_UDONLIBC_INSTALL_PREFIX}/share/udonlibc")
  set(_UDONLIBC_SOURCE_ROOT "${_UDONLIBC_ROOT}")
  set(_UDONLIBC_INCLUDE_DIRS "${_UDONLIBC_ROOT}/include")
  set(_UDONLIBC_DEFAULT_LINK_LIBRARY "${_UDONLIBC_ROOT}/udonlibc.mlirbc")
  set(_UDONLIBC_SOURCES_FILE "${_UDONLIBC_ROOT}/UdonLibCSources.cmake")
else()
  set(_UDONLIBC_SOURCE_ROOT "${_UDONLIBC_SOURCE_HINT}/libraries/udonlibc")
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
# UDONLIBC_COMPILE_DEFINITIONS, UDONLIBC_EXTERN_STUBS, UDONLIBC_HEAP_SOURCES,
# UDONLIBC_STDIO_BUFFER_SOURCES, UDONLIBC_STDIO_DEBUGLOG_SOURCES
include("${_UDONLIBC_SOURCES_FILE}")
# The Udon extern stub libraries (udonlibc-mathf.mlirbc, ...) are built and
# installed next to udonlibc.mlirbc.
get_filename_component(_UDONLIBC_LINK_DIR "${UDONLIBC_LINK_LIBRARY}" DIRECTORY)
set(_UDONLIBC_LINK_LIBRARIES "${UDONLIBC_LINK_LIBRARY}")
foreach(_stubs IN LISTS UDONLIBC_EXTERN_STUBS)
  get_filename_component(_name "${_stubs}" NAME_WE)
  set(_library "${_UDONLIBC_LINK_DIR}/udonlibc-${_name}.mlirbc")
  if(NOT EXISTS "${_library}")
    message(FATAL_ERROR
      "UdonLibC link library does not exist: ${_library}. Build the "
      "udonlibc target of UdonCL.")
  endif()
  list(APPEND _UDONLIBC_LINK_LIBRARIES "${_library}")
endforeach()

if(NOT TARGET udonlibc_libc)
  udoncl_add_host_library(udonlibc_libc)
  target_include_directories(udonlibc_libc INTERFACE ${_UDONLIBC_INCLUDE_DIRS})
  target_compile_definitions(udonlibc_libc INTERFACE
    ${UDONLIBC_COMPILE_DEFINITIONS})
  set_property(TARGET udonlibc_libc PROPERTY UDONCL_HOST_LINK_LIBRARIES
               ${_UDONLIBC_LINK_LIBRARIES})
endif()
if(NOT TARGET UdonLibC::libc)
  add_library(UdonLibC::libc ALIAS udonlibc_libc)
endif()

# The arena of malloc is compiled as Host sources of its consumers. It is
# not part of UdonLibC::libc: udonclc keeps an unreferenced Host global in
# the raw heap, so the arena would cost every Host that never calls malloc.
if(NOT TARGET udonlibc_heap)
  set(_UDONLIBC_HEAP_SOURCES)
  foreach(_source IN LISTS UDONLIBC_HEAP_SOURCES)
    list(APPEND _UDONLIBC_HEAP_SOURCES "${_UDONLIBC_SOURCE_ROOT}/${_source}")
  endforeach()
  udoncl_add_host_library(udonlibc_heap ${_UDONLIBC_HEAP_SOURCES})
  target_link_libraries(udonlibc_heap INTERFACE UdonLibC::libc)
endif()
if(NOT TARGET UdonLibC::heap)
  add_library(UdonLibC::heap ALIAS udonlibc_heap)
endif()

# The stdio buffer backend is compiled as Host sources of its consumers.
if(NOT TARGET udonlibc_stdio_buffer)
  set(_UDONLIBC_STDIO_BUFFER_SOURCES)
  foreach(_source IN LISTS UDONLIBC_STDIO_BUFFER_SOURCES)
    list(APPEND _UDONLIBC_STDIO_BUFFER_SOURCES
         "${_UDONLIBC_SOURCE_ROOT}/${_source}")
  endforeach()
  udoncl_add_host_library(udonlibc_stdio_buffer
                          ${_UDONLIBC_STDIO_BUFFER_SOURCES})
  target_link_libraries(udonlibc_stdio_buffer INTERFACE UdonLibC::libc)
endif()
if(NOT TARGET UdonLibC::stdio_buffer)
  add_library(UdonLibC::stdio_buffer ALIAS udonlibc_stdio_buffer)
endif()

# The Debug.Log backend is compiled as Host sources of its consumers.
if(NOT TARGET udonlibc_stdio_debuglog)
  set(_UDONLIBC_STDIO_DEBUGLOG_SOURCES)
  foreach(_source IN LISTS UDONLIBC_STDIO_DEBUGLOG_SOURCES)
    list(APPEND _UDONLIBC_STDIO_DEBUGLOG_SOURCES
         "${_UDONLIBC_SOURCE_ROOT}/${_source}")
  endforeach()
  udoncl_add_host_library(udonlibc_stdio_debuglog
                          ${_UDONLIBC_STDIO_DEBUGLOG_SOURCES})
  target_link_libraries(udonlibc_stdio_debuglog INTERFACE UdonLibC::libc)
endif()
if(NOT TARGET UdonLibC::stdio_debuglog)
  add_library(UdonLibC::stdio_debuglog ALIAS udonlibc_stdio_debuglog)
endif()

set(UdonLibC_VERSION 0.1.0)
set(UdonLibC_INCLUDE_DIRS "${_UDONLIBC_INCLUDE_DIRS}")
set(UdonLibC_FOUND TRUE)
