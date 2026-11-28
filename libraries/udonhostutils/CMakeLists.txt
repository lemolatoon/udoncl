# Builds UdonHostUtils into the Host link library udonhostutils.mlirbc: the
# C sources (UDONHOSTUTILS_SOURCES) are compiled with the Host flags of
# udoncl_add_host_library, linked with llvm-link and imported with udonclc
# --emit-host-link-library. udoncl_add_unity_library links only the helpers
# a Host uses (archive semantics, --host-link-library), so the library is
# built once here and installed instead of being compiled as Host sources of
# every consumer. The sources use no UdonCL annotations; a link library may
# use only UDONCL_NOINLINE. The Udon array and string accessors of
# <udoncl/array.h> and <udoncl/string.h> stay declarations that the Host
# lowers after linking.
include("${CMAKE_CURRENT_SOURCE_DIR}/UdonHostUtilsSources.cmake")

# The pinned SDK tools that also compile and link the Host C of consumers.
find_program(UDONHOSTUTILS_CLANG NAMES clang
  HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
find_program(UDONHOSTUTILS_LLVM_LINK NAMES llvm-link
  HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)

# The Host flags of udoncl_add_host_library (cmake/UdonCLConfig.cmake). The
# library is freestanding, and -fno-builtin keeps Clang from turning its
# copy loops into calls of memcpy, which no Host defines without UdonLibC.
set(_flags
  -target spir-unknown-unknown -x c -std=c11 -nostdlibinc
  -Xclang -fdefault-calling-conv=cdecl
  -O1 -fno-inline -fno-discard-value-names -fomit-frame-pointer
  -ffp-contract=off -ffreestanding -fno-builtin
  "-I${PROJECT_SOURCE_DIR}/include")
foreach(_include IN LISTS UDONHOSTUTILS_INCLUDE_DIRECTORIES)
  list(APPEND _flags "-I${PROJECT_SOURCE_DIR}/${_include}")
endforeach()

file(GLOB_RECURSE _headers CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
     "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
     "${PROJECT_SOURCE_DIR}/include/udoncl/*.h")
set(_objects)
foreach(_source IN LISTS UDONHOSTUTILS_SOURCES)
  string(MAKE_C_IDENTIFIER "${_source}" _name)
  set(_object "${CMAKE_CURRENT_BINARY_DIR}/objects/${_name}.bc")
  add_custom_command(
    OUTPUT "${_object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/objects"
    COMMAND "${UDONHOSTUTILS_CLANG}" ${_flags} -emit-llvm -c
            "${CMAKE_CURRENT_SOURCE_DIR}/${_source}" -o "${_object}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${_source}" ${_headers}
    COMMENT "Compiling UdonHostUtils source ${_source}"
    VERBATIM)
  list(APPEND _objects "${_object}")
endforeach()

set(_module "${CMAKE_CURRENT_BINARY_DIR}/udonhostutils.bc")
add_custom_command(
  OUTPUT "${_module}"
  COMMAND "${UDONHOSTUTILS_LLVM_LINK}" ${_objects} -o "${_module}"
  DEPENDS ${_objects}
  COMMENT "Linking UdonHostUtils"
  VERBATIM)
set(UDONHOSTUTILS_LINK_LIBRARY
    "${CMAKE_CURRENT_BINARY_DIR}/udonhostutils.mlirbc")
add_custom_command(
  OUTPUT "${UDONHOSTUTILS_LINK_LIBRARY}"
  COMMAND vrccl --emit-host-link-library --host-llvm "${_module}"
          -o "${UDONHOSTUTILS_LINK_LIBRARY}"
  DEPENDS vrccl "${_module}"
  COMMENT "Importing UdonHostUtils as a Host link library"
  VERBATIM)
set(_link_libraries "${UDONHOSTUTILS_LINK_LIBRARY}")
# Each module of Udon extern stubs is verified and written as bytecode into
# its own link library, udonhostutils-<name>.mlirbc.
foreach(_stubs IN LISTS UDONHOSTUTILS_EXTERN_STUBS)
  get_filename_component(_name "${_stubs}" NAME_WE)
  set(_library "${CMAKE_CURRENT_BINARY_DIR}/udonhostutils-${_name}.mlirbc")
  add_custom_command(
    OUTPUT "${_library}"
    COMMAND vrc-opt "${CMAKE_CURRENT_SOURCE_DIR}/${_stubs}" --emit-bytecode
            -o "${_library}"
    DEPENDS vrc-opt "${CMAKE_CURRENT_SOURCE_DIR}/${_stubs}"
    COMMENT "Writing the UdonHostUtils extern stubs ${_stubs}"
    VERBATIM)
  list(APPEND _link_libraries "${_library}")
endforeach()
add_custom_target(udonhostutils ALL DEPENDS ${_link_libraries})

install(FILES ${_link_libraries}
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonhostutils"
  COMPONENT UdonCLCompiler)
# The headers go to their own directory: only Host C that links
# UdonHostUtils::utils sees them.
foreach(_include IN LISTS UDONHOSTUTILS_INCLUDE_DIRECTORIES)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/${_include}/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/udonhostutils/include"
    COMPONENT UdonCLCompiler
    FILES_MATCHING PATTERN "*.h")
endforeach()
