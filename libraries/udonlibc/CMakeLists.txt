# Builds UdonLibC into Host link libraries. udonlibc.mlirbc: the selected
# Picolibc sources and the UdonLibC C sources are compiled with the Host flags
# of udoncl_add_host_library, linked with llvm-link and imported with udonclc
# --emit-host-link-library. udonlibc-<name>.mlirbc: each MLIR module of Udon
# extern stubs (UDONLIBC_EXTERN_STUBS), verified and written as bytecode by
# udoncl-opt.
# udoncl_add_unity_library links only the functions a Host uses (archive
# semantics, --host-link-library), so the library is built once here and
# installed instead of being compiled as Host sources of every consumer.
include("${CMAKE_CURRENT_SOURCE_DIR}/UdonLibCSources.cmake")

# The pinned SDK tools that also compile and link the Host C of consumers.
find_program(UDONLIBC_CLANG NAMES clang
  HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)
find_program(UDONLIBC_LLVM_LINK NAMES llvm-link
  HINTS "${LLVM_TOOLS_BINARY_DIR}" NO_DEFAULT_PATH NO_CACHE REQUIRED)

set(_picolibc "${PROJECT_SOURCE_DIR}/third_party/picolibc")
# The Host flags of udoncl_add_host_library (cmake/UdonCLConfig.cmake). The
# library is freestanding, and -fno-builtin keeps Clang from turning the
# loops of memcpy and memset into calls of themselves.
set(_flags
  -target spir-unknown-unknown -x c -std=c11 -nostdlibinc
  -Xclang -fdefault-calling-conv=cdecl
  -O1 -fno-inline -fno-discard-value-names -fomit-frame-pointer
  -ffp-contract=off -ffreestanding -fno-builtin)
foreach(_definition IN LISTS UDONLIBC_COMPILE_DEFINITIONS)
  list(APPEND _flags "-D${_definition}")
endforeach()
foreach(_include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  list(APPEND _flags "-I${PROJECT_SOURCE_DIR}/${_include}")
endforeach()
foreach(_include IN LISTS UDONLIBC_PICOLIBC_PRIVATE_INCLUDE_DIRECTORIES)
  list(APPEND _flags "-I${_picolibc}/${_include}")
endforeach()
# <udoncl/export.h>: the printf engines and __udonlibc_put are
# UDONCL_NOINLINE.
list(APPEND _flags "-I${PROJECT_SOURCE_DIR}/include")

# Every vendored Picolibc header and the UdonLibC headers, and the Picolibc
# sources that UdonLibC sources include (src/malloc, src/stdio, src/stdlib).
file(GLOB_RECURSE _headers CONFIGURE_DEPENDS
     "${_picolibc}/libc/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
     "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h")
foreach(_source IN ITEMS malloc free calloc realloc)
  list(APPEND _headers "${_picolibc}/libc/stdlib/${_source}.c")
endforeach()
file(GLOB _printf_sources CONFIGURE_DEPENDS "${_picolibc}/libc/stdio/vf*.c"
     "${_picolibc}/libc/stdio/ultoa_invert.c"
     "${_picolibc}/libm/common/*.h")
list(APPEND _headers ${_printf_sources} "${_picolibc}/libc/search/bsearch.c"
     "${PROJECT_SOURCE_DIR}/include/udoncl/export.h")

# The Picolibc sources see Picolibc's headers before the UdonLibC
# replacements (stdio.h, math.h), which serve consumers and the UdonLibC
# sources: the strto* sources include Picolibc's tinystdio <stdio.h> through
# local-stdio.h. picolibc.h, which Picolibc does not ship, is still found.
set(_sources)
foreach(_source IN LISTS UDONLIBC_PICOLIBC_SOURCES)
  list(APPEND _sources "${_picolibc}/${_source}")
endforeach()
foreach(_source IN LISTS UDONLIBC_SOURCES)
  list(APPEND _sources "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
endforeach()
# The UdonLibC sources that include Picolibc sources see Picolibc's headers
# first, like the Picolibc sources.
set(_wrappers)
foreach(_source IN LISTS UDONLIBC_PICOLIBC_WRAPPER_SOURCES)
  list(APPEND _sources "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
  list(APPEND _wrappers "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
endforeach()
set(_objects)
foreach(_source IN LISTS _sources)
  file(RELATIVE_PATH _relative "${PROJECT_SOURCE_DIR}" "${_source}")
  string(MAKE_C_IDENTIFIER "${_relative}" _name)
  set(_object "${CMAKE_CURRENT_BINARY_DIR}/objects/${_name}.bc")
  set(_source_flags)
  string(FIND "${_source}" "${_picolibc}/" _picolibc_prefix)
  if(_picolibc_prefix EQUAL 0 OR _source IN_LIST _wrappers)
    set(_source_flags "-I${_picolibc}/libc/include")
  endif()
  add_custom_command(
    OUTPUT "${_object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/objects"
    COMMAND "${UDONLIBC_CLANG}" ${_source_flags} ${_flags} -emit-llvm -c
            "${_source}" -o "${_object}"
    DEPENDS "${_source}" ${_headers}
    COMMENT "Compiling UdonLibC source ${_relative}"
    VERBATIM)
  list(APPEND _objects "${_object}")
endforeach()

set(_module "${CMAKE_CURRENT_BINARY_DIR}/udonlibc.bc")
add_custom_command(
  OUTPUT "${_module}"
  COMMAND "${UDONLIBC_LLVM_LINK}" ${_objects} -o "${_module}"
  DEPENDS ${_objects}
  COMMENT "Linking UdonLibC"
  VERBATIM)
set(UDONLIBC_LINK_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/udonlibc.mlirbc")
add_custom_command(
  OUTPUT "${UDONLIBC_LINK_LIBRARY}"
  COMMAND vrccl --emit-host-link-library --host-llvm "${_module}"
          -o "${UDONLIBC_LINK_LIBRARY}"
  DEPENDS vrccl "${_module}"
  COMMENT "Importing UdonLibC as a Host link library"
  VERBATIM)
set(_link_libraries "${UDONLIBC_LINK_LIBRARY}")
foreach(_stubs IN LISTS UDONLIBC_EXTERN_STUBS)
  get_filename_component(_name "${_stubs}" NAME_WE)
  set(_library "${CMAKE_CURRENT_BINARY_DIR}/udonlibc-${_name}.mlirbc")
  add_custom_command(
    OUTPUT "${_library}"
    COMMAND vrc-opt "${CMAKE_CURRENT_SOURCE_DIR}/${_stubs}" --emit-bytecode
            -o "${_library}"
    DEPENDS vrc-opt "${CMAKE_CURRENT_SOURCE_DIR}/${_stubs}"
    COMMENT "Writing the UdonLibC extern stubs ${_stubs}"
    VERBATIM)
  list(APPEND _link_libraries "${_library}")
endforeach()
add_custom_target(udonlibc ALL DEPENDS ${_link_libraries})

install(FILES ${_link_libraries}
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc"
  COMPONENT UdonCLCompiler)
# The headers go to their own directory: only Host C that links
# UdonLibC::libc sees them, never the other UdonCL headers' consumers. The
# UdonLibC headers replace the Picolibc headers of the same name (stdio.h).
file(GLOB _replacements RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
     CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h")
foreach(_include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  set(_excludes)
  if(NOT _include STREQUAL "libraries/udonlibc/include")
    foreach(_replacement IN LISTS _replacements)
      string(REPLACE "." "\." _replacement "${_replacement}")
      list(APPEND _excludes REGEX "/${_include}/${_replacement}$" EXCLUDE)
    endforeach()
  endif()
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/${_include}/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc/include"
    COMPONENT UdonCLCompiler
    FILES_MATCHING PATTERN "*.h" ${_excludes})
endforeach()
install(FILES "${_picolibc}/COPYING.picolibc"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/UdonCL"
  RENAME Picolibc.COPYING
  COMPONENT UdonCLCompiler)
# The Host C sources of the malloc arena and of the stdio backends, which
# consumers compile.
foreach(_source IN LISTS UDONLIBC_HEAP_SOURCES UDONLIBC_STDIO_BUFFER_SOURCES
                         UDONLIBC_STDIO_DEBUGLOG_SOURCES)
  get_filename_component(_directory "${_source}" DIRECTORY)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${_source}"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc/${_directory}"
    COMPONENT UdonCLCompiler)
endforeach()
# The configuration consumers are compiled with (UdonLibCConfig.cmake).
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/UdonLibCSources.cmake"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc"
  COMPONENT UdonCLCompiler)
