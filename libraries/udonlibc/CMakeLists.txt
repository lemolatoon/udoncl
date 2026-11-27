# Builds UdonLibC into one Host link library (udonlibc.mlirbc): the selected
# Picolibc sources are compiled with the Host flags of udoncl_add_host_library,
# linked with llvm-link and imported with udonclc --emit-host-link-library.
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

# Every vendored Picolibc header and the UdonLibC configuration.
file(GLOB_RECURSE _headers CONFIGURE_DEPENDS
     "${_picolibc}/libc/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h")

set(_objects)
foreach(_source IN LISTS UDONLIBC_PICOLIBC_SOURCES)
  string(MAKE_C_IDENTIFIER "${_source}" _name)
  set(_object "${CMAKE_CURRENT_BINARY_DIR}/objects/${_name}.bc")
  add_custom_command(
    OUTPUT "${_object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/objects"
    COMMAND "${UDONLIBC_CLANG}" ${_flags} -emit-llvm -c "${_picolibc}/${_source}"
            -o "${_object}"
    DEPENDS "${_picolibc}/${_source}" ${_headers}
    COMMENT "Compiling UdonLibC source ${_source}"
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
add_custom_target(udonlibc ALL DEPENDS "${UDONLIBC_LINK_LIBRARY}")

install(FILES "${UDONLIBC_LINK_LIBRARY}"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc"
  COMPONENT UdonCLCompiler)
# The headers go to their own directory: only Host C that links
# UdonLibC::libc sees them, never the other UdonCL headers' consumers.
foreach(_include IN LISTS UDONLIBC_INCLUDE_DIRECTORIES)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/${_include}/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc/include"
    COMPONENT UdonCLCompiler
    FILES_MATCHING PATTERN "*.h")
endforeach()
install(FILES "${_picolibc}/COPYING.picolibc"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/UdonCL"
  RENAME Picolibc.COPYING
  COMPONENT UdonCLCompiler)
# The configuration consumers are compiled with (UdonLibCConfig.cmake).
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/UdonLibCSources.cmake"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonlibc"
  COMPONENT UdonCLCompiler)
