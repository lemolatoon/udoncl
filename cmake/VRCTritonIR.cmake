include_guard(GLOBAL)

set(UDONCL_TRITON_SOURCE_DIR "" CACHE PATH "Checkout of Triton v3.9.0 for TTIR parsing")
if(NOT UDONCL_TRITON_SOURCE_DIR)
  return()
endif()

find_package(Git REQUIRED)
set(udoncl_triton_revision b7ddcf86c095de79527ba3098503e73158bb94bd)
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_CONFIG_COUNT
    "${GIT_EXECUTABLE}" -C "${UDONCL_TRITON_SOURCE_DIR}" rev-parse HEAD
  RESULT_VARIABLE udoncl_triton_git_status
  OUTPUT_VARIABLE udoncl_triton_head
  ERROR_VARIABLE udoncl_triton_git_error
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT udoncl_triton_git_status EQUAL 0)
  message(FATAL_ERROR "UDONCL_TRITON_SOURCE_DIR must be a Git checkout of Triton v3.9.0: ${udoncl_triton_git_error}")
endif()
if(NOT udoncl_triton_head STREQUAL udoncl_triton_revision)
  message(FATAL_ERROR "UdonCL requires Triton v3.9.0 (${udoncl_triton_revision}); found ${udoncl_triton_head}")
endif()

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/triton" "${PROJECT_BINARY_DIR}/triton-ir")
