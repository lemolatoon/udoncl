include_guard(GLOBAL)

set(UDONCL_TRITON_PYTHON_EXECUTABLE "${UDONCL_TRITON_PYTHON_EXECUTABLE}" CACHE STRING
    "Python executable with Triton 3.9.0, in the WSL distro when selected")
set(UDONCL_TRITON_WSL_DISTRIBUTION "${UDONCL_TRITON_WSL_DISTRIBUTION}" CACHE STRING
    "Optional WSL distribution for the Triton Python frontend on Windows")

function(_udoncl_triton_wsl_path output path)
  execute_process(
    COMMAND ${_python_prefix} wslpath -a -u "${path}"
    OUTPUT_VARIABLE _wsl_path OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _status ERROR_VARIABLE _error)
  if(NOT _status EQUAL 0 OR NOT _wsl_path)
    message(FATAL_ERROR "Cannot translate Triton path '${path}' for WSL: ${_error}")
  endif()
  set(${output} "${_wsl_path}" PARENT_SCOPE)
endfunction()

function(udoncl_add_triton_library target)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "CONFIGURE_DEVICE"
    "SOURCE;TTIR;LAUNCH_METADATA;KERNEL_NAME;SIGNATURE;NUM_WARPS;GRID"
    "BUFFER_SIZES;DEPENDS")
  if(ARG_UNPARSED_ARGUMENTS OR ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "Invalid arguments to udoncl_add_triton_library: ${ARG_UNPARSED_ARGUMENTS} ${ARG_KEYWORDS_MISSING_VALUES}")
  endif()
  if((ARG_SOURCE AND ARG_TTIR) OR (NOT ARG_SOURCE AND NOT ARG_TTIR))
    message(FATAL_ERROR "udoncl_add_triton_library requires exactly one of SOURCE or TTIR")
  endif()
  list(JOIN ARG_BUFFER_SIZES "," _buffer_sizes)
  if(NOT _buffer_sizes MATCHES "^[1-9][0-9]*(,[1-9][0-9]*)*$")
    message(FATAL_ERROR "BUFFER_SIZES must give each pointer argument's positive capacity in elements")
  endif()
  if(NOT UDONCL_OPT_EXECUTABLE OR NOT EXISTS "${UDONCL_OPT_EXECUTABLE}")
    message(FATAL_ERROR "udoncl_add_triton_library requires UDONCL_OPT_EXECUTABLE built with Triton support")
  endif()

  set(_directory "${CMAKE_CURRENT_BINARY_DIR}/udoncl-triton/${target}")
  set(_lower_driver "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/UdonCLLowerTriton.cmake")
  set(_device "${_directory}/device.mlir")
  set(_launcher "${_directory}/launcher.mlir")
  if(ARG_SOURCE)
    if(NOT ARG_KERNEL_NAME OR NOT ARG_SIGNATURE OR NOT ARG_GRID OR ARG_LAUNCH_METADATA)
      message(FATAL_ERROR "SOURCE requires KERNEL_NAME, SIGNATURE and GRID and generates its own LAUNCH_METADATA")
    endif()
    cmake_path(ABSOLUTE_PATH ARG_SOURCE NORMALIZE OUTPUT_VARIABLE _source)
    if(NOT EXISTS "${_UDONCL_TRITON_EXPORTER}")
      message(FATAL_ERROR "Triton Python exporter is missing: ${_UDONCL_TRITON_EXPORTER}")
    endif()
    set(_ttir "${_directory}/kernel.ttir")
    set(_metadata "${_directory}/launch.json")
    set(_python "${UDONCL_TRITON_PYTHON_EXECUTABLE}")
    set(_python_dependency)
    set(_python_prefix)
    set(_exporter "${_UDONCL_TRITON_EXPORTER}")
    set(_python_source "${_source}")
    set(_python_ttir "${_ttir}")
    set(_python_metadata "${_metadata}")
    if(UDONCL_TRITON_WSL_DISTRIBUTION)
      if(NOT CMAKE_HOST_WIN32)
        message(FATAL_ERROR "UDONCL_TRITON_WSL_DISTRIBUTION is only used from Windows")
      endif()
      find_program(_wsl NAMES wsl.exe REQUIRED)
      set(_python_prefix "${_wsl}" --distribution "${UDONCL_TRITON_WSL_DISTRIBUTION}" --exec)
      if(NOT _python)
        set(_python python3)
      endif()
      foreach(_path IN ITEMS _exporter _python_source _python_ttir _python_metadata)
        _udoncl_triton_wsl_path(${_path} "${${_path}}")
      endforeach()
    else()
      if(NOT _python)
        find_package(Python3 3.11...<3.16 REQUIRED COMPONENTS Interpreter)
        set(_python "${Python3_EXECUTABLE}")
      endif()
      if(IS_ABSOLUTE "${_python}")
        set(_python_dependency "${_python}")
      endif()
    endif()
    set(_warp_arguments)
    if(DEFINED ARG_NUM_WARPS)
      list(APPEND _warp_arguments --num-warps "${ARG_NUM_WARPS}")
    endif()
    set(_export_command ${_python_prefix} "${_python}" "${_exporter}" "${_python_source}"
        --kernel-name "${ARG_KERNEL_NAME}" --signature "${ARG_SIGNATURE}"
        --grid "${ARG_GRID}" ${_warp_arguments} --output "${_python_ttir}"
        --launch-metadata "${_python_metadata}")
    set(_export_inputs "${_source}" "${_UDONCL_TRITON_EXPORTER}" ${_python_dependency})
    if(NOT ARG_CONFIGURE_DEVICE)
      add_custom_command(
        OUTPUT "${_ttir}" "${_metadata}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_directory}"
        COMMAND ${_export_command}
        DEPENDS ${_export_inputs} ${ARG_DEPENDS}
        COMMENT "Exporting TTIR for ${ARG_KERNEL_NAME}"
        VERBATIM)
    endif()
  else()
    if(NOT ARG_LAUNCH_METADATA OR ARG_KERNEL_NAME OR ARG_SIGNATURE OR ARG_GRID OR DEFINED ARG_NUM_WARPS)
      message(FATAL_ERROR "TTIR requires LAUNCH_METADATA and already contains its kernel and specialized signature")
    endif()
    cmake_path(ABSOLUTE_PATH ARG_TTIR NORMALIZE OUTPUT_VARIABLE _ttir)
    cmake_path(ABSOLUTE_PATH ARG_LAUNCH_METADATA NORMALIZE OUTPUT_VARIABLE _metadata)
  endif()

  set(_lower_command "${CMAKE_COMMAND}" "-DUDONCL_TRITON_OPT=${UDONCL_OPT_EXECUTABLE}"
      "-DUDONCL_TRITON_TTIR=${_ttir}" "-DUDONCL_TRITON_LAUNCH=${_metadata}"
      "-DUDONCL_TRITON_BUFFER_SIZES=${_buffer_sizes}" "-DUDONCL_TRITON_DEVICE=${_device}"
      -P "${_lower_driver}")
  if(ARG_CONFIGURE_DEVICE)
    if(NOT ARG_SOURCE)
      set(_export_inputs "${_ttir}" "${_metadata}")
    endif()
    set(_inputs ${_export_inputs} "${_lower_driver}" "${UDONCL_OPT_EXECUTABLE}" ${ARG_DEPENDS})
    set(_fingerprint_text "${_export_command}\n${_lower_command}\n")
    foreach(_input IN LISTS _inputs)
      cmake_path(ABSOLUTE_PATH _input NORMALIZE)
      if(NOT EXISTS "${_input}" OR IS_DIRECTORY "${_input}")
        message(FATAL_ERROR "CONFIGURE_DEVICE needs existing input files: ${_input}")
      endif()
      file(SHA256 "${_input}" _hash)
      string(APPEND _fingerprint_text "${_input}=${_hash}\n")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
    endforeach()
    string(SHA256 _fingerprint "${_fingerprint_text}")
    set(_stamp "${_directory}/configure-device.sha256")
    set(_last_fingerprint)
    if(EXISTS "${_stamp}")
      file(READ "${_stamp}" _last_fingerprint)
    endif()
    if(NOT _fingerprint STREQUAL _last_fingerprint OR NOT EXISTS "${_ttir}" OR
       NOT EXISTS "${_metadata}" OR NOT EXISTS "${_device}")
      file(MAKE_DIRECTORY "${_directory}")
      if(ARG_SOURCE)
        execute_process(COMMAND ${_export_command} COMMAND_ERROR_IS_FATAL ANY)
      endif()
      execute_process(COMMAND ${_lower_command} COMMAND_ERROR_IS_FATAL ANY)
      file(WRITE "${_stamp}" "${_fingerprint}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${_device}" "${_ttir}" "${_metadata}")
  else()
    add_custom_command(
      OUTPUT "${_device}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_directory}"
      COMMAND ${_lower_command}
      DEPENDS "${_ttir}" "${_metadata}" "${_lower_driver}"
        "${UDONCL_OPT_EXECUTABLE}" ${ARG_DEPENDS}
      COMMENT "Lowering Triton device library ${target}"
      VERBATIM)
  endif()
  add_custom_command(
    OUTPUT "${_launcher}"
    COMMAND "${UDONCLC_EXECUTABLE}" --emit-user-kernel-launcher "${_metadata}"
      --user-device-mlir "${_device}" -o "${_launcher}"
    DEPENDS "${_device}" "${_metadata}" "${UDONCLC_EXECUTABLE}"
    COMMENT "Generating Triton host launcher ${target}"
    VERBATIM)
  add_custom_target("${target}-triton" DEPENDS "${_device}" "${_launcher}")
  udoncl_add_device_library("${target}-device" "${_device}")
  add_library("${target}" INTERFACE)
  add_dependencies("${target}" "${target}-triton")
  set_property(TARGET "${target}" PROPERTY UDONCL_DEVICE_LIBRARIES "${target}-device")
  set_property(TARGET "${target}" PROPERTY UDONCL_HOST_LINK_LIBRARIES "${_launcher}")
  set_property(TARGET "${target}" PROPERTY UDONCL_TRITON_DEVICE_MLIR "${_device}")
  set_property(TARGET "${target}" PROPERTY UDONCL_TRITON_LOWER_INPUTS
    "${_ttir}" "${_metadata}" "${_buffer_sizes}" ${ARG_DEPENDS})
endfunction()

function(_udoncl_compile_triton_budget_variant output target library budget)
  get_target_property(_inputs "${library}" UDONCL_TRITON_LOWER_INPUTS)
  get_target_property(_name "${library}" NAME)
  list(POP_FRONT _inputs _ttir _metadata _buffer_sizes)
  set(_directory "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/triton/${_name}")
  set(_device "${_directory}/device.mlir")
  set(_driver "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/UdonCLLowerTriton.cmake")
  add_custom_command(
    OUTPUT "${_device}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_directory}"
    COMMAND "${CMAKE_COMMAND}" "-DUDONCL_TRITON_OPT=${UDONCL_OPT_EXECUTABLE}"
      "-DUDONCL_TRITON_TTIR=${_ttir}" "-DUDONCL_TRITON_LAUNCH=${_metadata}"
      "-DUDONCL_TRITON_BUFFER_SIZES=${_buffer_sizes}" "-DUDONCL_TRITON_DEVICE=${_device}"
      "-DUDONCL_DEVICE_WORK_BUDGET=${budget}" -P "${_driver}"
    DEPENDS "${_ttir}" "${_metadata}" "${_driver}" "${UDONCL_OPT_EXECUTABLE}" ${_inputs}
    COMMENT "Lowering Triton device library ${library} for the ${target} work budget"
    VERBATIM)
  set(${output} "${_device}" PARENT_SCOPE)
endfunction()
