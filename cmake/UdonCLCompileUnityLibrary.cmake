foreach(_required IN ITEMS UDONCL_COMPILER
                           UDONCL_OUTPUT_DIRECTORY UDONCL_BUILD_ROOT
                           UDONCL_RUNTIME_VALIDATION)
  if(NOT DEFINED ${_required} OR "${${_required}}" STREQUAL "")
    message(FATAL_ERROR "${_required} is required")
  endif()
endforeach()
if((NOT DEFINED UDONCL_HOST_MODULE OR "${UDONCL_HOST_MODULE}" STREQUAL "") AND
   (NOT DEFINED UDONCL_HOST_MLIR OR "${UDONCL_HOST_MLIR}" STREQUAL ""))
  message(FATAL_ERROR "UDONCL_HOST_MODULE or UDONCL_HOST_MLIR is required")
endif()

if(UDONCL_RUNTIME_VALIDATION)
  set(_runtime_validation_argument --runtime-validation)
else()
  set(_runtime_validation_argument --no-runtime-validation)
endif()
set(_intermediate_ir_argument)
if(UDONCL_OMIT_INTERMEDIATE_IR)
  set(_intermediate_ir_argument --omit-intermediate-ir)
endif()
set(_library_arguments)
foreach(_setting IN ITEMS BINDING_NAMESPACE BINDING_CLASS DEVICE_TEXEL_FORMAT
                          DEVICE_WORK_BUDGET CAPTURE_DISPATCH_SITES)
  if(DEFINED UDONCL_${_setting} AND NOT "${UDONCL_${_setting}}" STREQUAL "")
    string(TOLOWER "${_setting}" _option)
    string(REPLACE "_" "-" _option "${_option}")
    list(APPEND _library_arguments "--${_option}=${UDONCL_${_setting}}")
  endif()
endforeach()
cmake_path(ABSOLUTE_PATH UDONCL_BUILD_ROOT NORMALIZE
           OUTPUT_VARIABLE _build_root)
cmake_path(ABSOLUTE_PATH UDONCL_OUTPUT_DIRECTORY NORMALIZE
           OUTPUT_VARIABLE _output_directory)
foreach(_path IN ITEMS _build_root _output_directory)
  cmake_path(HAS_FILENAME ${_path} _has_filename)
  if(NOT _has_filename)
    cmake_path(GET ${_path} PARENT_PATH ${_path})
  endif()
endforeach()
cmake_path(IS_PREFIX _build_root "${_output_directory}" _output_is_in_build_tree)
if(NOT _output_is_in_build_tree OR
   _output_directory STREQUAL _build_root OR NOT IS_DIRECTORY "${_build_root}")
  message(FATAL_ERROR
    "Refusing to replace UdonCL output outside the CMake build tree: "
    "${_output_directory}")
endif()

# The output may not exist yet. Check the physical location of its closest
# existing ancestor before creating or moving anything.
set(_existing_path "${_output_directory}")
while(NOT EXISTS "${_existing_path}" AND NOT IS_SYMLINK "${_existing_path}")
  cmake_path(GET _existing_path PARENT_PATH _existing_path)
endwhile()
file(REAL_PATH "${_build_root}" _real_build_root)
file(REAL_PATH "${_existing_path}" _real_existing_path)
cmake_path(IS_PREFIX _real_build_root "${_real_existing_path}" NORMALIZE
           _output_is_in_real_build_tree)
if(NOT _output_is_in_real_build_tree)
  message(FATAL_ERROR
    "Refusing to replace UdonCL output outside the CMake build tree: "
    "${_output_directory}")
endif()

set(_device_argument)
if(DEFINED UDONCL_DEVICE_MODULE AND NOT "${UDONCL_DEVICE_MODULE}" STREQUAL "")
  set(_device_argument --device-llvm "${UDONCL_DEVICE_MODULE}")
endif()
# One static tensor directory per ONNX Host, in the order of the Hosts.
set(_static_tensor_argument)
if(DEFINED UDONCL_STATIC_TENSOR_DIRECTORY)
  foreach(_directory IN LISTS UDONCL_STATIC_TENSOR_DIRECTORY)
    list(APPEND _static_tensor_argument --static-tensor-directory
         "${_directory}")
  endforeach()
endif()
set(_host_buffer_plan_argument)
if(DEFINED UDONCL_HOST_BUFFER_PLAN AND
   NOT "${UDONCL_HOST_BUFFER_PLAN}" STREQUAL "")
  set(_host_buffer_plan_argument --host-buffer-plan
      "${UDONCL_HOST_BUFFER_PLAN}")
endif()
set(_host_arguments)
# The ONNX Host of each model; udonclc links several into one.
if(DEFINED UDONCL_HOST_MLIR)
  foreach(_host_mlir IN LISTS UDONCL_HOST_MLIR)
    list(APPEND _host_arguments --host-mlir "${_host_mlir}")
  endforeach()
endif()
if(DEFINED UDONCL_HOST_MODULE AND NOT "${UDONCL_HOST_MODULE}" STREQUAL "")
  list(APPEND _host_arguments --host-llvm "${UDONCL_HOST_MODULE}")
endif()
if(DEFINED UDONCL_HOST_LINK_LIBRARIES)
  foreach(_link_library IN LISTS UDONCL_HOST_LINK_LIBRARIES)
    list(APPEND _host_arguments --host-link-library "${_link_library}")
  endforeach()
endif()
if(DEFINED UDONCL_HOST_RUNTIME_MODULE AND
   NOT "${UDONCL_HOST_RUNTIME_MODULE}" STREQUAL "")
  list(APPEND _host_arguments --host-library-llvm
       "${UDONCL_HOST_RUNTIME_MODULE}")
endif()
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef _suffix)
set(_staging "${_output_directory}.tmp-${_suffix}")
if(EXISTS "${_staging}" OR IS_SYMLINK "${_staging}")
  message(FATAL_ERROR "Artifact staging directory already exists: ${_staging}")
endif()
file(MAKE_DIRECTORY "${_staging}")

function(_udoncl_run_artifact_stage mode)
  execute_process(
    COMMAND "${UDONCL_COMPILER}" "${mode}" ${ARGN}
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr)
  if(NOT _result STREQUAL "0")
    file(REMOVE_RECURSE "${_staging}")
    message(FATAL_ERROR
      "udonclc ${mode} failed with exit code ${_result}\n${_stdout}${_stderr}")
  endif()
endfunction()

_udoncl_run_artifact_stage(--emit-linked-artifact
  ${_library_arguments} ${_host_arguments} ${_device_argument}
  ${_static_tensor_argument} ${_host_buffer_plan_argument}
  ${_runtime_validation_argument} ${_intermediate_ir_argument}
  -o "${_staging}/linked")
_udoncl_run_artifact_stage(--finalize-artifact
  "${_staging}/linked/artifact.mlir" -o "${_staging}/finalized")
_udoncl_run_artifact_stage(--export-unity-artifact
  "${_staging}/finalized/artifact.mlir" -o "${_staging}/exported")

foreach(_output IN ITEMS manifest.json host.uasm display.shader)
  if(NOT EXISTS "${_staging}/exported/${_output}")
    file(REMOVE_RECURSE "${_staging}")
    message(FATAL_ERROR "udonclc export succeeded without producing ${_output}")
  endif()
endforeach()

# Prepare a complete replacement before moving the last successful export.
set(_previous "${_staging}/previous")
if(EXISTS "${_output_directory}" OR IS_SYMLINK "${_output_directory}")
  file(RENAME "${_output_directory}" "${_previous}" RESULT _saved)
  if(NOT _saved STREQUAL "0")
    file(REMOVE_RECURSE "${_staging}")
    message(FATAL_ERROR "Cannot move the previous UdonCL artifact: ${_saved}")
  endif()
endif()
file(RENAME "${_staging}/exported" "${_output_directory}" RESULT _published
     NO_REPLACE)
if(NOT _published STREQUAL "0")
  if(EXISTS "${_previous}" OR IS_SYMLINK "${_previous}")
    file(RENAME "${_previous}" "${_output_directory}" RESULT _restored
         NO_REPLACE)
    if(NOT _restored STREQUAL "0")
      message(FATAL_ERROR "Cannot publish the UdonCL artifact: ${_published}\n"
        "Cannot restore the previous artifact at ${_previous}: ${_restored}")
    endif()
  endif()
  file(REMOVE_RECURSE "${_staging}")
  message(FATAL_ERROR "Cannot publish the UdonCL artifact: ${_published}")
endif()
if(IS_SYMLINK "${_previous}")
  file(REMOVE "${_previous}")
endif()
file(REMOVE_RECURSE "${_staging}")
