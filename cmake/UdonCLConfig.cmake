include_guard(GLOBAL)
include(CMakeParseArguments)

get_filename_component(_UDONCL_CONFIG_DIR "${CMAKE_CURRENT_LIST_FILE}" DIRECTORY)
get_filename_component(_UDONCL_INSTALL_PREFIX "${_UDONCL_CONFIG_DIR}/../../.." ABSOLUTE)
get_filename_component(_UDONCL_SOURCE_HINT "${_UDONCL_CONFIG_DIR}/.." ABSOLUTE)
if(EXISTS "${_UDONCL_INSTALL_PREFIX}/include/udoncl/export.h")
  set(_UDONCL_INCLUDE_DIR "${_UDONCL_INSTALL_PREFIX}/include")
  set(_UDONCL_OPENCL_INCLUDE_DIR "${_UDONCL_INSTALL_PREFIX}/include")
  set(_UDONCL_RUNTIME_DIR
      "${_UDONCL_INSTALL_PREFIX}/share/udoncl/runtime")
  set(_UDONCL_ONNX_MLIR_COMPILER
      "${_UDONCL_INSTALL_PREFIX}/share/udoncl/onnx/compile_onnx_mlir.py")
  set(_UDONCL_TRITON_EXPORTER
      "${_UDONCL_INSTALL_PREFIX}/share/udoncl/triton/export_ttir.py")
else()
  set(_UDONCL_INCLUDE_DIR "${_UDONCL_SOURCE_HINT}/include")
  set(_UDONCL_OPENCL_INCLUDE_DIR
      "${_UDONCL_SOURCE_HINT}/third_party/OpenCL-Headers")
  set(_UDONCL_RUNTIME_DIR "${_UDONCL_SOURCE_HINT}/lib/Runtime/OpenCL")
  set(_UDONCL_ONNX_MLIR_COMPILER
      "${_UDONCL_SOURCE_HINT}/scripts/compile_onnx_mlir.py")
  set(_UDONCL_TRITON_EXPORTER "${_UDONCL_SOURCE_HINT}/scripts/triton/export_ttir.py")
endif()

set(UDONCLC_EXECUTABLE "${UDONCLC_EXECUTABLE}" CACHE FILEPATH
    "Path to the udonclc artifact compiler")
set(UDONCL_CLANG_EXECUTABLE "${UDONCL_CLANG_EXECUTABLE}" CACHE FILEPATH
    "Path to the pinned Clang executable")
set(UDONCL_LLVM_LINK_EXECUTABLE "${UDONCL_LLVM_LINK_EXECUTABLE}" CACHE FILEPATH
    "Path to the pinned llvm-link executable")
set(UDONCL_ONNX_FRONTEND_EXECUTABLE "${UDONCL_ONNX_FRONTEND_EXECUTABLE}"
    CACHE FILEPATH "Path to the internal UdonCL ONNX frontend")
set(UDONCL_OPT_EXECUTABLE "${UDONCL_OPT_EXECUTABLE}" CACHE FILEPATH
    "Path to the UdonCL MLIR pass driver")

if(NOT UDONCLC_EXECUTABLE)
  find_program(_UDONCLC_DISCOVERED NAMES udonclc
    HINTS
      "${_UDONCL_INSTALL_PREFIX}/bin"
      "${_UDONCL_SOURCE_HINT}/build/udoncl/tools/vrccl"
    NO_DEFAULT_PATH)
  if(_UDONCLC_DISCOVERED)
    set(UDONCLC_EXECUTABLE "${_UDONCLC_DISCOVERED}" CACHE FILEPATH
        "Path to the udonclc artifact compiler" FORCE)
  endif()
endif()
if(NOT UDONCL_CLANG_EXECUTABLE)
  find_program(_UDONCL_CLANG_DISCOVERED NAMES clang
    HINTS
      "${_UDONCL_INSTALL_PREFIX}/bin"
      "${_UDONCL_SOURCE_HINT}/.deps/llvm23/bin"
    NO_DEFAULT_PATH)
  if(_UDONCL_CLANG_DISCOVERED)
    set(UDONCL_CLANG_EXECUTABLE "${_UDONCL_CLANG_DISCOVERED}" CACHE FILEPATH
        "Path to the pinned Clang executable" FORCE)
  endif()
endif()
if(NOT UDONCL_LLVM_LINK_EXECUTABLE)
  find_program(_UDONCL_LLVM_LINK_DISCOVERED NAMES llvm-link
    HINTS
      "${_UDONCL_INSTALL_PREFIX}/bin"
      "${_UDONCL_SOURCE_HINT}/.deps/llvm23/bin"
    NO_DEFAULT_PATH)
  if(_UDONCL_LLVM_LINK_DISCOVERED)
    set(UDONCL_LLVM_LINK_EXECUTABLE "${_UDONCL_LLVM_LINK_DISCOVERED}"
        CACHE FILEPATH "Path to the pinned llvm-link executable" FORCE)
  endif()
endif()
if(NOT UDONCL_ONNX_FRONTEND_EXECUTABLE)
  find_program(_UDONCL_ONNX_FRONTEND_DISCOVERED NAMES udoncl-onnx-frontend
    HINTS
      "${_UDONCL_INSTALL_PREFIX}/bin"
      "${_UDONCL_SOURCE_HINT}/build/udoncl/tools/onnx-frontend"
    NO_DEFAULT_PATH)
  if(_UDONCL_ONNX_FRONTEND_DISCOVERED)
    set(UDONCL_ONNX_FRONTEND_EXECUTABLE
        "${_UDONCL_ONNX_FRONTEND_DISCOVERED}" CACHE FILEPATH
        "Path to the internal UdonCL ONNX frontend" FORCE)
  endif()
endif()
if(NOT UDONCL_OPT_EXECUTABLE)
  find_program(_UDONCL_OPT_DISCOVERED NAMES udoncl-opt
    HINTS
      "${_UDONCL_INSTALL_PREFIX}/bin"
      "${_UDONCL_SOURCE_HINT}/build/udoncl/tools/vrc-opt"
    NO_DEFAULT_PATH)
  if(_UDONCL_OPT_DISCOVERED)
    set(UDONCL_OPT_EXECUTABLE "${_UDONCL_OPT_DISCOVERED}" CACHE FILEPATH
        "Path to the UdonCL MLIR pass driver" FORCE)
  endif()
endif()

foreach(_tool IN ITEMS UDONCLC_EXECUTABLE UDONCL_CLANG_EXECUTABLE
                       UDONCL_LLVM_LINK_EXECUTABLE)
  if(NOT ${_tool})
    message(FATAL_ERROR
      "${_tool} was not found. Set it to the matching UdonCL compiler tool.")
  endif()
  if(NOT EXISTS "${${_tool}}")
    message(FATAL_ERROR "${_tool} does not exist: ${${_tool}}")
  endif()
endforeach()

function(_udoncl_add_source_library target kind)
  if(TARGET "${target}")
    message(FATAL_ERROR "UdonCL target '${target}' already exists")
  endif()
  add_library("${target}" INTERFACE)
  if(ARGN)
    target_sources("${target}" INTERFACE ${ARGN})
  endif()
  set_property(TARGET "${target}" PROPERTY UDONCL_SOURCE_KIND "${kind}")
endfunction()

function(udoncl_add_host_library target)
  _udoncl_add_source_library("${target}" HOST ${ARGN})
  target_include_directories("${target}" INTERFACE
    "${_UDONCL_INCLUDE_DIR}"
    "${_UDONCL_OPENCL_INCLUDE_DIR}")
endfunction()

function(udoncl_add_device_library target)
  _udoncl_add_source_library("${target}" DEVICE ${ARGN})
endfunction()

include("${CMAKE_CURRENT_LIST_DIR}/UdonCLTriton.cmake")

function(udoncl_add_onnx_mlir target)
  set(_options)
  set(_one_value MODEL)
  set(_multi_value)
  cmake_parse_arguments(PARSE_ARGV 1 _ARG "${_options}" "${_one_value}"
                        "${_multi_value}")
  if(_ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "udoncl_add_onnx_mlir received unknown arguments: ${_ARG_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT _ARG_MODEL)
    message(FATAL_ERROR "udoncl_add_onnx_mlir requires MODEL")
  endif()
  cmake_path(ABSOLUTE_PATH _ARG_MODEL BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
             NORMALIZE OUTPUT_VARIABLE _model)
  if(NOT EXISTS "${_model}")
    message(FATAL_ERROR "ONNX model does not exist: ${_model}")
  endif()
  foreach(_tool IN ITEMS UDONCL_ONNX_FRONTEND_EXECUTABLE)
    if(NOT ${_tool} OR NOT EXISTS "${${_tool}}")
      message(FATAL_ERROR
        "${_tool} is required by udoncl_add_onnx_mlir; run scripts/install_onnx_mlir.py or set it explicitly")
    endif()
  endforeach()
  if(NOT EXISTS "${_UDONCL_ONNX_MLIR_COMPILER}")
    message(FATAL_ERROR
      "UdonCL ONNX MLIR pipeline does not exist: ${_UDONCL_ONNX_MLIR_COMPILER}")
  endif()
  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  set(_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/udoncl-onnx/${target}")
  set(_generated_mlir "${_generated_dir}/model.mlir")
  set(_command "${Python3_EXECUTABLE}" "${_UDONCL_ONNX_MLIR_COMPILER}"
      "${_model}" -o "${_generated_mlir}"
      --frontend "${UDONCL_ONNX_FRONTEND_EXECUTABLE}")
  add_custom_command(
    OUTPUT "${_generated_mlir}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_generated_dir}"
    COMMAND ${_command}
    DEPENDS "${_model}" "${_UDONCL_ONNX_MLIR_COMPILER}"
            "${UDONCL_ONNX_FRONTEND_EXECUTABLE}"
    VERBATIM
    COMMENT "Canonicalizing ONNX model ${_model}")
  add_custom_target("${target}" DEPENDS "${_generated_mlir}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_MODEL "${_model}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_MLIR
               "${_generated_mlir}")
endfunction()

# Compiles the ONNX model `model_path`, named `model_name`, into an ONNX Host
# in `generated_dir` with the dimension and input-shape options of that
# model; sets <out>_HOST_MLIR, <out>_STATIC_DATA, <out>_METADATA, <out>_MODEL
# and <out>_CAPACITY in the caller.
function(_udoncl_compile_onnx_model out generated_dir model_name model_path)
  cmake_parse_arguments(PARSE_ARGV 4 _ARG "" "DEVICE_WORK_BUDGET;DEVICE_TEXEL_FORMAT"
    "DIMENSIONS;DIMENSION_BOUNDS;DIMENSION_ALIASES;INPUT_SHAPES;RMS_NORM_DEVICE_VARIANT")
  if(_ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "udoncl_add_onnx_host_library received unknown arguments: ${_ARG_UNPARSED_ARGUMENTS}")
  endif()
  set(_generated_dir "${generated_dir}")
  set(_model_name "${model_name}")
  set(_ARG_MODEL_PATH "${model_path}")
  if(NOT _model_name MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
    message(FATAL_ERROR
      "ONNX model name '${_model_name}' is not a C identifier; name the "
      "model with MODEL <name> <model.onnx>")
  endif()
  cmake_path(ABSOLUTE_PATH _ARG_MODEL_PATH
             BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
             NORMALIZE OUTPUT_VARIABLE _model)
  if(NOT EXISTS "${_model}")
    message(FATAL_ERROR "ONNX model does not exist: ${_model}")
  endif()
  # DIMENSIONS name=value fixes a symbolic model dimension to value.
  set(_dimension_names)
  foreach(_dimension IN LISTS _ARG_DIMENSIONS)
    if(NOT _dimension MATCHES "^([A-Za-z_][A-Za-z0-9_.]*)=(0|[1-9][0-9]*)$")
      message(FATAL_ERROR
        "Invalid DIMENSIONS entry '${_dimension}'; expected name=non_negative_integer")
    endif()
    set(_dimension_name "${CMAKE_MATCH_1}")
    if(_dimension_name IN_LIST _dimension_names)
      message(FATAL_ERROR "Duplicate DIMENSIONS entry '${_dimension_name}'")
    endif()
    list(APPEND _dimension_names "${_dimension_name}")
  endforeach()
  # DIMENSION_BOUNDS name=max leaves a symbolic model dimension dynamic with
  # the inclusive upper bound max; the Host gives its extent at bind time.
  foreach(_bound IN LISTS _ARG_DIMENSION_BOUNDS)
    if(NOT _bound MATCHES "^([A-Za-z_][A-Za-z0-9_.]*)=([1-9][0-9]*)$")
      message(FATAL_ERROR
        "Invalid DIMENSION_BOUNDS entry '${_bound}'; expected name=positive_integer")
    endif()
    set(_bound_name "${CMAKE_MATCH_1}")
    if(_bound_name IN_LIST _dimension_names)
      message(FATAL_ERROR
        "ONNX dimension '${_bound_name}' is both in DIMENSIONS and DIMENSION_BOUNDS")
    endif()
    list(APPEND _dimension_names "${_bound_name}")
  endforeach()
  # DIMENSION_ALIASES name=other or name=other+N names a model dimension as a
  # fixed or bounded dimension plus N (a decoder's total_sequence_length is
  # past_sequence_length+1); the compiler checks that other is one of them.
  foreach(_alias IN LISTS _ARG_DIMENSION_ALIASES)
    if(NOT _alias MATCHES
       "^([A-Za-z_][A-Za-z0-9_.]*)=([A-Za-z_][A-Za-z0-9_.]*)([+](0|[1-9][0-9]*))?$")
      message(FATAL_ERROR
        "Invalid DIMENSION_ALIASES entry '${_alias}'; expected name=other or name=other+N")
    endif()
    set(_alias_name "${CMAKE_MATCH_1}")
    if(_alias_name IN_LIST _dimension_names)
      message(FATAL_ERROR
        "ONNX dimension '${_alias_name}' is both in DIMENSION_ALIASES and DIMENSIONS or DIMENSION_BOUNDS")
    endif()
  endforeach()
  set(_input_shape_names)
  foreach(_shape IN LISTS _ARG_INPUT_SHAPES)
    if(NOT _shape MATCHES "^([^=]+)=([0-9]+)(,[0-9]+)*$")
      message(FATAL_ERROR
        "Invalid INPUT_SHAPES entry '${_shape}'; expected input_name=d0,d1,...")
    endif()
    set(_input_shape_name "${CMAKE_MATCH_1}")
    if(_input_shape_name IN_LIST _input_shape_names)
      message(FATAL_ERROR "Duplicate INPUT_SHAPES entry '${_input_shape_name}'")
    endif()
    list(APPEND _input_shape_names "${_input_shape_name}")
  endforeach()
  foreach(_tool IN ITEMS UDONCL_ONNX_FRONTEND_EXECUTABLE)
    if(NOT ${_tool} OR NOT EXISTS "${${_tool}}")
      message(FATAL_ERROR
        "${_tool} is required by udoncl_add_onnx_host_library; run scripts/install_onnx_mlir.py or set it explicitly")
    endif()
  endforeach()
  if(NOT EXISTS "${_UDONCL_ONNX_MLIR_COMPILER}")
    message(FATAL_ERROR
      "Udon ONNX MLIR Host pipeline is incomplete")
  endif()
  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  set(_generated_host_mlir "${_generated_dir}/host.mlir")
  set(_generated_host_metadata "${_generated_dir}/host-metadata.json")
  set(_generated_static_data "${_generated_dir}/static-tensors")
  file(MAKE_DIRECTORY "${_generated_dir}")
  set(_compile_command "${Python3_EXECUTABLE}" "${_UDONCL_ONNX_MLIR_COMPILER}"
      "${_model}" -o "${_generated_host_mlir}"
      --frontend "${UDONCL_ONNX_FRONTEND_EXECUTABLE}"
      --lower-to-host
      --static-data-directory "${_generated_static_data}"
      --host-metadata "${_generated_host_metadata}"
      --model-name "${_model_name}")
  if(_ARG_DEVICE_WORK_BUDGET)
    list(APPEND _compile_command --device-work-budget "${_ARG_DEVICE_WORK_BUDGET}")
  endif()
  if(_ARG_DEVICE_TEXEL_FORMAT)
    list(APPEND _compile_command --device-texel-format "${_ARG_DEVICE_TEXEL_FORMAT}")
  endif()
  if(_ARG_RMS_NORM_DEVICE_VARIANT)
    list(LENGTH _ARG_RMS_NORM_DEVICE_VARIANT _variant_count)
    if(NOT _variant_count EQUAL 2)
      message(FATAL_ERROR "RMS_NORM_DEVICE_VARIANT requires reduce and finalize MLIR files")
    endif()
    list(APPEND _compile_command --rms-norm-device-variant)
    foreach(_kernel IN LISTS _ARG_RMS_NORM_DEVICE_VARIANT)
      cmake_path(ABSOLUTE_PATH _kernel NORMALIZE OUTPUT_VARIABLE _kernel_path)
      list(APPEND _compile_command "${_kernel_path}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_kernel_path}")
    endforeach()
  endif()
  foreach(_dimension IN LISTS _ARG_DIMENSIONS)
    list(APPEND _compile_command --dimension "${_dimension}")
  endforeach()
  foreach(_bound IN LISTS _ARG_DIMENSION_BOUNDS)
    list(APPEND _compile_command --dimension-bound "${_bound}")
  endforeach()
  foreach(_alias IN LISTS _ARG_DIMENSION_ALIASES)
    list(APPEND _compile_command --dimension-alias "${_alias}")
  endforeach()
  foreach(_shape IN LISTS _ARG_INPUT_SHAPES)
    list(APPEND _compile_command --input-shape "${_shape}")
  endforeach()
  execute_process(
    COMMAND ${_compile_command}
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR
      "ONNX MLIR canonicalization failed for ${_model}:\n${_stdout}${_stderr}")
  endif()
  if(NOT EXISTS "${_generated_host_metadata}")
    message(FATAL_ERROR
      "ONNX Host compiler did not emit ${_generated_host_metadata}")
  endif()
  file(READ "${_generated_host_metadata}" _generated_host_metadata_json)
  string(JSON _metadata_schema GET "${_generated_host_metadata_json}"
         schema_version)
  string(JSON _mutable_handle_capacity GET "${_generated_host_metadata_json}"
         mutable_handle_capacity)
  if(NOT _metadata_schema EQUAL 1 OR
     NOT _mutable_handle_capacity MATCHES "^(0|[1-9][0-9]*)$")
    message(FATAL_ERROR "ONNX Host compiler emitted invalid metadata")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_model}" "${_UDONCL_ONNX_MLIR_COMPILER}")
  set(${out}_HOST_MLIR "${_generated_host_mlir}" PARENT_SCOPE)
  set(${out}_STATIC_DATA "${_generated_static_data}" PARENT_SCOPE)
  set(${out}_METADATA "${_generated_host_metadata}" PARENT_SCOPE)
  set(${out}_MODEL "${_model}" PARENT_SCOPE)
  set(${out}_CAPACITY "${_mutable_handle_capacity}" PARENT_SCOPE)
endfunction()

# MODEL <name> <model.onnx> names the model udononnxCreateSession creates a
# session of by <name>, a C identifier. MODEL <model.onnx> names it by the
# target name. Several MODEL <name> <model.onnx> make a library of several
# models, each compiled into its own ONNX Host (linked into one when a Unity
# library is built); the DIMENSIONS, DIMENSION_BOUNDS, DIMENSION_ALIASES and
# INPUT_SHAPES after a MODEL are that model's.
function(udoncl_add_onnx_host_library target)
  set(_option_keywords DIMENSIONS DIMENSION_BOUNDS DIMENSION_ALIASES
      INPUT_SHAPES RMS_NORM_DEVICE_VARIANT)
  set(_model_count 0)
  foreach(_argument IN LISTS ARGN)
    if(_argument STREQUAL "MODEL")
      math(EXPR _model_count "${_model_count} + 1")
    endif()
  endforeach()
  if(_model_count LESS_EQUAL 1)
    set(_multi_value MODEL ${_option_keywords})
    cmake_parse_arguments(PARSE_ARGV 1 _ARG "" "" "${_multi_value}")
    if(_ARG_UNPARSED_ARGUMENTS)
      message(FATAL_ERROR
        "udoncl_add_onnx_host_library received unknown arguments: ${_ARG_UNPARSED_ARGUMENTS}")
    endif()
    set(_groups 0)
    set(_group_0_MODEL ${_ARG_MODEL})
    set(_group_0_OPTIONS)
    foreach(_keyword IN LISTS _option_keywords)
      if(DEFINED _ARG_${_keyword})
        list(APPEND _group_0_OPTIONS ${_keyword} ${_ARG_${_keyword}})
      endif()
    endforeach()
  else()
    # Each MODEL starts the group of one model; the options after it are
    # that model's.
    set(_groups)
    set(_group -1)
    set(_in_model FALSE)
    foreach(_argument IN LISTS ARGN)
      if(_argument STREQUAL "MODEL")
        math(EXPR _group "${_group} + 1")
        list(APPEND _groups ${_group})
        set(_group_${_group}_MODEL)
        set(_group_${_group}_OPTIONS)
        set(_in_model TRUE)
      elseif(_argument IN_LIST _option_keywords)
        if(_group LESS 0)
          message(FATAL_ERROR
            "udoncl_add_onnx_host_library: ${_argument} must follow the "
            "MODEL it applies to")
        endif()
        list(APPEND _group_${_group}_OPTIONS ${_argument})
        set(_in_model FALSE)
      elseif(_group LESS 0)
        message(FATAL_ERROR
          "udoncl_add_onnx_host_library received unknown arguments: ${_argument}")
      elseif(_in_model)
        list(APPEND _group_${_group}_MODEL "${_argument}")
      else()
        list(APPEND _group_${_group}_OPTIONS "${_argument}")
      endif()
    endforeach()
  endif()
  # MODEL takes every argument up to the next keyword: past <name>
  # <model.onnx>, or past <model.onnx> when the first is no C identifier,
  # they are unknown arguments.
  set(_model_names)
  foreach(_group IN LISTS _groups)
    set(_ARG_MODEL ${_group_${_group}_MODEL})
    list(LENGTH _ARG_MODEL _model_arguments)
    if(_model_arguments EQUAL 0)
      message(FATAL_ERROR
        "udoncl_add_onnx_host_library requires MODEL <name> <model.onnx> "
        "or MODEL <model.onnx>")
    elseif(_model_arguments EQUAL 1 AND _model_count LESS_EQUAL 1)
      set(_model_name "${target}")
      set(_model_path "${_ARG_MODEL}")
    elseif(_model_arguments EQUAL 1)
      message(FATAL_ERROR
        "udoncl_add_onnx_host_library: each of several models needs a name: "
        "MODEL <name> <model.onnx>")
    elseif(_model_arguments EQUAL 2)
      list(GET _ARG_MODEL 0 _model_name)
      list(GET _ARG_MODEL 1 _model_path)
    else()
      list(GET _ARG_MODEL 0 _model_first)
      if(_model_first MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        list(SUBLIST _ARG_MODEL 2 -1 _model_unknown)
      else()
        list(SUBLIST _ARG_MODEL 1 -1 _model_unknown)
      endif()
      message(FATAL_ERROR
        "udoncl_add_onnx_host_library received unknown arguments: ${_model_unknown}")
    endif()
    if(_model_name IN_LIST _model_names)
      message(FATAL_ERROR
        "ONNX model name '${_model_name}' is given to two models")
    endif()
    list(APPEND _model_names "${_model_name}")
    set(_group_${_group}_NAME "${_model_name}")
    set(_group_${_group}_PATH "${_model_path}")
  endforeach()

  set(_host_mlirs)
  set(_static_data)
  set(_metadata)
  set(_models)
  set(_capacity 0)
  foreach(_group IN LISTS _groups)
    # One model keeps the directory of its library; several have one each.
    set(_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/udoncl-onnx/${target}")
    if(_model_count GREATER 1)
      string(APPEND _generated_dir "/${_group_${_group}_NAME}")
    endif()
    _udoncl_compile_onnx_model(_compiled "${_generated_dir}"
      "${_group_${_group}_NAME}" "${_group_${_group}_PATH}"
      ${_group_${_group}_OPTIONS})
    list(APPEND _host_mlirs "${_compiled_HOST_MLIR}")
    list(APPEND _static_data "${_compiled_STATIC_DATA}")
    list(APPEND _metadata "${_compiled_METADATA}")
    list(APPEND _models "${_compiled_MODEL}")
    math(EXPR _capacity "${_capacity} + ${_compiled_CAPACITY}")
  endforeach()
  # The options of a library of one model, as given.
  set(_ARG_DIMENSIONS)
  set(_ARG_DIMENSION_BOUNDS)
  set(_ARG_DIMENSION_ALIASES)
  set(_ARG_INPUT_SHAPES)
  if(_model_count LESS_EQUAL 1)
    cmake_parse_arguments(_ARG "" "" "${_option_keywords}"
                          ${_group_0_OPTIONS})
  endif()
  add_library("${target}" INTERFACE)
  foreach(_group IN LISTS _groups)
    set_property(TARGET "${target}" PROPERTY "UDONCL_ONNX_COMPILE_OPTIONS_${_group}"
                 "${_group_${_group}_OPTIONS}")
  endforeach()
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_MODEL "${_models}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_MODEL_NAME
               "${_model_names}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_HOST "${_host_mlirs}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_HOST_MLIR
               "${_host_mlirs}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_STATIC_DATA_DIRECTORY
               "${_static_data}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_HOST_METADATA
               "${_metadata}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_MLIR "${_host_mlirs}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_DIMENSIONS
               "${_ARG_DIMENSIONS}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_DIMENSION_BOUNDS
               "${_ARG_DIMENSION_BOUNDS}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_DIMENSION_ALIASES
               "${_ARG_DIMENSION_ALIASES}")
  set_property(TARGET "${target}" PROPERTY UDONCL_ONNX_INPUT_SHAPES
               "${_ARG_INPUT_SHAPES}")
  set_property(TARGET "${target}" PROPERTY UDONCL_MUTABLE_HANDLE_CAPACITY
               "${_capacity}")
endfunction()

function(_udoncl_compile_onnx_budget_variant out target library budget format)
  get_target_property(_model_names "${library}" UDONCL_ONNX_MODEL_NAME)
  get_target_property(_model_paths "${library}" UDONCL_ONNX_MODEL)
  set(_index 0)
  set(_host_mlir)
  set(_static_data)
  set(_capacity 0)
  foreach(_model_name IN LISTS _model_names)
    list(GET _model_paths ${_index} _model_path)
    get_property(_options TARGET "${library}" PROPERTY "UDONCL_ONNX_COMPILE_OPTIONS_${_index}")
    set(_directory "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/onnx/${_model_name}")
    _udoncl_compile_onnx_model(_compiled "${_directory}" "${_model_name}" "${_model_path}"
      DEVICE_WORK_BUDGET "${budget}" DEVICE_TEXEL_FORMAT "${format}" ${_options})
    list(APPEND _host_mlir "${_compiled_HOST_MLIR}")
    list(APPEND _static_data "${_compiled_STATIC_DATA}")
    math(EXPR _capacity "${_capacity} + ${_compiled_CAPACITY}")
    math(EXPR _index "${_index} + 1")
  endforeach()
  set(${out}_HOST_MLIR "${_host_mlir}" PARENT_SCOPE)
  set(${out}_STATIC_DATA "${_static_data}" PARENT_SCOPE)
  set(${out}_CAPACITY "${_capacity}" PARENT_SCOPE)
endfunction()

if(NOT TARGET udoncl_opencl_runtime)
  udoncl_add_host_library(udoncl_opencl_runtime
    "${_UDONCL_RUNTIME_DIR}/OpenCLAOT.c"
    "${_UDONCL_RUNTIME_DIR}/DeviceMemory.c")
  target_compile_definitions(udoncl_opencl_runtime INTERFACE
    CL_TARGET_OPENCL_VERSION=120
    UDONCL_AOT_ENABLE_DNN=0)
endif()
if(NOT TARGET UdonCL::OpenCLRuntime)
  add_library(UdonCL::OpenCLRuntime ALIAS udoncl_opencl_runtime)
endif()

function(_udoncl_append_target_usage target expected_kind sources_var
         dependencies_var flags_var link_libraries_var)
  if(NOT TARGET "${target}")
    message(FATAL_ERROR "Unknown UdonCL source target '${target}'")
  endif()
  # A Host target may carry Host link libraries: MLIR modules (.mlir or
  # .mlirbc, absolute paths) whose definitions udonclc links into the C Host
  # like an archive (--host-link-library). A target may provide only them.
  set(_link_libraries "${${link_libraries_var}}")
  set(_provides_link_libraries FALSE)
  if(expected_kind STREQUAL "HOST")
    get_target_property(_target_link_libraries "${target}"
                        UDONCL_HOST_LINK_LIBRARIES)
    if(_target_link_libraries)
      set(_provides_link_libraries TRUE)
      foreach(_link_library IN LISTS _target_link_libraries)
        get_filename_component(_link_extension "${_link_library}" LAST_EXT)
        if(_link_library MATCHES "\\$<" OR
           NOT IS_ABSOLUTE "${_link_library}" OR
           NOT _link_extension MATCHES "^\\.(mlir|mlirbc)$")
          message(FATAL_ERROR
            "UDONCL_HOST_LINK_LIBRARIES of '${target}' must name absolute "
            ".mlir or .mlirbc files: ${_link_library}")
        endif()
        list(APPEND _link_libraries "${_link_library}")
      endforeach()
    endif()
  endif()
  get_target_property(_kind "${target}" UDONCL_SOURCE_KIND)
  if(NOT _kind)
    get_target_property(_libraries "${target}"
                        "UDONCL_${expected_kind}_LIBRARIES")
    if(NOT _libraries AND NOT _provides_link_libraries)
      message(FATAL_ERROR
        "UdonCL target '${target}' does not provide ${expected_kind} sources")
    endif()
    if(NOT _libraries)
      set(_libraries)
    endif()
    set(_aggregate_sources "${${sources_var}}")
    set(_aggregate_dependencies "${${dependencies_var}}")
    set(_aggregate_flags "${${flags_var}}")
    set(_aggregate_link_libraries "${_link_libraries}")
    foreach(_library IN LISTS _libraries)
      _udoncl_append_target_usage("${_library}" "${expected_kind}"
                                  _aggregate_sources _aggregate_dependencies
                                  _aggregate_flags _aggregate_link_libraries)
    endforeach()
    set(${sources_var} "${_aggregate_sources}" PARENT_SCOPE)
    set(${dependencies_var} "${_aggregate_dependencies}" PARENT_SCOPE)
    set(${flags_var} "${_aggregate_flags}" PARENT_SCOPE)
    set(${link_libraries_var} "${_aggregate_link_libraries}" PARENT_SCOPE)
    return()
  endif()
  if(NOT _kind STREQUAL expected_kind)
    message(FATAL_ERROR
      "UdonCL target '${target}' is ${_kind}; expected ${expected_kind}")
  endif()

  get_target_property(_sources "${target}" INTERFACE_SOURCES)
  if(NOT _sources AND NOT _provides_link_libraries)
    message(FATAL_ERROR "UdonCL source target '${target}' has no sources")
  endif()
  if(NOT _sources)
    set(_sources)
  endif()
  set(_compiled_sources "${${sources_var}}")
  set(_dependencies "${${dependencies_var}}")
  foreach(_source IN LISTS _sources)
    if(_source MATCHES "\\$<")
      message(FATAL_ERROR
        "Generator expressions in UdonCL source lists are not supported yet: ${_source}")
    endif()
    cmake_path(ABSOLUTE_PATH _source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
               NORMALIZE OUTPUT_VARIABLE _absolute_source)
    get_filename_component(_extension "${_absolute_source}" LAST_EXT)
    if((expected_kind STREQUAL "HOST" AND _extension STREQUAL ".c") OR
       (expected_kind STREQUAL "DEVICE" AND _extension MATCHES "^\\.(cl|mlir)$"))
      list(APPEND _compiled_sources "${_absolute_source}")
    elseif(_extension MATCHES "^\\.(h|hh|hpp|inc)$")
      list(APPEND _dependencies "${_absolute_source}")
    else()
      message(FATAL_ERROR
        "Unsupported ${expected_kind} source extension in ${_absolute_source}")
    endif()
  endforeach()

  set(_flags "${${flags_var}}")
  get_target_property(_includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
  if(_includes)
    foreach(_include IN LISTS _includes)
      if(_include MATCHES "\\$<")
        message(FATAL_ERROR
          "Generator expressions in UdonCL include directories are not supported yet: ${_include}")
      endif()
      cmake_path(ABSOLUTE_PATH _include BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                 NORMALIZE OUTPUT_VARIABLE _absolute_include)
      list(APPEND _flags "-I${_absolute_include}")
    endforeach()
  endif()
  get_target_property(_definitions "${target}" INTERFACE_COMPILE_DEFINITIONS)
  if(_definitions)
    foreach(_definition IN LISTS _definitions)
      if(_definition MATCHES "\\$<")
        message(FATAL_ERROR
          "Generator expressions in UdonCL definitions are not supported yet: ${_definition}")
      endif()
      list(APPEND _flags "-D${_definition}")
    endforeach()
  endif()
  get_target_property(_options "${target}" INTERFACE_COMPILE_OPTIONS)
  if(_options)
    foreach(_option IN LISTS _options)
      if(_option MATCHES "\\$<")
        message(FATAL_ERROR
          "Generator expressions in UdonCL compile options are not supported yet: ${_option}")
      endif()
      list(APPEND _flags "${_option}")
    endforeach()
  endif()

  # target_link_libraries(<target> INTERFACE <library>...) names further
  # UdonCL libraries of the same kind, as in CMake: their sources join this
  # unit and their include directories, definitions, compile options and
  # Host link libraries apply to it (UdonLibC::libc). The ::@ directory
  # markers that CMake records around links made from another directory are
  # skipped; a link cycle is followed once.
  get_target_property(_interface_links "${target}" INTERFACE_LINK_LIBRARIES)
  if(_interface_links)
    get_target_property(_target_name "${target}" ALIASED_TARGET)
    if(NOT _target_name)
      set(_target_name "${target}")
    endif()
    list(APPEND _UDONCL_TARGET_USAGE_STACK "${_target_name}")
    foreach(_interface_link IN LISTS _interface_links)
      if(_interface_link MATCHES "^::@")
        continue()
      endif()
      if(_interface_link MATCHES "\\$<")
        message(FATAL_ERROR
          "Generator expressions in UdonCL link libraries are not supported yet: ${_interface_link}")
      endif()
      if(NOT TARGET "${_interface_link}")
        message(FATAL_ERROR
          "UdonCL target '${target}' links '${_interface_link}', which is "
          "not an UdonCL ${expected_kind} library")
      endif()
      get_target_property(_linked_name "${_interface_link}" ALIASED_TARGET)
      if(NOT _linked_name)
        set(_linked_name "${_interface_link}")
      endif()
      if(_linked_name IN_LIST _UDONCL_TARGET_USAGE_STACK)
        continue()
      endif()
      _udoncl_append_target_usage("${_interface_link}" "${expected_kind}"
                                  _compiled_sources _dependencies _flags
                                  _link_libraries)
    endforeach()
  endif()

  set(${sources_var} "${_compiled_sources}" PARENT_SCOPE)
  set(${dependencies_var} "${_dependencies}" PARENT_SCOPE)
  set(${flags_var} "${_flags}" PARENT_SCOPE)
  set(${link_libraries_var} "${_link_libraries}" PARENT_SCOPE)
endfunction()

function(_udoncl_compile_source_target artifact kind unit sources dependencies
         flags output_var)
  set(_objects)
  set(_index 0)
  string(TOLOWER "${kind}" _kind_lower)
  string(MAKE_C_IDENTIFIER "${unit}" _unit_identifier)
  set(_object_directory
      "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${artifact}/objects/${_kind_lower}/${_unit_identifier}")
  foreach(_source IN LISTS sources)
    math(EXPR _index "${_index} + 1")
    get_filename_component(_stem "${_source}" NAME_WE)
    set(_object "${_object_directory}/${_index}-${_stem}.bc")
    if(kind STREQUAL "HOST")
      # Host C sees only Clang's own freestanding headers (stdint.h,
      # stddef.h, limits.h, float.h, ...). The driver adds no system include
      # directories for a SPIR target on Windows, but adds /usr/include on
      # Linux, whose glibc headers need multiarch directories a SPIR target
      # never searches.
      set(_language_flags -target spir-unknown-unknown -x c -std=c11
          -nostdlibinc -Xclang -fdefault-calling-conv=cdecl)
      # Promote fixed aggregates and scalar pointer wrappers while keeping a
      # stable LLVM form for recovery. Whole-program inlining runs only after
      # all Host modules have been linked and raised to MLIR, where library
      # calls can be specialized together with the user Host. Value names
      # are kept so udonclc can name U# export parameters after the C ones.
      set(_optimization_flags -O1 -fno-inline -fno-discard-value-names)
    else()
      if(_source MATCHES "\\.mlir$")
        message(FATAL_ERROR "Named Device MLIR requires udoncl_add_unity_library: ${_source}")
      endif()
      set(_language_flags -target spir-unknown-unknown -x cl -cl-std=CL1.2
          -cl-kernel-arg-info)
      set(_optimization_flags -O0 -Xclang -disable-O0-optnone)
    endif()
    add_custom_command(
      OUTPUT "${_object}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_object_directory}"
      COMMAND "${UDONCL_CLANG_EXECUTABLE}" ${_language_flags}
              ${_optimization_flags} -fomit-frame-pointer
              -ffp-contract=off ${flags} -emit-llvm -c "${_source}"
              -o "${_object}"
      DEPENDS "${UDONCL_CLANG_EXECUTABLE}" "${_source}" ${dependencies}
      COMMENT "Compiling ${kind} source ${_source}"
      COMMAND_EXPAND_LISTS VERBATIM)
    list(APPEND _objects "${_object}")
  endforeach()

  if(NOT _objects)
    message(FATAL_ERROR
      "UdonCL ${kind} source target '${unit}' has no compilable sources")
  endif()
  set(_module
      "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${artifact}/modules/${_kind_lower}/${_unit_identifier}.bc")
  add_custom_command(
    OUTPUT "${_module}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${artifact}/modules/${_kind_lower}"
    COMMAND "${UDONCL_LLVM_LINK_EXECUTABLE}" ${_objects} -o "${_module}"
    DEPENDS "${UDONCL_LLVM_LINK_EXECUTABLE}" ${_objects}
    COMMENT "Linking ${kind} source target ${unit}"
    COMMAND_EXPAND_LISTS VERBATIM)
  set(${output_var} "${_module}" PARENT_SCOPE)
endfunction()

function(_udoncl_link_module_set artifact kind modules output_var)
  string(TOLOWER "${kind}" _kind_lower)
  set(_module "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${artifact}/${_kind_lower}.bc")
  add_custom_command(
    OUTPUT "${_module}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${artifact}"
    COMMAND "${UDONCL_LLVM_LINK_EXECUTABLE}" ${modules} -o "${_module}"
    DEPENDS "${UDONCL_LLVM_LINK_EXECUTABLE}" ${modules}
    COMMENT "Linking ${kind} LLVM module for ${artifact}"
    COMMAND_EXPAND_LISTS VERBATIM)
  set(${output_var} "${_module}" PARENT_SCOPE)
endfunction()

function(_udoncl_resolve_runtime_validation requested output_var)
  if(NOT requested)
    set(requested AUTO)
  endif()
  string(TOUPPER "${requested}" _mode)
  if(_mode STREQUAL "AUTO")
    set(_value "$<IF:$<CONFIG:Debug>,1,0>")
  elseif(_mode STREQUAL "ON")
    set(_value 1)
  elseif(_mode STREQUAL "OFF")
    set(_value 0)
  else()
    message(FATAL_ERROR
      "RUNTIME_VALIDATION must be AUTO, ON, or OFF; got '${requested}'")
  endif()
  set(${output_var} "${_value}" PARENT_SCOPE)
endfunction()

function(udoncl_add_artifact target)
  set(_one_value CONFIG OUTPUT_DIRECTORY RUNTIME_VALIDATION)
  set(_multi_value LIBRARIES HOST_LIBRARIES DEVICE_LIBRARIES)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "${_one_value}" "${_multi_value}")
  if(ARG_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
      "Unknown arguments to udoncl_add_artifact: ${ARG_UNPARSED_ARGUMENTS}")
  endif()
  list(APPEND ARG_HOST_LIBRARIES ${ARG_LIBRARIES})
  list(APPEND ARG_DEVICE_LIBRARIES ${ARG_LIBRARIES})
  if(NOT ARG_CONFIG OR NOT ARG_HOST_LIBRARIES OR NOT ARG_DEVICE_LIBRARIES)
    message(FATAL_ERROR
      "udoncl_add_artifact requires CONFIG, HOST_LIBRARIES and DEVICE_LIBRARIES")
  endif()
  if(TARGET "${target}")
    message(FATAL_ERROR "UdonCL artifact target '${target}' already exists")
  endif()
  _udoncl_resolve_runtime_validation("${ARG_RUNTIME_VALIDATION}"
                                     _runtime_validation)

  cmake_path(ABSOLUTE_PATH ARG_CONFIG BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
             NORMALIZE OUTPUT_VARIABLE _config)
  if(NOT EXISTS "${_config}")
    message(FATAL_ERROR "UdonCL artifact config does not exist: ${_config}")
  endif()
  set(_host_modules)
  set(_host_seen_sources)
  set(_runtime_sources)
  set(_runtime_dependencies)
  set(_runtime_flags)
  foreach(_library IN LISTS ARG_HOST_LIBRARIES)
    set(_host_sources)
    set(_host_dependencies)
    set(_host_flags)
    set(_host_link_libraries)
    _udoncl_append_target_usage("${_library}" HOST _host_sources
                                _host_dependencies _host_flags
                                _host_link_libraries)
    if(_host_link_libraries)
      message(FATAL_ERROR
        "UDONCL_HOST_LINK_LIBRARIES of '${_library}' are linked only by "
        "udoncl_add_unity_library")
    endif()
    list(APPEND _host_flags
         "-DUDONCL_AOT_RUNTIME_VALIDATION=${_runtime_validation}")
    list(REMOVE_DUPLICATES _host_sources)
    list(REMOVE_DUPLICATES _host_dependencies)
    if(_host_seen_sources)
      list(REMOVE_ITEM _host_sources ${_host_seen_sources})
    endif()
    if(NOT _host_sources)
      continue()
    endif()
    list(APPEND _host_seen_sources ${_host_sources})
    _udoncl_compile_source_target("${target}" HOST "${_library}"
                                  "${_host_sources}" "${_host_dependencies}"
                                  "${_host_flags}" _host_library_module)
    list(APPEND _host_modules "${_host_library_module}")
  endforeach()
  set(_device_modules)
  set(_device_seen_sources)
  foreach(_library IN LISTS ARG_DEVICE_LIBRARIES)
    set(_device_sources)
    set(_device_dependencies)
    set(_device_flags)
    set(_device_link_libraries)
    _udoncl_append_target_usage("${_library}" DEVICE _device_sources
                                _device_dependencies _device_flags
                                _device_link_libraries)
    list(REMOVE_DUPLICATES _device_sources)
    list(REMOVE_DUPLICATES _device_dependencies)
    if(_device_seen_sources)
      list(REMOVE_ITEM _device_sources ${_device_seen_sources})
    endif()
    if(NOT _device_sources)
      continue()
    endif()
    list(APPEND _device_seen_sources ${_device_sources})
    _udoncl_compile_source_target("${target}" DEVICE "${_library}"
                                  "${_device_sources}" "${_device_dependencies}"
                                  "${_device_flags}" _device_library_module)
    list(APPEND _device_modules "${_device_library_module}")
  endforeach()
  _udoncl_link_module_set("${target}" HOST "${_host_modules}" _host_module)
  _udoncl_link_module_set("${target}" DEVICE "${_device_modules}"
                          _device_module)

  if(ARG_OUTPUT_DIRECTORY)
    cmake_path(ABSOLUTE_PATH ARG_OUTPUT_DIRECTORY
               BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE
               OUTPUT_VARIABLE _artifact_directory)
  else()
    set(_artifact_directory
        "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/artifact")
  endif()
  cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${_artifact_directory}" NORMALIZE
             _artifact_is_in_build_tree)
  if(NOT _artifact_is_in_build_tree OR
     _artifact_directory STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR
      "UdonCL OUTPUT_DIRECTORY must be a child of CMAKE_BINARY_DIR because "
      "CMake replaces that directory on rebuild: ${_artifact_directory}")
  endif()
  set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/artifact.stamp")
  add_custom_command(
    OUTPUT "${_stamp}"
    COMMAND "${CMAKE_COMMAND}"
            "-DUDONCL_COMPILER=${UDONCLC_EXECUTABLE}"
            "-DUDONCL_CONFIG=${_config}"
            "-DUDONCL_HOST_MODULE=${_host_module}"
            "-DUDONCL_DEVICE_MODULE=${_device_module}"
            "-DUDONCL_OUTPUT_DIRECTORY=${_artifact_directory}"
            "-DUDONCL_BUILD_ROOT=${CMAKE_BINARY_DIR}"
            "-DUDONCL_RUNTIME_VALIDATION=${_runtime_validation}"
            -P "${_UDONCL_CONFIG_DIR}/UdonCLCompileArtifact.cmake"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
    DEPENDS "${UDONCLC_EXECUTABLE}" "${_config}" "${_host_module}"
            "${_device_module}"
    BYPRODUCTS "${_artifact_directory}/manifest.json"
    COMMENT "Generating UdonCL artifact ${target}"
    VERBATIM)
  add_custom_target("${target}" DEPENDS "${_stamp}")
  set_property(TARGET "${target}" PROPERTY
               UDONCL_ARTIFACT_DIRECTORY "${_artifact_directory}")
endfunction()

# The Host C source names the program (UDONCL_PROGRAM in <udoncl/export.h>).
# BINDING_NAMESPACE and BINDING_CLASS override the names of the generated U#
# binding (Lemolatoon.Udoncl.Generated.Udoncl<Program>Binding by default);
# DEVICE_TEXEL_FORMAT selects rgba8_unorm (default) or rgba32_float Device
# textures; DEVICE_WORK_BUDGET takes key=value budgets (device_cost,
# host_cost, fragment_weight, frame_microseconds, frame_continuations).
# An explicit device_cost enables proven smaller Device launches and yields
# before the next Device command would exceed the estimated work of a slice.
# ONNX sources are compiled for this target's budget and texture format.
# ASYNC_BUDGET_MODE selects LOCAL (default) or EXTERN frame budget ownership.
# ASYNC_DEVICE_WORK_ACCOUNTING reports estimated issued work in EXTERN mode.
# The Unity library config file (CONFIG) and ONNX_PUBLIC_TENSOR_BUFFERS are
# removed.
function(udoncl_add_unity_library target)
  _udoncl_add_linked_library("${target}" unity ${ARGN})
endfunction()

# Compile an artifact for a machine-native caller to link with Clang AOT.
# NATIVE_MODE defaults to sync. The returned artifact directory uses the
# same UDONCL_ARTIFACT_DIRECTORY target property as a Unity library.
function(udoncl_add_native_library target)
  _udoncl_add_linked_library("${target}" native ${ARGN})
endfunction()

function(_udoncl_add_linked_library target platform)
  set(_options OMIT_INTERMEDIATE_IR ONNX_PUBLIC_TENSOR_BUFFERS
      ASYNC_DEVICE_WORK_ACCOUNTING)
  set(_one_value CONFIG OUTPUT_DIRECTORY FINALIZED_ARTIFACT_DIRECTORY
      RUNTIME_VALIDATION BINDING_NAMESPACE BINDING_CLASS DEVICE_TEXEL_FORMAT
      ASYNC_BUDGET_MODE NATIVE_MODE)
  set(_multi_value LIBRARIES HOST_LIBRARIES DEVICE_LIBRARIES DEVICE_WORK_BUDGET
      CAPTURE_DISPATCH_SITES)
  cmake_parse_arguments(PARSE_ARGV 2 ARG "${_options}" "${_one_value}" "${_multi_value}")
  list(APPEND ARG_HOST_LIBRARIES ${ARG_LIBRARIES})
  list(APPEND ARG_DEVICE_LIBRARIES ${ARG_LIBRARIES})
  if(ARG_UNPARSED_ARGUMENTS OR NOT ARG_HOST_LIBRARIES)
    message(FATAL_ERROR "udoncl_add_${platform}_library requires HOST_LIBRARIES")
  endif()
  set(_native_mode "")
  if(platform STREQUAL "native")
    foreach(_option IN ITEMS BINDING_NAMESPACE BINDING_CLASS
                              CAPTURE_DISPATCH_SITES FINALIZED_ARTIFACT_DIRECTORY
                              ASYNC_BUDGET_MODE ASYNC_DEVICE_WORK_ACCOUNTING)
      if(ARG_${_option} OR "${_option}" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
        message(FATAL_ERROR "${_option} applies only to Unity libraries")
      endif()
    endforeach()
    if("NATIVE_MODE" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
      message(FATAL_ERROR "NATIVE_MODE requires sync, async, scheduled, or all")
    elseif(DEFINED ARG_NATIVE_MODE)
      if(NOT ARG_NATIVE_MODE MATCHES "^(sync|async|scheduled|all)$")
        message(FATAL_ERROR "NATIVE_MODE requires sync, async, scheduled, or all")
      endif()
      set(_native_mode "${ARG_NATIVE_MODE}")
    else()
      set(_native_mode sync)
    endif()
  elseif(DEFINED ARG_NATIVE_MODE OR "NATIVE_MODE" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "NATIVE_MODE applies only to Native libraries")
  endif()
  if("FINALIZED_ARTIFACT_DIRECTORY" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "FINALIZED_ARTIFACT_DIRECTORY requires an absolute directory")
  endif()
  set(_async_budget_mode "")
  if("ASYNC_BUDGET_MODE" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "ASYNC_BUDGET_MODE must be LOCAL or EXTERN")
  elseif(DEFINED ARG_ASYNC_BUDGET_MODE)
    string(TOLOWER "${ARG_ASYNC_BUDGET_MODE}" _async_budget_mode)
    if(NOT _async_budget_mode STREQUAL "local" AND
       NOT _async_budget_mode STREQUAL "extern")
      message(FATAL_ERROR "ASYNC_BUDGET_MODE must be LOCAL or EXTERN")
    endif()
  endif()
  if(ARG_ASYNC_DEVICE_WORK_ACCOUNTING AND NOT _async_budget_mode STREQUAL "extern")
    message(FATAL_ERROR "ASYNC_DEVICE_WORK_ACCOUNTING requires ASYNC_BUDGET_MODE EXTERN")
  endif()
  if(TARGET "${target}")
    message(FATAL_ERROR "UdonCL ${platform} library target '${target}' already exists")
  endif()
  if(ARG_ONNX_PUBLIC_TENSOR_BUFFERS)
    message(FATAL_ERROR
      "udoncl_add_unity_library no longer takes ONNX_PUBLIC_TENSOR_BUFFERS. "
      "Declare a UDONCL_PUBLIC(type) cl_mem variable for each ONNX graph "
      "input and output the Unity side reads or writes, create it with "
      "clCreateBuffer and bind it by name with udononnxBindInput/"
      "udononnxBindOutput after udononnxCreateSession (<udononnxruntime.h>).")
  endif()
  if(ARG_CONFIG OR "CONFIG" IN_LIST ARG_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR
      "udoncl_add_unity_library no longer takes a CONFIG file "
      "(unity-library.json). Name the program with UDONCL_PROGRAM(\"name\"), "
      "the exports with UDONCL_EXPORT (UDONCL_EXPORT_WHILE_BUSY) and the "
      "public buffers with UDONCL_PUBLIC(type) cl_mem in the Host source "
      "(<udoncl/export.h>), run static initialization in an "
      "__attribute__((constructor)) function, and pass the other settings "
      "as arguments: BINDING_NAMESPACE, BINDING_CLASS, DEVICE_TEXEL_FORMAT, "
      "DEVICE_WORK_BUDGET, ASYNC_BUDGET_MODE, ASYNC_DEVICE_WORK_ACCOUNTING "
      "and OMIT_INTERMEDIATE_IR.")
  endif()
  _udoncl_resolve_runtime_validation("${ARG_RUNTIME_VALIDATION}"
                                     _runtime_validation)
  list(JOIN ARG_DEVICE_WORK_BUDGET "," _device_work_budget)
  list(JOIN ARG_CAPTURE_DISPATCH_SITES "," _capture_dispatch_sites)

  set(_host_modules)
  set(_host_seen_sources)
  set(_host_link_libraries)
  set(_host_mlir)
  set(_runtime_module)
  set(_static_tensor_directory)
  set(_mutable_handle_capacity)
  # The ONNX Hosts of every model of the library link into one Host
  # (udonclc --host-mlir per model, in HOST_LIBRARIES order), whose handle
  # capacity is the sum of theirs. Every model has a name of its own.
  set(_onnx_libraries)
  set(_onnx_model_names)
  foreach(_library IN LISTS ARG_HOST_LIBRARIES)
    get_target_property(_library_host_mlir "${_library}"
                        UDONCL_ONNX_HOST_MLIR)
    if(_library_host_mlir)
      if(_library IN_LIST _onnx_libraries)
        continue()
      endif()
      list(APPEND _onnx_libraries "${_library}")
      get_target_property(_library_static_tensors "${_library}"
                          UDONCL_ONNX_STATIC_DATA_DIRECTORY)
      get_target_property(_library_model_names "${_library}"
                          UDONCL_ONNX_MODEL_NAME)
      get_target_property(_library_capacity "${_library}"
                          UDONCL_MUTABLE_HANDLE_CAPACITY)
      foreach(_model_name IN LISTS _library_model_names)
        if(_model_name IN_LIST _onnx_model_names)
          message(FATAL_ERROR
            "ONNX model name '${_model_name}' is given to two models of "
            "UdonCL Unity library ${target}")
        endif()
        list(APPEND _onnx_model_names "${_model_name}")
      endforeach()
      get_property(_has_onnx_sources TARGET "${_library}" PROPERTY UDONCL_ONNX_COMPILE_OPTIONS_0 SET)
      if(_device_work_budget MATCHES "(^|,)device_cost=" AND _has_onnx_sources)
        _udoncl_compile_onnx_budget_variant(_variant "${target}" "${_library}"
          "${_device_work_budget}" "${ARG_DEVICE_TEXEL_FORMAT}")
        set(_library_host_mlir "${_variant_HOST_MLIR}")
        set(_library_static_tensors "${_variant_STATIC_DATA}")
        set(_library_capacity "${_variant_CAPACITY}")
      endif()
      if("${_mutable_handle_capacity}" STREQUAL "")
        set(_mutable_handle_capacity 0)
      endif()
      math(EXPR _mutable_handle_capacity
           "${_mutable_handle_capacity} + ${_library_capacity}")
      list(APPEND _host_mlir ${_library_host_mlir})
      list(APPEND _static_tensor_directory ${_library_static_tensors})
      continue()
    endif()
    set(_sources)
    set(_dependencies)
    set(_flags)
    _udoncl_append_target_usage("${_library}" HOST _sources _dependencies _flags
                                _host_link_libraries)
    list(APPEND _flags
         "-DUDONCL_AOT_RUNTIME_VALIDATION=${_runtime_validation}")
    list(REMOVE_DUPLICATES _sources)
    list(REMOVE_DUPLICATES _dependencies)
    if(_host_seen_sources)
      list(REMOVE_ITEM _sources ${_host_seen_sources})
    endif()
    if(NOT _sources)
      continue()
    endif()
    list(APPEND _host_seen_sources ${_sources})
    set(_ordinary_sources)
    foreach(_source IN LISTS _sources)
      get_filename_component(_source_name "${_source}" NAME)
      if(_source_name STREQUAL "OpenCLAOT.c" OR
         _source_name STREQUAL "DeviceMemory.c")
        list(APPEND _runtime_sources "${_source}")
        list(APPEND _runtime_dependencies ${_dependencies})
        list(APPEND _runtime_flags ${_flags})
      else()
        list(APPEND _ordinary_sources "${_source}")
      endif()
    endforeach()
    if(_ordinary_sources)
      _udoncl_compile_source_target("${target}" HOST "${_library}"
                                    "${_ordinary_sources}" "${_dependencies}"
                                    "${_flags}" _library_module)
      list(APPEND _host_modules "${_library_module}")
    endif()
  endforeach()
  set(_host_module)
  if(_host_modules)
    _udoncl_link_module_set("${target}" HOST "${_host_modules}" _host_module)
  endif()
  # udonclc links the Host link libraries into the C Host
  # (--host-link-library), for the Host buffer plan too.
  list(REMOVE_DUPLICATES _host_link_libraries)
  if(_host_link_libraries AND NOT _host_module)
    message(FATAL_ERROR
      "UdonCL Unity library '${target}' has Host link libraries "
      "(UDONCL_HOST_LINK_LIBRARIES) but no Host C sources")
  endif()
  set(_host_link_arguments)
  foreach(_link_library IN LISTS _host_link_libraries)
    list(APPEND _host_link_arguments --host-link-library "${_link_library}")
  endforeach()
  string(REPLACE ";" "$<SEMICOLON>" _host_link_list
         "${_host_link_libraries}")
  string(REPLACE ";" "$<SEMICOLON>" _host_mlir_list "${_host_mlir}")
  string(REPLACE ";" "$<SEMICOLON>" _static_tensor_list
         "${_static_tensor_directory}")

  set(_device_module)
  set(_user_device_mlir)
  if(ARG_DEVICE_LIBRARIES)
    set(_device_modules)
    set(_device_seen_sources)
    foreach(_library IN LISTS ARG_DEVICE_LIBRARIES)
      set(_sources)
      set(_dependencies)
      set(_flags)
      set(_link_libraries)
      _udoncl_append_target_usage("${_library}" DEVICE _sources _dependencies
                                  _flags _link_libraries)
      list(REMOVE_DUPLICATES _sources)
      list(REMOVE_DUPLICATES _dependencies)
      if(_device_seen_sources)
        list(REMOVE_ITEM _sources ${_device_seen_sources})
      endif()
      if(NOT _sources)
        continue()
      endif()
      list(APPEND _device_seen_sources ${_sources})
      foreach(_source IN LISTS _sources)
        if(_source MATCHES "\\.mlir$")
          cmake_path(NORMAL_PATH _source OUTPUT_VARIABLE _device_mlir)
          get_target_property(_triton_inputs "${_library}" UDONCL_TRITON_LOWER_INPUTS)
          if(_triton_inputs AND _device_work_budget MATCHES "(^|,)device_cost=")
            _udoncl_compile_triton_budget_variant(_device_mlir "${target}" "${_library}"
              "${_device_work_budget}")
          endif()
          list(APPEND _user_device_mlir "${_device_mlir}")
          list(REMOVE_ITEM _sources "${_source}")
        endif()
      endforeach()
      if(NOT _sources)
        continue()
      endif()
      _udoncl_compile_source_target("${target}" DEVICE "${_library}"
                                    "${_sources}" "${_dependencies}" "${_flags}"
                                    _library_module)
      list(APPEND _device_modules "${_library_module}")
    endforeach()
    if(_device_modules)
      _udoncl_link_module_set("${target}" DEVICE "${_device_modules}"
                              _device_module)
    endif()
  endif()
  set(_device_arguments)
  list(REMOVE_DUPLICATES _user_device_mlir)
  if(_device_module)
    list(APPEND _device_arguments --device-llvm "${_device_module}")
  endif()
  foreach(_source IN LISTS _user_device_mlir)
    list(APPEND _device_arguments --user-device-mlir "${_source}")
  endforeach()

  set(_host_buffer_plan)
  if(_runtime_sources)
    list(REMOVE_DUPLICATES _runtime_sources)
    list(REMOVE_DUPLICATES _runtime_dependencies)
    list(REMOVE_DUPLICATES _runtime_flags)
    # Every Unity library that compiles the OpenCL runtime with a C Host gets
    # a Host buffer plan: one handle per allocation context of the C Host
    # after the handles of its ONNX Host (none without one).
    if(_host_modules)
      set(_base_handle_capacity "${_mutable_handle_capacity}")
      if("${_base_handle_capacity}" STREQUAL "")
        set(_base_handle_capacity 0)
      endif()
      _udoncl_link_module_set("${target}-buffer-plan" HOST "${_host_modules}"
                              _host_plan_module)
      set(_host_buffer_plan
          "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/host-buffer-plan.json")
      set(_capacity_header
          "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/host-buffer-capacity.h")
      # The plan recovers the C Host as the main compile does, user kernel
      # launches included, and counts its allocation contexts.
      add_custom_command(
        OUTPUT "${_host_buffer_plan}" "${_capacity_header}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
                "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}"
        COMMAND "${UDONCLC_EXECUTABLE}" --plan-host-buffer-capacity
                "${_host_plan_module}"
                --base-mutable-handle-capacity "${_base_handle_capacity}"
                --capacity-header "${_capacity_header}"
                 ${_device_arguments} ${_host_link_arguments}
                -o "${_host_buffer_plan}"
         DEPENDS "${UDONCLC_EXECUTABLE}" "${_host_plan_module}" ${_device_module}
                 ${_user_device_mlir}
                ${_host_link_libraries}
        COMMENT "Planning final Host cl_mem capacity for ${target}"
        VERBATIM)
      list(APPEND _runtime_dependencies "${_capacity_header}")
      list(APPEND _runtime_flags -include "${_capacity_header}")
    elseif(_mutable_handle_capacity GREATER 0)
      list(APPEND _runtime_flags
        "-DUDONCL_AOT_BUFFER_CAPACITY=${_mutable_handle_capacity}"
        "-DUDONCL_DEVICE_BUFFER_CAPACITY=${_mutable_handle_capacity}")
    endif()
    # The OpenCL C kernels of the Device libraries that the Host creates by
    # name and no UdonCL library provides: the runtime dispatches them
    # through the declarations udonclc writes (an empty header without any).
    if(_host_module AND _device_arguments)
      set(_user_kernel_directory
          "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/opencl-user-kernels")
      set(_user_kernel_header
          "${_user_kernel_directory}/udoncl_aot_user_kernels.h")
      add_custom_command(
        OUTPUT "${_user_kernel_header}"
               "${_user_kernel_directory}/udoncl_aot_user_dispatch.h"
        COMMAND "${UDONCLC_EXECUTABLE}" --emit-opencl-user-kernels
                 "${_host_module}" ${_device_arguments} ${_host_link_arguments}
                -o "${_user_kernel_directory}"
         DEPENDS "${UDONCLC_EXECUTABLE}" "${_host_module}" ${_device_module}
                 ${_user_device_mlir} ${_host_link_libraries}
        COMMENT "Declaring the OpenCL user kernels of ${target}"
        VERBATIM)
      list(APPEND _runtime_dependencies "${_user_kernel_header}")
      list(APPEND _runtime_flags -include "${_user_kernel_header}")
    endif()
    _udoncl_compile_source_target("${target}" HOST "capacity-runtime"
                                  "${_runtime_sources}"
                                  "${_runtime_dependencies}"
                                  "${_runtime_flags}" _runtime_module)
  endif()

  if(ARG_OUTPUT_DIRECTORY)
    cmake_path(ABSOLUTE_PATH ARG_OUTPUT_DIRECTORY
               BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE
               OUTPUT_VARIABLE _artifact_directory)
  else()
    set(_artifact_directory
        "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/artifact")
  endif()
  cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${_artifact_directory}" NORMALIZE
             _artifact_is_in_build_tree)
  if(NOT _artifact_is_in_build_tree OR
     _artifact_directory STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR
      "UdonCL OUTPUT_DIRECTORY must be a child of CMAKE_BINARY_DIR because "
      "CMake replaces that directory on rebuild: ${_artifact_directory}")
  endif()
  set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/udoncl/${target}/artifact.stamp")
  set(_finalized_directory)
  set(_finalized_output)
  if(DEFINED ARG_FINALIZED_ARTIFACT_DIRECTORY)
    if(NOT IS_ABSOLUTE "${ARG_FINALIZED_ARTIFACT_DIRECTORY}")
      message(FATAL_ERROR "FINALIZED_ARTIFACT_DIRECTORY requires an absolute directory")
    endif()
    cmake_path(SET _finalized_directory NORMALIZE "${ARG_FINALIZED_ARTIFACT_DIRECTORY}")
    cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${_finalized_directory}" NORMALIZE
               _finalized_is_in_build_tree)
    cmake_path(IS_PREFIX _artifact_directory "${_finalized_directory}" NORMALIZE
               _bundle_contains_finalized)
    cmake_path(IS_PREFIX _finalized_directory "${_artifact_directory}" NORMALIZE
               _finalized_contains_bundle)
    cmake_path(IS_PREFIX _finalized_directory "${_stamp}" NORMALIZE
               _finalized_contains_stamp)
    if(NOT _finalized_is_in_build_tree OR _finalized_directory STREQUAL CMAKE_BINARY_DIR OR
       _bundle_contains_finalized OR _finalized_contains_bundle OR _finalized_contains_stamp)
      message(FATAL_ERROR
        "FINALIZED_ARTIFACT_DIRECTORY must be a separate child of CMAKE_BINARY_DIR: "
        "${_finalized_directory}")
    endif()
    set(_finalized_output "${_finalized_directory}/artifact.mlir")
  endif()
  if(_native_mode STREQUAL "all")
    set(_products)
    foreach(_mode IN ITEMS sync async scheduled)
      list(APPEND _products "${_artifact_directory}/${_mode}/manifest.json"
                            "${_artifact_directory}/${_mode}/host.bc")
    endforeach()
  elseif(_native_mode)
    set(_products "${_artifact_directory}/manifest.json"
                  "${_artifact_directory}/host.bc")
  else()
    set(_products "${_artifact_directory}/manifest.json"
                  "${_artifact_directory}/host.uasm"
                  "${_artifact_directory}/display.shader")
  endif()
  add_custom_command(
    OUTPUT "${_stamp}" ${_finalized_output}
    COMMAND "${CMAKE_COMMAND}"
            "-DUDONCL_COMPILER=${UDONCLC_EXECUTABLE}"
            "-DUDONCL_HOST_MODULE=${_host_module}"
            "-DUDONCL_HOST_RUNTIME_MODULE=${_runtime_module}"
            "-DUDONCL_HOST_MLIR=${_host_mlir_list}"
            "-DUDONCL_HOST_LINK_LIBRARIES=${_host_link_list}"
            "-DUDONCL_HOST_BUFFER_PLAN=${_host_buffer_plan}"
            "-DUDONCL_STATIC_TENSOR_DIRECTORY=${_static_tensor_list}"
            "-DUDONCL_DEVICE_MODULE=${_device_module}"
            "-DUDONCL_USER_DEVICE_MLIR=${_user_device_mlir}"
            "-DUDONCL_NATIVE_MODE=${_native_mode}"
            "-DUDONCL_OUTPUT_DIRECTORY=${_artifact_directory}"
            "-DUDONCL_FINALIZED_ARTIFACT_DIRECTORY=${_finalized_directory}"
            "-DUDONCL_BUILD_ROOT=${CMAKE_BINARY_DIR}"
            "-DUDONCL_RUNTIME_VALIDATION=${_runtime_validation}"
            "-DUDONCL_OMIT_INTERMEDIATE_IR=${ARG_OMIT_INTERMEDIATE_IR}"
            "-DUDONCL_BINDING_NAMESPACE=${ARG_BINDING_NAMESPACE}"
            "-DUDONCL_BINDING_CLASS=${ARG_BINDING_CLASS}"
            "-DUDONCL_DEVICE_TEXEL_FORMAT=${ARG_DEVICE_TEXEL_FORMAT}"
            "-DUDONCL_DEVICE_WORK_BUDGET=${_device_work_budget}"
            "-DUDONCL_ASYNC_BUDGET_MODE=${_async_budget_mode}"
            "-DUDONCL_ASYNC_DEVICE_WORK_ACCOUNTING=${ARG_ASYNC_DEVICE_WORK_ACCOUNTING}"
            "-DUDONCL_CAPTURE_DISPATCH_SITES=${_capture_dispatch_sites}"
            -P "${_UDONCL_CONFIG_DIR}/UdonCLCompileUnityLibrary.cmake"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
    DEPENDS "${UDONCLC_EXECUTABLE}"
            "${_UDONCL_CONFIG_DIR}/UdonCLCompileUnityLibrary.cmake" ${_host_module}
            ${_runtime_module} ${_host_link_libraries}
            ${_host_mlir} ${_host_buffer_plan} ${_static_tensor_directory}
            ${_device_module} ${_user_device_mlir}
    BYPRODUCTS ${_products}
    COMMENT "Generating UdonCL ${platform} library ${target}"
    VERBATIM)
  add_custom_target("${target}" DEPENDS "${_stamp}" ${_finalized_output})
  set_property(TARGET "${target}" PROPERTY
               UDONCL_ARTIFACT_DIRECTORY "${_artifact_directory}")
  if(_finalized_directory)
    set_property(TARGET "${target}" PROPERTY
                 UDONCL_FINALIZED_ARTIFACT_DIRECTORY "${_finalized_directory}")
  endif()
endfunction()
