cmake_minimum_required(VERSION 3.24)
project(udoncl_lfm2_chat LANGUAGES NONE)

# An LFM2.5-1.2B-JP chat in one Host C file and a greedy decoding kernel.
# The model and the tokenizer are the pinned LFM2 files
# that scripts/fetch_lfm2_onnx.py and scripts/fetch_lfm2_tokenizer.py
# download and verify.
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonBLAS 0.1 CONFIG REQUIRED)
find_package(UdonDNN 0.1 CONFIG REQUIRED)
find_package(UdonATen 0.1 CONFIG REQUIRED)
find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)
find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)
find_package(UdonTokenizers 0.1 CONFIG REQUIRED)

set(UDONCL_LFM2_ONNX_MODEL "" CACHE FILEPATH
  "The LFM2 q4 ONNX model (scripts/fetch_lfm2_onnx.py)")
set(UDONCL_LFM2_TOKENIZER_DIRECTORY "" CACHE PATH
  "The LFM2 tokenizer files (scripts/fetch_lfm2_tokenizer.py)")
set(UDONCL_LFM2_CONTEXT_CAPACITY 32768 CACHE STRING
  "Tokens one conversation holds")
set(UDONCL_LFM2_MAX_NEW_TOKENS 32 CACHE STRING
  "Most tokens of one reply")
set(_UDONCL_LFM2_LOGIT_HOST "" CACHE FILEPATH "Optional focused Native logit capture Host")
set(_UDONCL_LFM2_LOGIT_TEXEL_FORMAT rgba8_unorm CACHE STRING "Focused Native logit texel format")
set(UDONCL_LFM2_CAPTURE_DISPATCH_SITES "" CACHE STRING
  "Optional semicolon-separated Host dispatch sites to capture")
option(UDONCL_LFM2_TRITON "Build the Triton ArgMax and RMSNorm kernels from Python source" OFF)
set(UDONCL_LFM2_TRITON_ARGMAX_MLIR "" CACHE FILEPATH
  "Optional device MLIR lowered from argmax.py")
set(UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR "" CACHE FILEPATH
  "Optional RMSNorm reduction device MLIR lowered from rms_norm.py")
set(UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR "" CACHE FILEPATH
  "Optional RMSNorm finalization device MLIR lowered from rms_norm.py")
foreach(variable UDONCL_LFM2_ONNX_MODEL UDONCL_LFM2_TOKENIZER_DIRECTORY)
  if(NOT ${variable} OR NOT EXISTS "${${variable}}")
    message(FATAL_ERROR "Set ${variable} to an existing path")
  endif()
endforeach()
set(capacity ${UDONCL_LFM2_CONTEXT_CAPACITY})
set(max_new_tokens ${UDONCL_LFM2_MAX_NEW_TOKENS})
# LFM2.5-1.2B was trained on 32768 positions.
if(NOT capacity MATCHES "^[1-9][0-9]*$" OR capacity LESS 2 OR
   capacity GREATER 32768)
  message(FATAL_ERROR
    "UDONCL_LFM2_CONTEXT_CAPACITY must be an integer from 2 to 32768")
endif()
if(NOT max_new_tokens MATCHES "^[1-9][0-9]*$" OR
   max_new_tokens GREATER capacity)
  message(FATAL_ERROR
    "UDONCL_LFM2_MAX_NEW_TOKENS must be a positive integer no larger than "
    "the capacity")
endif()

# The model runs one token per run (batch_size and sequence_length 1). Its
# past is a bounded dimension: each run binds it at the length the
# conversation reached, at most capacity - 1 rows. The attention mask and
# every present key and value are one row longer than the past.
math(EXPR past_length "${capacity} - 1")
set(rms_norm_variant)
if(UDONCL_LFM2_TRITON)
  if(UDONCL_LFM2_TRITON_ARGMAX_MLIR OR UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR OR
     UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR)
    message(FATAL_ERROR "UDONCL_LFM2_TRITON uses Python sources. Clear the pre-lowered Triton kernel paths.")
  endif()
  # The ONNX library imports both device modules during configure.
  udoncl_add_triton_library(lfm2_rms_norm_reduce CONFIGURE_DEVICE
    SOURCE rms_norm.py KERNEL_NAME rms_norm_square_sum NUM_WARPS 4
    SIGNATURE "*fp32,*fp32,64" GRID "32,1,1" BUFFER_SIZES 2048 32)
  udoncl_add_triton_library(lfm2_rms_norm_finalize CONFIGURE_DEVICE
    SOURCE rms_norm.py KERNEL_NAME rms_norm_weighted NUM_WARPS 1
    SIGNATURE "*fp32,*fp32,*fp32,*fp32,fp32,2048,32" GRID "2048,1,1"
    BUFFER_SIZES 2048 32 2048 2048)
  get_target_property(rms_norm_reduce lfm2_rms_norm_reduce UDONCL_TRITON_DEVICE_MLIR)
  get_target_property(rms_norm_finalize lfm2_rms_norm_finalize UDONCL_TRITON_DEVICE_MLIR)
  set(rms_norm_variant RMS_NORM_DEVICE_VARIANT "${rms_norm_reduce}" "${rms_norm_finalize}")
elseif(UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR OR UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR)
  if(NOT EXISTS "${UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR}" OR
     NOT EXISTS "${UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR}")
    message(FATAL_ERROR "Pass both existing RMSNorm variant MLIR files")
  endif()
  set(rms_norm_variant RMS_NORM_DEVICE_VARIANT
    "${UDONCL_LFM2_TRITON_RMS_NORM_REDUCE_MLIR}"
    "${UDONCL_LFM2_TRITON_RMS_NORM_FINALIZE_MLIR}")
endif()
udoncl_add_onnx_host_library(lfm2_model
  MODEL lfm2 "${UDONCL_LFM2_ONNX_MODEL}"
  DIMENSIONS batch_size=1 sequence_length=1
  DIMENSION_BOUNDS past_sequence_length=${past_length}
  DIMENSION_ALIASES total_sequence_length=past_sequence_length+1
  ${rms_norm_variant})
target_include_directories(lfm2_model INTERFACE
  "${UdonBLAS_INCLUDE_DIRS}"
  "${UdonDNN_INCLUDE_DIRS}"
  "${UdonATen_INCLUDE_DIRS}")

# The Host C file, compiled next to the tokenizer tables (lfm2_tokenizer.h)
# that are generated from the tokenizer files at build time.
set(chat_host lfm2_chat.c)
if(_UDONCL_LFM2_LOGIT_HOST)
  set(chat_host "${_UDONCL_LFM2_LOGIT_HOST}")
endif()
udontokenizers_add_huggingface_model(lfm2_chat_host
  TOKENIZER_DIRECTORY "${UDONCL_LFM2_TOKENIZER_DIRECTORY}"
  SYMBOL lfm2_tokenizer
  SOURCES "${chat_host}")
target_include_directories(lfm2_chat_host INTERFACE
  "${UdonONNXRuntime_INCLUDE_DIRS}")
target_compile_definitions(lfm2_chat_host INTERFACE
  LFM2_CAPACITY=${capacity}u
  LFM2_MAX_NEW_TOKENS=${max_new_tokens}u)

# The ArgMax kernel the Host launches by name.
if(UDONCL_LFM2_TRITON)
  target_compile_definitions(lfm2_chat_host INTERFACE LFM2_TRITON_ARGMAX=1)
  udoncl_add_triton_library(lfm2_argmax
    SOURCE argmax.py KERNEL_NAME lfm2_argmax_triton NUM_WARPS 1
    SIGNATURE "*fp32,*i32" GRID "1,1,1" BUFFER_SIZES 65536 1)
elseif(UDONCL_LFM2_TRITON_ARGMAX_MLIR)
  cmake_path(ABSOLUTE_PATH UDONCL_LFM2_TRITON_ARGMAX_MLIR NORMALIZE
    OUTPUT_VARIABLE argmax_mlir)
  if(NOT EXISTS "${argmax_mlir}")
    message(FATAL_ERROR "Set UDONCL_LFM2_TRITON_ARGMAX_MLIR to an existing MLIR file")
  endif()
  target_compile_definitions(lfm2_chat_host INTERFACE LFM2_TRITON_ARGMAX=1)
  udoncl_add_device_library(lfm2_argmax "${argmax_mlir}")
else()
  udoncl_add_device_library(lfm2_argmax argmax.cl)
endif()

# The Unity library. The real model stores its Device buffers and weights as
# four words per RGBA32 float texel.
if(_UDONCL_LFM2_LOGIT_HOST)
  set(add_artifact udoncl_add_native_library)
  set(artifact_args DEVICE_TEXEL_FORMAT "${_UDONCL_LFM2_LOGIT_TEXEL_FORMAT}")
else()
  set(add_artifact udoncl_add_unity_library)
  set(artifact_args DEVICE_TEXEL_FORMAT rgba32_float
    CAPTURE_DISPATCH_SITES ${UDONCL_LFM2_CAPTURE_DISPATCH_SITES})
endif()
cmake_language(CALL "${add_artifact}" lfm2-chat
  ${artifact_args}
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES
    lfm2_model
    lfm2_chat_host
    UdonONNXRuntime::UdonONNXRuntime
    UdonTokenizers::UdonTokenizers
  DEVICE_LIBRARIES
    lfm2_argmax
  LIBRARIES
    UdonONNXOperators::UdonONNXOperators
    UdonATen::UdonATen
    UdonBLAS::UdonBLAS)
