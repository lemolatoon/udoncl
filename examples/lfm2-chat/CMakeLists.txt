cmake_minimum_required(VERSION 3.24)
project(udoncl_lfm2_chat LANGUAGES NONE)

# An LFM2.5-1.2B-JP chat in one Host C file (lfm2_chat.c) and one OpenCL C
# kernel (argmax.cl). The model and the tokenizer are the pinned LFM2 files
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
set(UDONCL_LFM2_CAPTURE_DISPATCH_SITES "" CACHE STRING
  "Optional semicolon-separated Host dispatch sites to capture")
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
udoncl_add_onnx_host_library(lfm2_model
  MODEL lfm2 "${UDONCL_LFM2_ONNX_MODEL}"
  DIMENSIONS batch_size=1 sequence_length=1
  DIMENSION_BOUNDS past_sequence_length=${past_length}
  DIMENSION_ALIASES total_sequence_length=past_sequence_length+1)
target_include_directories(lfm2_model INTERFACE
  "${UdonBLAS_INCLUDE_DIRS}"
  "${UdonDNN_INCLUDE_DIRS}"
  "${UdonATen_INCLUDE_DIRS}")

# The Host C file, compiled next to the tokenizer tables (lfm2_tokenizer.h)
# that are generated from the tokenizer files at build time.
udontokenizers_add_huggingface_model(lfm2_chat_host
  TOKENIZER_DIRECTORY "${UDONCL_LFM2_TOKENIZER_DIRECTORY}"
  SYMBOL lfm2_tokenizer
  SOURCES lfm2_chat.c)
target_include_directories(lfm2_chat_host INTERFACE
  "${UdonONNXRuntime_INCLUDE_DIRS}")
target_compile_definitions(lfm2_chat_host INTERFACE
  LFM2_CAPACITY=${capacity}u
  LFM2_MAX_NEW_TOKENS=${max_new_tokens}u)

# The ArgMax kernel the Host launches by name.
udoncl_add_device_library(lfm2_argmax argmax.cl)

# The Unity library. The real model stores its Device buffers and weights as
# four words per RGBA32 float texel.
udoncl_add_unity_library(lfm2-chat
  DEVICE_TEXEL_FORMAT rgba32_float
  CAPTURE_DISPATCH_SITES ${UDONCL_LFM2_CAPTURE_DISPATCH_SITES}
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
