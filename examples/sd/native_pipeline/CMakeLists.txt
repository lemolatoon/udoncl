cmake_minimum_required(VERSION 3.24)
project(udoncl_sd_native_pipeline LANGUAGES NONE)

find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonLibC 0.1 CONFIG REQUIRED)
find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)
find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)
find_package(UdonATen 0.1 CONFIG REQUIRED)
find_package(UdonBLAS 0.1 CONFIG REQUIRED)
find_package(UdonTokenizers 0.1 CONFIG REQUIRED)

set(UDONCL_SD_MODEL_DIRECTORY "" CACHE PATH "Directory with the three SD ONNX models")
set(UDONCL_SD_TOKENIZER_DIRECTORY "" CACHE PATH "Cached CLIP tokenizer")
set(UDONCL_SD_NATIVE_TEXEL_FORMAT rgba32_float CACHE STRING "Native Device texel format")

udoncl_add_onnx_host_library(sd_pipeline_models
  MODEL text_encoder "${UDONCL_SD_MODEL_DIRECTORY}/sd_text_encoder.onnx"
  MODEL unet "${UDONCL_SD_MODEL_DIRECTORY}/sd_unet.onnx"
  MODEL vae "${UDONCL_SD_MODEL_DIRECTORY}/sd_vae_decoder.onnx")
udontokenizers_add_huggingface_model(sd_pipeline_host
  TOKENIZER_DIRECTORY "${UDONCL_SD_TOKENIZER_DIRECTORY}"
  SYMBOL clip_tokenizer
  SOURCES sd_pipeline.c sd_pipeline_host.c)
target_include_directories(sd_pipeline_host INTERFACE
  "${UdonONNXRuntime_INCLUDE_DIRS}" "${UdonATen_INCLUDE_DIRS}"
  "${UdonDNN_INCLUDE_DIRS}")
target_link_libraries(sd_pipeline_host INTERFACE UdonLibC::libc)
udoncl_add_native_library(sd-pipeline-native
  DEVICE_TEXEL_FORMAT "${UDONCL_SD_NATIVE_TEXEL_FORMAT}"
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES sd_pipeline_host sd_pipeline_models
    UdonONNXRuntime::UdonONNXRuntime UdonTokenizers::UdonTokenizers
  LIBRARIES UdonONNXOperators::UdonONNXOperators UdonATen::UdonATen
    UdonBLAS::UdonBLAS)
