cmake_minimum_required(VERSION 3.24)
project(udoncl_sd LANGUAGES NONE)

# The Stable Diffusion 1.5 VAE decoder in a VRChat world: one Host C file
# (sd_vae.c) runs the decoder on a fixed latent. The decoder graph is
# written at configure time from the pinned fp32 VAE weights that
# scripts/fetch_sd15_vae.py downloads and verifies (generate_vae_onnx.py),
# by default with int8 per-channel weights read through DequantizeLinear.
find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonBLAS 0.1 CONFIG REQUIRED)
find_package(UdonDNN 0.1 CONFIG REQUIRED)
find_package(UdonATen 0.1 CONFIG REQUIRED)
find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)
find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)

set(UDONCL_SD_VAE_WEIGHTS "" CACHE FILEPATH
  "The SD 1.5 VAE safetensors file (scripts/fetch_sd15_vae.py)")
set(UDONCL_SD_LATENT_SIDE 64 CACHE STRING
  "Latent extent; the image is eight times larger (64: 512 x 512)")
set(UDONCL_SD_VAE_WEIGHT_TYPE int8 CACHE STRING
  "Stored type of the convolution and linear weights: int8 or float32")
set_property(CACHE UDONCL_SD_VAE_WEIGHT_TYPE PROPERTY STRINGS int8 float32)
if(NOT UDONCL_SD_VAE_WEIGHT_TYPE MATCHES "^(int8|float32)$")
  message(FATAL_ERROR "UDONCL_SD_VAE_WEIGHT_TYPE must be int8 or float32")
endif()
if(NOT UDONCL_SD_VAE_WEIGHTS OR NOT EXISTS "${UDONCL_SD_VAE_WEIGHTS}")
  message(FATAL_ERROR "Set UDONCL_SD_VAE_WEIGHTS to an existing path")
endif()
if(NOT UDONCL_SD_LATENT_SIDE MATCHES "^[1-9][0-9]*$" OR
   UDONCL_SD_LATENT_SIDE GREATER 64)
  message(FATAL_ERROR "UDONCL_SD_LATENT_SIDE must be an integer from 1 to 64")
endif()

set(model "${CMAKE_CURRENT_BINARY_DIR}/sd_vae_decoder.onnx")
set(latent "${CMAKE_CURRENT_BINARY_DIR}/sd_latent.h")
execute_process(
  COMMAND "${Python3_EXECUTABLE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/generate_vae_onnx.py"
          "${UDONCL_SD_VAE_WEIGHTS}" -o "${model}"
          --latent-side ${UDONCL_SD_LATENT_SIDE}
          --weight-type ${UDONCL_SD_VAE_WEIGHT_TYPE}
          --latent-header "${latent}"
          --latent-raw "${CMAKE_CURRENT_BINARY_DIR}/sd_latent.bin"
  RESULT_VARIABLE result
  OUTPUT_VARIABLE stdout
  ERROR_VARIABLE stderr)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "SD VAE ONNX generation failed:\n${stdout}${stderr}")
endif()

udoncl_add_onnx_host_library(sd_vae_model MODEL vae "${model}")
target_include_directories(sd_vae_model INTERFACE
  "${UdonBLAS_INCLUDE_DIRS}"
  "${UdonDNN_INCLUDE_DIRS}"
  "${UdonATen_INCLUDE_DIRS}")

udoncl_add_host_library(sd_vae_host sd_vae.c)
target_include_directories(sd_vae_host INTERFACE
  "${UdonONNXRuntime_INCLUDE_DIRS}"
  "${CMAKE_CURRENT_BINARY_DIR}")
math(EXPR image_side "${UDONCL_SD_LATENT_SIDE} * 8")
target_compile_definitions(sd_vae_host INTERFACE
  SD_LATENT_SIDE=${UDONCL_SD_LATENT_SIDE}
  SD_IMAGE_SIDE=${image_side})

# The Unity library. The decoder's Device buffers and weights are stored as
# four words per RGBA32 float texel.
udoncl_add_unity_library(sd-vae
  DEVICE_TEXEL_FORMAT rgba32_float
  OMIT_INTERMEDIATE_IR
  HOST_LIBRARIES
    sd_vae_model
    sd_vae_host
    UdonONNXRuntime::UdonONNXRuntime
  LIBRARIES
    UdonONNXOperators::UdonONNXOperators
    UdonATen::UdonATen
    UdonBLAS::UdonBLAS)

# One UNet denoising step (sd_unet.c), when the UNet weights are given
# (scripts/fetch_sd15_weights.py unet): the noise prediction for fixed
# inputs, batch 2 (the conditional and unconditional halves of
# classifier-free guidance) at the latent side above.
set(UDONCL_SD_UNET_WEIGHTS "" CACHE FILEPATH
  "The SD 1.5 UNet fp16 safetensors file (scripts/fetch_sd15_weights.py unet)")
set(UDONCL_SD_UNET_WEIGHT_TYPE int4 CACHE STRING
  "Stored type of the UNet's convolution and linear weights: int4 (blocks of 32 input channels; conv_in and conv_out int8), int8 or float32")
set_property(CACHE UDONCL_SD_UNET_WEIGHT_TYPE PROPERTY STRINGS int4 int8 float32)
if(NOT UDONCL_SD_UNET_WEIGHT_TYPE MATCHES "^(int4|int8|float32)$")
  message(FATAL_ERROR "UDONCL_SD_UNET_WEIGHT_TYPE must be int4, int8 or float32")
endif()
if(UDONCL_SD_UNET_WEIGHTS)
  if(NOT EXISTS "${UDONCL_SD_UNET_WEIGHTS}")
    message(FATAL_ERROR "UDONCL_SD_UNET_WEIGHTS does not exist")
  endif()
  math(EXPR unet_remainder "${UDONCL_SD_LATENT_SIDE} % 8")
  if(NOT unet_remainder EQUAL 0)
    message(FATAL_ERROR "The UNet needs UDONCL_SD_LATENT_SIDE to be a multiple of 8")
  endif()
  set(unet_model "${CMAKE_CURRENT_BINARY_DIR}/sd_unet.onnx")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/generate_unet_onnx.py"
            "${UDONCL_SD_UNET_WEIGHTS}" -o "${unet_model}"
            --latent-side ${UDONCL_SD_LATENT_SIDE} --batch 2
            --weight-type ${UDONCL_SD_UNET_WEIGHT_TYPE}
            --inputs-header "${CMAKE_CURRENT_BINARY_DIR}/sd_unet_inputs.h"
            --inputs-raw "${CMAKE_CURRENT_BINARY_DIR}/sd_unet_inputs"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "SD UNet ONNX generation failed:\n${stdout}${stderr}")
  endif()
  udoncl_add_onnx_host_library(sd_unet_model MODEL unet "${unet_model}")
  target_include_directories(sd_unet_model INTERFACE
    "${UdonBLAS_INCLUDE_DIRS}"
    "${UdonDNN_INCLUDE_DIRS}"
    "${UdonATen_INCLUDE_DIRS}")
  udoncl_add_host_library(sd_unet_host sd_unet.c)
  target_include_directories(sd_unet_host INTERFACE
    "${UdonONNXRuntime_INCLUDE_DIRS}"
    "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(sd_unet_host INTERFACE
    SD_LATENT_SIDE=${UDONCL_SD_LATENT_SIDE}
    SD_BATCH=2)
  udoncl_add_unity_library(sd-unet
    DEVICE_TEXEL_FORMAT rgba32_float
    OMIT_INTERMEDIATE_IR
    HOST_LIBRARIES
      sd_unet_model
      sd_unet_host
      UdonONNXRuntime::UdonONNXRuntime
    LIBRARIES
      UdonONNXOperators::UdonONNXOperators
      UdonATen::UdonATen
      UdonBLAS::UdonBLAS)
endif()

# The text encoder (sd_text_encoder.c), when its weights and the CLIP
# tokenizer are given (scripts/fetch_sd15_weights.py text_encoder and
# scripts/fetch_clip_tokenizer.py): the Host tokenizes the empty prompt and
# UDONCL_SD_PROMPT with the CLIP tokenizer (padded to 77 tokens) and encodes
# both, batch 2, into the text conditioning of the UNet.
set(UDONCL_SD_TEXT_ENCODER_WEIGHTS "" CACHE FILEPATH
  "The SD 1.5 text encoder fp16 safetensors file (scripts/fetch_sd15_weights.py text_encoder)")
set(UDONCL_SD_TOKENIZER_DIRECTORY "" CACHE PATH
  "The CLIP ViT-L/14 tokenizer files (scripts/fetch_clip_tokenizer.py)")
set(UDONCL_SD_PROMPT "a photograph of an astronaut riding a horse" CACHE STRING
  "The prompt the text encoder example encodes")
set(UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE int4 CACHE STRING
  "Stored type of the text encoder's linear weights: int4 (blocks of 32 input channels), int8 or float32")
set_property(CACHE UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE PROPERTY STRINGS int4 int8 float32)
if(NOT UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE MATCHES "^(int4|int8|float32)$")
  message(FATAL_ERROR "UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE must be int4, int8 or float32")
endif()
if(UDONCL_SD_TEXT_ENCODER_WEIGHTS)
  if(NOT EXISTS "${UDONCL_SD_TEXT_ENCODER_WEIGHTS}")
    message(FATAL_ERROR "UDONCL_SD_TEXT_ENCODER_WEIGHTS does not exist")
  endif()
  if(NOT UDONCL_SD_TOKENIZER_DIRECTORY OR
     NOT EXISTS "${UDONCL_SD_TOKENIZER_DIRECTORY}/tokenizer.json")
    message(FATAL_ERROR "Set UDONCL_SD_TOKENIZER_DIRECTORY to the CLIP tokenizer files")
  endif()
  find_package(UdonTokenizers 0.1 CONFIG REQUIRED)
  set(text_encoder_model "${CMAKE_CURRENT_BINARY_DIR}/sd_text_encoder.onnx")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/generate_text_encoder_onnx.py"
            "${UDONCL_SD_TEXT_ENCODER_WEIGHTS}" -o "${text_encoder_model}"
            --batch 2 --weight-type ${UDONCL_SD_TEXT_ENCODER_WEIGHT_TYPE}
            --prompt "${UDONCL_SD_PROMPT}"
            --prompt-header "${CMAKE_CURRENT_BINARY_DIR}/sd_prompt.h"
            --prompt-json "${CMAKE_CURRENT_BINARY_DIR}/sd_prompts.json"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "SD text encoder ONNX generation failed:
${stdout}${stderr}")
  endif()
  udoncl_add_onnx_host_library(sd_text_encoder_model
    MODEL text_encoder "${text_encoder_model}")
  target_include_directories(sd_text_encoder_model INTERFACE
    "${UdonBLAS_INCLUDE_DIRS}"
    "${UdonDNN_INCLUDE_DIRS}"
    "${UdonATen_INCLUDE_DIRS}")
  # The Host C file, compiled next to the tokenizer tables
  # (clip_tokenizer.h) generated from the tokenizer files at build time.
  udontokenizers_add_huggingface_model(sd_text_encoder_host
    TOKENIZER_DIRECTORY "${UDONCL_SD_TOKENIZER_DIRECTORY}"
    SYMBOL clip_tokenizer
    SOURCES sd_text_encoder.c)
  target_include_directories(sd_text_encoder_host INTERFACE
    "${UdonONNXRuntime_INCLUDE_DIRS}"
    "${CMAKE_CURRENT_BINARY_DIR}")
  udoncl_add_unity_library(sd-text-encoder
    DEVICE_TEXEL_FORMAT rgba32_float
    OMIT_INTERMEDIATE_IR
    HOST_LIBRARIES
      sd_text_encoder_model
      sd_text_encoder_host
      UdonONNXRuntime::UdonONNXRuntime
      UdonTokenizers::UdonTokenizers
    LIBRARIES
      UdonONNXOperators::UdonONNXOperators
      UdonATen::UdonATen
      UdonBLAS::UdonBLAS)
endif()

# The three models of the whole pipeline in one ONNX Host library, when the
# UNet and text encoder weights are given: native_pipeline/ runs it.
if(UDONCL_SD_UNET_WEIGHTS AND UDONCL_SD_TEXT_ENCODER_WEIGHTS)
  udoncl_add_onnx_host_library(sd_pipeline_models
    MODEL text_encoder "${text_encoder_model}"
    MODEL unet "${unet_model}"
    MODEL vae "${model}")
endif()
