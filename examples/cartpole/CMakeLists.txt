cmake_minimum_required(VERSION 3.24)
project(udoncl_cartpole LANGUAGES NONE)

find_package(UdonCL 0.1 CONFIG REQUIRED)
find_package(UdonBLAS 0.1 CONFIG REQUIRED)
find_package(UdonDNN 0.1 CONFIG REQUIRED)
find_package(UdonATen 0.1 CONFIG REQUIRED)
find_package(UdonONNXOperators 0.1 CONFIG REQUIRED)
find_package(UdonONNXRuntime 0.1 CONFIG REQUIRED)

set(UDONCL_CARTPOLE_ONNX_MODEL "" CACHE FILEPATH "Trained CartPole policy")
if(NOT EXISTS "${UDONCL_CARTPOLE_ONNX_MODEL}")
  message(FATAL_ERROR
    "Set UDONCL_CARTPOLE_ONNX_MODEL to the ONNX file produced by train_policy.py.")
endif()

udoncl_add_onnx_host_library(cartpole_model
  MODEL cartpole "${UDONCL_CARTPOLE_ONNX_MODEL}")
target_include_directories(cartpole_model INTERFACE
  "${UdonBLAS_INCLUDE_DIRS}"
  "${UdonDNN_INCLUDE_DIRS}"
  "${UdonATen_INCLUDE_DIRS}")

udoncl_add_host_library(cartpole_host host.c)
target_include_directories(cartpole_host INTERFACE "${UdonONNXRuntime_INCLUDE_DIRS}")

udoncl_add_unity_library(cartpole
  HOST_LIBRARIES
    cartpole_model
    cartpole_host
    UdonONNXRuntime::UdonONNXRuntime
    UdonDNN::OpenCLRuntime
  DEVICE_LIBRARIES
    UdonATen::Device
    UdonBLAS::Device)
