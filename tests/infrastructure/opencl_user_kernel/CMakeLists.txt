cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_opencl_user_kernel LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# A Host C written against the standard OpenCL API and the OpenCL AOT
# runtime, with OpenCL C kernels of its own and private Device buffers: the
# Host source names the program and the exports, and no config is needed.
udoncl_add_host_library(user_kernel_host host.c)
udoncl_add_device_library(user_kernel_device kernels.cl)
udoncl_add_unity_library(opencl-user-kernel
  HOST_LIBRARIES user_kernel_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES user_kernel_device)

# The same kernel launched over a run-time global work size, which the build
# cannot derive.
udoncl_add_host_library(user_kernel_dynamic_host dynamic.c)
udoncl_add_unity_library(opencl-user-kernel-dynamic
  HOST_LIBRARIES user_kernel_dynamic_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES user_kernel_device)

# Replace one body with GPU-dialect MLIR while keeping the same Host launch.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/host.c" mixed_host)
string(REPLACE "user_scale" "mlir_scale" mixed_host "${mixed_host}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/mixed_host.c"
  CONTENT "${mixed_host}")
udoncl_add_host_library(mixed_kernel_host "${CMAKE_CURRENT_BINARY_DIR}/mixed_host.c")
udoncl_add_device_library(mixed_kernel_device kernels.cl
  "${CMAKE_CURRENT_SOURCE_DIR}/../../boundary/opencl_user_device.mlir")
udoncl_add_unity_library(opencl-user-kernel-mixed
  HOST_LIBRARIES mixed_kernel_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES mixed_kernel_device)
