cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_opencl_user_kernel_overflow LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# A user OpenCL C kernel launched over more work items than its output
# buffer has words: the build rejects the launch.
udoncl_add_host_library(user_kernel_overflow_host host.c)
udoncl_add_device_library(user_kernel_overflow_device kernels.cl)
udoncl_add_unity_library(opencl-user-kernel-overflow
  HOST_LIBRARIES user_kernel_overflow_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES user_kernel_overflow_device)
