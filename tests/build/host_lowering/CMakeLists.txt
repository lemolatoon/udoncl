cmake_minimum_required(VERSION 3.30...4.2)
project(udoncl_host_lowering LANGUAGES NONE)

find_package(UdonCL 0.1 REQUIRED CONFIG)

# Minimal Host C programs, one per Host lowering bug, built as Unity libraries
# through the package. tests/boundary/host_lowering.py builds one target and
# runs the same Host natively (tests/boundary/host_lowering_runner.cpp) over
# the kernel shaders of its artifact. Every Host exports initialize(),
# run(int), read_result(int) and dispose().
udoncl_add_device_library(host_lowering_device kernels.cl)

# Hosts that launch the OpenCL C kernel of kernels.cl.
foreach(case IN ITEMS two_buffers clear_kernel buffer_helper)
  udoncl_add_host_library(host_lowering_${case}_host ${case}.c)
  string(REPLACE "_" "-" target "host-lowering-${case}")
  udoncl_add_unity_library(${target}
    HOST_LIBRARIES host_lowering_${case}_host UdonCL::OpenCLRuntime
    DEVICE_LIBRARIES host_lowering_device)
endforeach()

# A Host that creates three kernels by name, whose literals share their
# symbol names with the OpenCL runtime's kernel name table.
udoncl_add_device_library(host_lowering_kernel_names_device kernel_names.cl)
udoncl_add_host_library(host_lowering_kernel_names_host kernel_names.c)
udoncl_add_unity_library(host-lowering-kernel-names
  HOST_LIBRARIES host_lowering_kernel_names_host UdonCL::OpenCLRuntime
  DEVICE_LIBRARIES host_lowering_kernel_names_device)

# Hosts without OpenCL.
foreach(case IN ITEMS constant_table constant_rows equality_latch two_rows)
  udoncl_add_host_library(host_lowering_${case}_host ${case}.c)
  string(REPLACE "_" "-" target "host-lowering-${case}")
  udoncl_add_unity_library(${target} HOST_LIBRARIES host_lowering_${case}_host)
endforeach()
