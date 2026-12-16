cmake_minimum_required(VERSION 3.30...4.2)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build, e.g. cmake --preset udoncl")
endif()
project(udoncl VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# Use the same installation for LLVM and MLIR on every host OS.
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/cmake/llvm-lock.json"
  "${PROJECT_SOURCE_DIR}/cmake/onnx-mlir-lock.json")
file(READ "${PROJECT_SOURCE_DIR}/cmake/llvm-lock.json" vrc_llvm_lock)
string(JSON VRC_LLVM_VERSION GET "${vrc_llvm_lock}" version)
include(cmake/VRCFindLLVM.cmake)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(cmake/VRCTritonIR.cmake)
include(CTest)
find_package(ONNXMLIR CONFIG REQUIRED
  PATHS "${PROJECT_SOURCE_DIR}/.deps/onnx-mlir/lib/cmake/ONNXMLIR"
  NO_DEFAULT_PATH)
option(VRC_ENABLE_NATIVE_FRAGMENT_TESTS "Run native Host binaries with software fragment rendering" ON)
include(cmake/VRCBuildOptions.cmake)
add_subdirectory(include/VRC/Dialect)
add_subdirectory(include/VRC/Conversion)
add_subdirectory(lib/Dialect)
add_subdirectory(lib/Analysis)
add_subdirectory(lib/Conversion/LLVMToHighLevel)
add_subdirectory(lib/Conversion/BoundaryFrontend)
add_subdirectory(lib/Conversion/ONNXToUdonHost)
include(lib/Conversion/ONNXToUdonHost/UdonCLLocalSources.cmake)
add_subdirectory(lib/Conversion/ONNXHostMetadata)
add_subdirectory(lib/Conversion/HighLevelToUdonHL)
add_subdirectory(lib/Conversion/VRCToUdonHL)
add_subdirectory(lib/Conversion/HighLevelToVRCGPU)
if(TARGET TritonIR)
  add_subdirectory(lib/Conversion/TritonToGather)
endif()
add_subdirectory(lib/Conversion/UdonHLToNativeTest)
add_subdirectory(lib/Conversion/NativeHost)
add_subdirectory(lib/Conversion/UdonHLToUdonAsm)
add_subdirectory(lib/Conversion/HostStoragePipeline)
add_subdirectory(lib/ABI/Manifest)
add_subdirectory(lib/Target/HLSL)
add_subdirectory(lib/Target/UdonAssembly)
if(VRC_ENABLE_NATIVE_FRAGMENT_TESTS)
  add_subdirectory(lib/Runtime/OpenCL)
  add_subdirectory(lib/Testing/NativeFragment)
  add_subdirectory(lib/Testing/NativeOpenCL)
  add_subdirectory(lib/Runtime/NativeHost)
endif()
add_subdirectory(tools/vrc-opt)
add_subdirectory(tools/onnx-frontend)
add_subdirectory(tools/vrc-translate)
add_subdirectory(tools/vrccl)
include(GNUInstallDirs)
add_subdirectory(libraries/udonlibc)
add_subdirectory(libraries/udonhostutils)
install(TARGETS vrccl vrc-opt udoncl-onnx-frontend
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        COMPONENT UdonCLCompiler)
if(TARGET TritonIR)
  install(FILES "${UDONCL_TRITON_LICENSE}"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/UdonCL"
    RENAME Triton.LICENSE
    COMPONENT UdonCLCompiler)
endif()
install(FILES scripts/triton/export_ttir.py
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udoncl/triton"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonCLConfig.cmake
  cmake/UdonCLConfigVersion.cmake
  cmake/UdonCLLowerTriton.cmake
  cmake/UdonCLTriton.cmake
  cmake/UdonCLCompileArtifact.cmake
  cmake/UdonCLCompileUnityLibrary.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonCL"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonBLASConfig.cmake
  cmake/UdonBLASConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonBLAS"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonDNNConfig.cmake
  cmake/UdonDNNConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonDNN"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonATenConfig.cmake
  cmake/UdonATenConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonATen"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonONNXOperatorsConfig.cmake
  cmake/UdonONNXOperatorsConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonONNXOperators"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonONNXRuntimeConfig.cmake
  cmake/UdonONNXRuntimeConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonONNXRuntime"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonTokenizersConfig.cmake
  cmake/UdonTokenizersConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonTokenizers"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonLibCConfig.cmake
  cmake/UdonLibCConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonLibC"
  COMPONENT UdonCLCompiler)
install(FILES
  cmake/UdonHostUtilsConfig.cmake
  cmake/UdonHostUtilsConfigVersion.cmake
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/UdonHostUtils"
  COMPONENT UdonCLCompiler)
install(FILES
  include/udoncl/export.h
  include/udoncl/array.h
  include/udoncl/string.h
  include/udoncl/debug.h
  include/udoncl/raw_memory.h
  include/udoncl/udon_abi_layout.h
  include/udoncl/device_memory.h
  include/udoncl/onnx_types.h
  include/udoncl/onnx_device_limits.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/udoncl"
  COMPONENT UdonCLCompiler)
install(FILES include/VRC/Runtime/OpenCL/Backend.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/VRC/Runtime/OpenCL"
  COMPONENT UdonCLCompiler)
install(FILES
  lib/Runtime/OpenCL/OpenCLAOT.c
  lib/Runtime/OpenCL/DeviceMemory.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udoncl/runtime"
  COMPONENT UdonCLCompiler)
install(FILES
  scripts/compile_onnx_mlir.py
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udoncl/onnx"
  COMPONENT UdonCLCompiler)

install(FILES libraries/udonblas/include/udonblas.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udonblas/src/udonblas.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonblas/src"
  COMPONENT UdonCLCompiler)
install(DIRECTORY libraries/udonblas/device
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonblas"
  COMPONENT UdonCLCompiler
  FILES_MATCHING PATTERN "*.cl")
install(FILES libraries/udondnn/include/udondnn.h
  libraries/udonaten/include/udonaten.h
  libraries/udononnxoperators/include/udononnxoperators.h
  libraries/udononnxruntime/include/udononnxruntime.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udontokenizers/include/udontokenizers.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udontokenizers/src/udontokenizers.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udontokenizers/src"
  COMPONENT UdonCLCompiler)
install(FILES scripts/compile_tokenizer_tables.py
  scripts/tokenizer_split_classes.json
  scripts/tokenizer_normalizer_tables.json
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udontokenizers"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udondnn/src/udondnn.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udondnn/src"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udonaten/src/udonaten.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonaten/src"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udononnxoperators/src/matmul_nbits.c
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udononnxoperators/src"
  COMPONENT UdonCLCompiler)
install(FILES libraries/udononnxruntime/src/udononnxruntime.c
              libraries/udononnxruntime/src/udononnxruntime_internal.h
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udononnxruntime/src"
  COMPONENT UdonCLCompiler)
install(DIRECTORY libraries/udononnxoperators/device
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udononnxoperators"
  COMPONENT UdonCLCompiler
  FILES_MATCHING PATTERN "*.cl")
install(DIRECTORY libraries/udondnn/device
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udondnn"
  COMPONENT UdonCLCompiler
  FILES_MATCHING PATTERN "*.cl")
install(DIRECTORY libraries/udonaten/device
  DESTINATION "${CMAKE_INSTALL_DATADIR}/udonaten"
  COMPONENT UdonCLCompiler
  FILES_MATCHING PATTERN "*.cl")
install(DIRECTORY third_party/OpenCL-Headers/CL
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT UdonCLCompiler)
install(FILES third_party/OpenCL-Headers/LICENSE
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/UdonCL"
  RENAME OpenCL-Headers.LICENSE
  COMPONENT UdonCLCompiler)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
