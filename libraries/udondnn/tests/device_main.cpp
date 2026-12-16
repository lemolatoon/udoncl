#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include "Bindings.h"
#include "DeviceCases.h"
#include <iostream>

extern "C" size_t udondnn_cpu_gid;
size_t udondnn_cpu_gid;
extern "C" size_t udondnn_activation_cpu_gid;
size_t udondnn_activation_cpu_gid;
extern "C" size_t udondnn_pooling_cpu_gid;
size_t udondnn_pooling_cpu_gid;
extern "C" size_t udondnn_softmax_cpu_gid;
size_t udondnn_softmax_cpu_gid;
extern "C" size_t udondnn_batchnorm_cpu_gid;
size_t udondnn_batchnorm_cpu_gid;
extern "C" size_t udondnn_op_tensor_cpu_gid;
size_t udondnn_op_tensor_cpu_gid;
extern "C" size_t udonaten_rms_norm_small_cpu_gid;
size_t udonaten_rms_norm_small_cpu_gid;
extern "C" size_t udonaten_embedding_cpu_gid;
size_t udonaten_embedding_cpu_gid;
extern "C" size_t udonaten_tile_cpu_gid;
size_t udonaten_tile_cpu_gid;
extern "C" size_t udonaten_arena_pointwise_cpu_gid_x;
size_t udonaten_arena_pointwise_cpu_gid_x;
extern "C" size_t udonaten_arena_pointwise_cpu_gid_y;
size_t udonaten_arena_pointwise_cpu_gid_y;
extern "C" size_t udonaten_arena_tile_cpu_gid_x;
size_t udonaten_arena_tile_cpu_gid_x;
extern "C" size_t udonaten_arena_tile_cpu_gid_y;
size_t udonaten_arena_tile_cpu_gid_y;
extern "C" size_t udonaten_arena_rms_cpu_gid_x;
size_t udonaten_arena_rms_cpu_gid_x;
extern "C" size_t udonaten_arena_rms_cpu_gid_y;
size_t udonaten_arena_rms_cpu_gid_y;
extern "C" size_t udonblas_cpu_gid;
size_t udonblas_cpu_gid;
extern "C" size_t udonblas_sgemv_cpu_gid;
size_t udonblas_sgemv_cpu_gid;
extern "C" size_t udonblas_saxpy_cpu_gid;
size_t udonblas_saxpy_cpu_gid;
extern "C" size_t udonblas_sdot_product_cpu_gid;
size_t udonblas_sdot_product_cpu_gid;
extern "C" size_t udonblas_sdot_reduce_cpu_gid;
size_t udonblas_sdot_reduce_cpu_gid;

int main(int argc, char **argv) {
  if (argc != 22) {
    std::cerr << "usage: udondnn-device convolution-fragment "
                 "activation-fragment pooling-fragment softmax-fragment "
                 "batchnorm-fragment op-tensor-fragment rmsnorm-fragment "
                 "gather-fragment tile-fragment "
                 "aten-rms-reduce-fragment aten-rms-finalize-fragment "
                 "sgemm-fragment sgemv-fragment saxpy-fragment "
                 "sdot-product-fragment sdot-reduce-fragment "
                 "arena-pointwise-fragment arena-tile-fragment "
                 "arena-rms-reduce-fragment arena-rms-finalize-fragment "
                 "vertex\n";
    return 2;
  }
  try {
    using namespace udondnn::device_cases;
    native_opencl::Session session(
        deviceSource(),
        manifestBindings(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6],
                         argv[7], argv[8], argv[9], argv[10], argv[11],
                         argv[12], argv[13], argv[14], argv[15], argv[16],
                         argv[17], argv[18], argv[19], argv[20]),
        argv[21]);
    udondnnHandle_t handle = 0;
    require(udondnnCreate(&handle), UDONDNN_STATUS_SUCCESS, "udondnnCreate");
    descriptorCapacity();
    const auto convolutionResult = convolution(handle);
    const auto activationResult = activation(handle);
    const auto poolingResult = pooling(handle);
    const auto softmaxResult = softmax(handle);
    const auto batchNormResult = batchNorm(handle);
    const auto opTensorResult = opTensor(handle);
    const auto pointwiseResult = pointwise(handle);
    const auto rmsNormResult = rmsNorm(handle);
    const auto embeddingResult = embedding(handle);
    const auto tileResult = tile(handle);
    invalidArguments(handle);
    require(udondnnDestroy(handle), UDONDNN_STATUS_SUCCESS, "udondnnDestroy");

    if (udoncl_cl_live_objects())
      throw std::runtime_error("OpenCL object leak");
    const auto report = [](const char *label, Result result, bool printCases) {
      std::cout << label << "_outputs=" << result.outputs << ' ';
      if (printCases)
        std::cout << label << "_cases=" << result.cases << ' ';
      std::cout << label << "_max_error=" << result.maximumError << ' ';
    };
    std::cout << "udondnn_convolution_outputs=" << convolutionResult.outputs
              << " convolution_cases=" << convolutionResult.cases
              << " convolution_max_error=" << convolutionResult.maximumError
              << ' ';
    report("activation", activationResult, true);
    report("pooling", poolingResult, true);
    report("softmax", softmaxResult, true);
    report("batchnorm", batchNormResult, true);
    report("optensor", opTensorResult, true);
    report("rmsnorm", rmsNormResult, false);
    report("embedding", embeddingResult, false);
    report("tile", tileResult.regular, false);
    report("arena_tile", tileResult.arena, false);
    report("arena_pointwise", pointwiseResult, false);
    std::cout << "renderer=" << session.deviceName()
              << " draws=" << session.drawCount() << "\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
