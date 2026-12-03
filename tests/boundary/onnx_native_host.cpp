// The intrinsics and generated dispatchers a natively compiled UdonONNX Host
// runs on (onnx_native_host.h).
#define CL_TARGET_OPENCL_VERSION 120
#include "onnx_native_host.h"
#include "onnx_trace_executor.h"
#include <CL/cl.h>
#include <udononnxruntime_internal.h>
#include <cstdio>
#include <fstream>
#include <memory>

#ifdef _MSC_VER
#pragma warning(disable : 4100)
#endif

extern "C" {
// The CPU build of the normal_ kernel (onnx_native_normal.c).
extern size_t udonaten_normal_cpu_gid;
void udonaten_normal(const float *previous, float *output, int numel,
                     int threads, int seed_lo, int seed_hi, int offset_lo,
                     int offset_hi, float mean, float std);
// OpenCLAOT.c: the physical buffer of a cl_mem.
cl_int udonclResolvePhysicalBuffer(cl_mem buffer, cl_uint *physical_token);
}

namespace {
using onnx_trace::Words;

/// The handles of the buffers the program creates; the handles of model
/// files start at (graph_id + 1) << 24.
constexpr uint32_t firstProgramHandle = 0x40000000u;

struct Tensor {
  std::string name;
  udonclDataType_t type;
  std::vector<int64_t> dimensions;
  uint32_t handle;
  size_t words;
};

struct Model {
  std::string name;
  std::vector<std::vector<std::string>> declarations, create, run;
  std::vector<Tensor> tensors[2];
  // The registry entry udononnxGeneratedGetModel returns.
  std::vector<udononnxTensorMetadata_t> metadata[2];
  udononnxModel_t entry{};
  std::vector<cl_mem> bound[2];
  std::unique_ptr<onnx_trace::Kernels> kernels;
  std::vector<uint32_t> handles;
};

struct State {
  onnx_trace::Executor executor;
  std::vector<std::unique_ptr<Model>> models;
  uint32_t nextHandle = firstProgramHandle;
  std::string device = "none";
};

State &state() {
  static State instance;
  return instance;
}

Words *find(uint32_t handle) {
  auto &buffers = state().executor.buffers;
  auto found = buffers.find(handle);
  return found == buffers.end() ? nullptr : &found->second;
}
/// The buffer's words for the Host to read or write (`whole`: every word),
/// current in memory (see Executor::read and write); null when unknown.
Words *readable(uint32_t handle) {
  return find(handle) ? &state().executor.read(handle) : nullptr;
}
Words *writable(uint32_t handle, bool whole) {
  return find(handle) ? &state().executor.write(handle, whole) : nullptr;
}

cl_int unsupported(const char *kernel) {
  std::fprintf(stderr, "onnx-native-host: no CPU build of library kernel %s\n",
               kernel);
  return CL_INVALID_OPERATION;
}

udononnxStatus_t failed(const std::string &message) {
  std::fprintf(stderr, "onnx-native-host: %s\n", message.c_str());
  return UDONONNX_STATUS_EXECUTION_FAILURE;
}

Model *model(uint32_t graph) {
  auto &models = state().models;
  return graph < models.size() ? models[graph].get() : nullptr;
}

/// Copies `words` words between two buffers of the executor.
void copyWords(uint32_t from, uint32_t to, size_t words) {
  Words *source = find(from), *destination = find(to);
  if (!source || !destination || source->size() < words ||
      destination->size() < words)
    throw std::runtime_error("bound buffer too small");
  state().executor.copy(from, to, 0, 0, words);
}
} // namespace

namespace {
void loadModels(const std::vector<std::string> &paths) {
  auto &models = state().models;
  if (models.size() + paths.size() > UDONONNX_MAX_MODELS)
    throw std::runtime_error("too many models");
  for (const auto &path : paths) {
    std::ifstream input(path);
    if (!input)
      throw std::runtime_error("cannot read " + path);
    auto current = std::make_unique<Model>();
    auto *section = &current->declarations;
    for (std::string line; std::getline(input, line);) {
      auto words = onnx_trace::split(line);
      if (words.empty())
        continue;
      if (words[0] == "%create") {
        section = &current->create;
      } else if (words[0] == "%run") {
        section = &current->run;
      } else if (section == &current->declarations && words[0] == "model") {
        current->name = words.at(1);
      } else if (section == &current->declarations &&
                 (words[0] == "input" || words[0] == "output")) {
        Tensor tensor;
        tensor.name = words.at(1);
        tensor.type = static_cast<udonclDataType_t>(std::stoi(words.at(2)));
        size_t rank = std::stoul(words.at(3));
        if (words.size() != 6 + rank)
          throw std::runtime_error(path + ": malformed " + words[0]);
        for (size_t axis = 0; axis < rank; ++axis)
          tensor.dimensions.push_back(std::stoll(words[4 + axis]));
        tensor.handle = onnx_trace::hex(words[4 + rank]);
        tensor.words = std::stoul(words[5 + rank]);
        current->tensors[words[0] == "output"].push_back(tensor);
      } else {
        section->push_back(words);
      }
    }
    if (current->name.empty() || current->run.empty())
      throw std::runtime_error(path + ": not a model file");
    Model &added = *current;
    for (int output = 0; output < 2; ++output) {
      for (const Tensor &tensor : added.tensors[output])
        added.metadata[output].push_back(udononnxTensorMetadata_t{
            tensor.name.c_str(), tensor.type,
            static_cast<uint32_t>(tensor.dimensions.size()),
            tensor.dimensions.data(), nullptr});
      added.bound[output].assign(added.tensors[output].size(), nullptr);
    }
    added.entry.name = added.name.c_str();
    added.entry.graph_id = static_cast<uint32_t>(models.size());
    added.entry.inputs = added.metadata[0].data();
    added.entry.input_count = added.metadata[0].size();
    added.entry.outputs = added.metadata[1].data();
    added.entry.output_count = added.metadata[1].size();
    models.push_back(std::move(current));
  }
}

} // namespace

extern "C" int onnxNativeHostLoadModels(const char *const *paths, int count) {
  try {
    loadModels(std::vector<std::string>(paths, paths + count));
  } catch (const std::exception &failure) {
    std::fprintf(stderr, "onnx-native-host: %s\n", failure.what());
    return -1;
  }
  return 0;
}
extern "C" unsigned onnxNativeHostDispatches(void) {
  return state().executor.dispatches;
}
extern "C" unsigned onnxNativeHostDraws(void) { return state().executor.draws; }
extern "C" unsigned onnxNativeHostLibraryDraws(void) {
  return state().executor.libraryDraws;
}
extern "C" unsigned onnxNativeHostUploads(void) {
  auto &resident = state().executor.resident;
  return resident ? unsigned(resident->counters().uploads) : 0;
}
extern "C" unsigned onnxNativeHostReadbacks(void) {
  auto &resident = state().executor.resident;
  return resident ? unsigned(resident->counters().readbacks) : 0;
}
extern "C" const char *onnxNativeHostDeviceName(void) {
  return state().device.c_str();
}

extern "C" {
// The generated dispatchers of the model Host.
size_t udononnxGeneratedGetModelCount(void) { return state().models.size(); }

udononnxStatus_t udononnxGeneratedGetModel(size_t index,
                                           const udononnxModel_t **entry) {
  Model *found = model(static_cast<uint32_t>(index));
  if (!found || !entry)
    return UDONONNX_STATUS_INVALID_VALUE;
  *entry = &found->entry;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedCreate(uint32_t graph_id,
                                         cl_command_queue queue) {
  Model *found = model(graph_id);
  if (!found || !queue)
    return UDONONNX_STATUS_INVALID_VALUE;
  if (found->kernels)
    return UDONONNX_STATUS_INVALID_STATE;
  auto &executor = state().executor;
  try {
    found->kernels = std::make_unique<onnx_trace::Kernels>();
    for (const auto &words : found->declarations)
      if (!found->kernels->declare(words))
        throw std::runtime_error("unknown declaration " + words[0]);
    found->kernels->start(executor.resident.get());
    if (found->kernels->session)
      state().device = found->kernels->deviceName();
    for (const auto &command : found->create) {
      if (command[0] == "buffer")
        found->handles.push_back(onnx_trace::hex(command[1]));
      executor.execute(command, *found->kernels);
    }
  } catch (const std::exception &failure) {
    found->kernels.reset();
    return failed(found->name + " Create: " + failure.what());
  }
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedBindMemory(uint32_t graph_id, uint32_t output,
                                             uint32_t index, cl_mem memory,
                                             int32_t extent, int32_t pitch) {
  Model *found = model(graph_id);
  if (!found || output > 1 || index >= found->bound[output].size())
    return UDONONNX_STATUS_INVALID_VALUE;
  if (extent || pitch)
    return UDONONNX_STATUS_NOT_SUPPORTED;
  found->bound[output][index] = memory;
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedRun(uint32_t graph_id, cl_command_queue queue,
                                      cl_event *completion) {
  Model *found = model(graph_id);
  if (completion)
    *completion = nullptr;
  if (!found || !queue)
    return UDONONNX_STATUS_INVALID_VALUE;
  if (!found->kernels)
    return UDONONNX_STATUS_NOT_INITIALIZED;
  std::vector<cl_uint> tokens[2];
  for (int output = 0; output < 2; ++output)
    for (cl_mem memory : found->bound[output]) {
      if (!memory)
        return UDONONNX_STATUS_MISSING_BINDING;
      tokens[output].push_back(0);
      if (udonclResolvePhysicalBuffer(memory, &tokens[output].back()) !=
          CL_SUCCESS)
        return UDONONNX_STATUS_INVALID_VALUE;
    }
  try {
    for (size_t index = 0; index < found->tensors[0].size(); ++index)
      copyWords(tokens[0][index], found->tensors[0][index].handle,
                found->tensors[0][index].words);
    for (const auto &command : found->run)
      state().executor.execute(command, *found->kernels);
    for (size_t index = 0; index < found->tensors[1].size(); ++index)
      copyWords(found->tensors[1][index].handle, tokens[1][index],
                found->tensors[1][index].words);
  } catch (const std::exception &failure) {
    return failed(found->name + " Run: " + failure.what());
  }
  return UDONONNX_STATUS_SUCCESS;
}

udononnxStatus_t udononnxGeneratedDispose(uint32_t graph_id) {
  Model *found = model(graph_id);
  if (!found)
    return UDONONNX_STATUS_INVALID_VALUE;
  for (uint32_t handle : found->handles)
    state().executor.release(handle);
  found->handles.clear();
  found->kernels.reset();
  for (auto &bound : found->bound)
    std::fill(bound.begin(), bound.end(), nullptr);
  return UDONONNX_STATUS_SUCCESS;
}

// The intrinsics of the OpenCL AOT runtime. Every command completes at
// issue and returns event 1, which __vrc_opencl_await accepts.
cl_uint __vrc_opencl_buffer_alloc(cl_uint logical_id, size_t bytes) {
  auto &current = state();
  uint32_t handle = current.nextHandle++;
  // The library kernels mask their addresses to a power of two of at least
  // 16384 words.
  current.executor.create(handle, (bytes + 3) / 4);
  return handle;
}

cl_uint __vrc_opencl_static_tensor(cl_uint resource_id, size_t bytes) {
  return 0;
}

cl_int __vrc_opencl_buffer_release(cl_uint physical_token) {
  if (!find(physical_token))
    return CL_INVALID_VALUE;
  state().executor.release(physical_token);
  return CL_SUCCESS;
}

cl_int __vrc_opencl_buffer_upload(cl_uint physical_token, size_t offset,
                                  size_t bytes, const void *source) {
  Words *buffer = find(physical_token);
  if (!buffer || offset + bytes > buffer->size() * 4)
    return CL_INVALID_VALUE;
  writable(physical_token, offset == 0 && bytes == buffer->size() * 4);
  std::memcpy(reinterpret_cast<unsigned char *>(buffer->data()) + offset,
              source, bytes);
  return 1;
}

cl_int __vrc_opencl_buffer_readback(cl_uint physical_token, size_t offset,
                                    size_t bytes, void *destination) {
  Words *buffer = readable(physical_token);
  if (!buffer || offset + bytes > buffer->size() * 4)
    return CL_INVALID_VALUE;
  std::memcpy(destination,
              reinterpret_cast<unsigned char *>(buffer->data()) + offset,
              bytes);
  return 1;
}

cl_int __vrc_opencl_buffer_copy(cl_uint source_token, cl_uint destination_token,
                                size_t source_offset, size_t destination_offset,
                                size_t bytes) {
  Words *source = find(source_token), *destination = find(destination_token);
  if (!source || !destination || source_offset + bytes > source->size() * 4 ||
      destination_offset + bytes > destination->size() * 4)
    return CL_INVALID_VALUE;
  if (source_offset % 4 == 0 && destination_offset % 4 == 0 && bytes % 4 == 0) {
    state().executor.copy(source_token, destination_token, source_offset / 4,
                          destination_offset / 4, bytes / 4);
    return 1;
  }
  readable(source_token);
  writable(destination_token, false);
  std::memmove(
      reinterpret_cast<unsigned char *>(destination->data()) +
          destination_offset,
      reinterpret_cast<unsigned char *>(source->data()) + source_offset, bytes);
  return 1;
}

cl_int __vrc_opencl_buffer_fill(cl_uint physical_token, size_t offset,
                                size_t bytes, const void *pattern,
                                size_t pattern_bytes) {
  Words *buffer = find(physical_token);
  if (!buffer || (offset & 3u) || (bytes & 3u) || (pattern_bytes & 3u) ||
      !pattern_bytes || offset + bytes > buffer->size() * 4)
    return CL_INVALID_VALUE;
  writable(physical_token, offset == 0 && bytes == buffer->size() * 4);
  const auto *words = static_cast<const uint32_t *>(pattern);
  for (size_t word = 0; word < bytes / 4; ++word)
    (*buffer)[offset / 4 + word] = words[word % (pattern_bytes / 4)];
  return CL_SUCCESS;
}

cl_int __vrc_opencl_dispatch_udonaten_normal(cl_uint previous_token,
                                             cl_uint output_token, cl_int numel,
                                             cl_int threads, cl_int seed_lo,
                                             cl_int seed_hi, cl_int offset_lo,
                                             cl_int offset_hi, cl_float mean,
                                             cl_float std) {
  Words *previous = readable(previous_token),
        *output = writable(output_token, false);
  if (!previous || !output || numel < 1 ||
      static_cast<size_t>(numel) > previous->size() ||
      static_cast<size_t>(numel) > output->size())
    return CL_INVALID_VALUE;
  ++state().executor.dispatches;
  for (udonaten_normal_cpu_gid = 0;
       udonaten_normal_cpu_gid < static_cast<size_t>(numel);
       ++udonaten_normal_cpu_gid)
    udonaten_normal(reinterpret_cast<const float *>(previous->data()),
                    reinterpret_cast<float *>(output->data()), numel, threads,
                    seed_lo, seed_hi, offset_lo, offset_hi, mean, std);
  return 1;
}

cl_int __vrc_opencl_await(cl_int event) { return CL_SUCCESS; }
cl_int __vrc_opencl_flush(void) { return CL_SUCCESS; }

// Library kernels without a CPU build here.
cl_int __vrc_opencl_dispatch_udonblas_sgemm(cl_uint input_token,
                                            cl_uint output_token, cl_int m,
                                            cl_int n, cl_int k, cl_int transa,
                                            cl_int transb, cl_int lda,
                                            cl_int ldb, cl_int ldc,
                                            cl_float alpha, cl_float beta) {
  return unsupported("udonblas_sgemm");
}
cl_int __vrc_opencl_dispatch_udonblas_arena_sgemm(
    cl_uint a_token, cl_uint b_token, cl_uint output_token, cl_int m, cl_int n,
    cl_int k, cl_int transa, cl_int transb, cl_float alpha) {
  return unsupported("udonblas_arena_sgemm");
}
cl_int __vrc_opencl_dispatch_udonblas_arena_sgemm_strided_batched(
    cl_uint a_token, cl_uint b_token, cl_uint output_token, cl_int m, cl_int n,
    cl_int k, cl_int stride_a, cl_int stride_b, cl_int stride_c,
    cl_int batch_count, cl_int transa, cl_int transb, cl_float alpha) {
  return unsupported("udonblas_arena_sgemm_strided_batched");
}
cl_int __vrc_opencl_dispatch_udonblas_sgemv(cl_uint input_token,
                                            cl_uint output_token, cl_int trans,
                                            cl_int m, cl_int n, cl_int lda,
                                            cl_int incx, cl_int incy,
                                            cl_float alpha, cl_float beta) {
  return unsupported("udonblas_sgemv");
}
cl_int __vrc_opencl_dispatch_udondnn_large_convolution(
    cl_uint input_token, cl_uint filter_token, cl_uint previous_token,
    cl_uint output_token, cl_int output_words, cl_int input_ch, cl_int input_w,
    cl_int output_ch, cl_int output_w, cl_int filter_hw, cl_int pad_hw,
    cl_int stride_hw, cl_int dilation_hw, cl_int mode, cl_float alpha,
    cl_float beta) {
  return unsupported("udondnn_large_convolution");
}
cl_int __vrc_opencl_dispatch_udondnn_large_activation(
    cl_uint input_token, cl_uint previous_token, cl_uint output_token,
    cl_int words, cl_int mode, cl_int nan_propagation, cl_float coefficient,
    cl_float alpha, cl_float beta) {
  return unsupported("udondnn_large_activation");
}
cl_int __vrc_opencl_dispatch_udondnn_large_pooling(
    cl_uint input_token, cl_uint previous_token, cl_uint output_token,
    cl_int output_words, cl_int input_c, cl_int input_h, cl_int input_w,
    cl_int output_h, cl_int output_w, cl_int window_shape, cl_int pad_shape,
    cl_int stride_shape, cl_int options, cl_float alpha, cl_float beta) {
  return unsupported("udondnn_large_pooling");
}
cl_int __vrc_opencl_dispatch_udondnn_large_op_tensor(
    cl_uint a_token, cl_uint b_token, cl_uint previous_token,
    cl_uint output_token, cl_int output_words, cl_int a_nc, cl_int a_hw,
    cl_int b_nc, cl_int b_hw, cl_int output_nc, cl_int output_hw,
    cl_int options, cl_float alpha_a, cl_float alpha_b, cl_float beta) {
  return unsupported("udondnn_large_op_tensor");
}
cl_int __vrc_opencl_dispatch_udonaten_embedding(
    cl_uint input_token, cl_uint output_token, cl_int outer, cl_int rows,
    cl_float rows_float, cl_int inner, cl_int indices_words,
    cl_int output_words) {
  return unsupported("udonaten_embedding");
}
cl_int __vrc_opencl_dispatch_udonaten_arena_rms_norm_reduce(
    cl_uint input_token, cl_uint partials_token, cl_int words,
    cl_int normalized_words) {
  return unsupported("udonaten_arena_rms_norm_reduce");
}
cl_int __vrc_opencl_dispatch_udonaten_arena_rms_norm_finalize(
    cl_uint input_token, cl_uint partials_token, cl_uint weight_token,
    cl_uint output_token, cl_int words, cl_int normalized_words,
    cl_float epsilon, cl_int has_weight) {
  return unsupported("udonaten_arena_rms_norm_finalize");
}
cl_int __vrc_opencl_dispatch_udonaten_argmax_reduce(cl_uint input_token,
                                                    cl_uint partials_token,
                                                    cl_int input_word_offset,
                                                    cl_int words) {
  return unsupported("udonaten_argmax_reduce");
}
cl_int __vrc_opencl_dispatch_udonaten_argmax_finalize(
    cl_uint input_token, cl_uint partials_token, cl_uint result_token,
    cl_int input_word_offset, cl_int words, cl_int reject_nonfinite) {
  return unsupported("udonaten_argmax_finalize");
}
cl_int __vrc_opencl_dispatch_udondnn_arena_softmax(
    cl_uint input_token, cl_uint output_token, cl_int input_n, cl_int input_c,
    cl_int input_h, cl_int input_w, cl_int algorithm, cl_int mode) {
  return unsupported("udondnn_arena_softmax");
}
cl_int __vrc_opencl_dispatch_udononnx_matmul_nbits(cl_uint input_token,
                                                   cl_uint output_token,
                                                   cl_int tile_n, cl_int tile_k,
                                                   cl_int accumulate,
                                                   cl_int finalize) {
  return unsupported("udononnx_matmul_nbits");
}
cl_int __vrc_opencl_dispatch_udononnx_matmul_nbits_q4(
    cl_uint activation_token, cl_uint packed_weight_token, cl_uint scales_token,
    cl_uint previous_token, cl_uint output_token, cl_int m, cl_int n, cl_int k,
    cl_int block_count, cl_int splits, cl_int previous_partials) {
  return unsupported("udononnx_matmul_nbits_q4");
}
cl_int __vrc_opencl_dispatch_udononnx_gather_copy(cl_uint input_token,
                                                  cl_uint output_token,
                                                  cl_int words) {
  return unsupported("udononnx_gather_copy");
}
cl_int __vrc_opencl_dispatch_udononnx_unary_f32(cl_uint input_token,
                                                cl_uint output_token,
                                                cl_int operation,
                                                cl_int words) {
  return unsupported("udononnx_unary_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_transpose_f32(
    cl_uint input_token, cl_uint output_token, cl_int words, cl_int rank,
    cl_int shape01, cl_int shape23, cl_int shape4, cl_int permutation) {
  return unsupported("udononnx_transpose_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_slice_f32(
    cl_uint input_token, cl_uint output_token, cl_int words, cl_int rank,
    cl_int input_shape01, cl_int input_shape23, cl_int input_shape4,
    cl_int output_shape01, cl_int output_shape23, cl_int output_shape4,
    cl_int starts01, cl_int starts23, cl_int starts4, cl_int steps01,
    cl_int steps23, cl_int steps4) {
  return unsupported("udononnx_slice_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_expand_f32(
    cl_uint input_token, cl_uint output_token, cl_int words, cl_int input_rank,
    cl_int input_shape01, cl_int input_shape23, cl_int input_shape4,
    cl_int output_rank, cl_int output_shape01, cl_int output_shape23,
    cl_int output_shape4) {
  return unsupported("udononnx_expand_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_concat2_f32(
    cl_uint left_token, cl_uint right_token, cl_uint output_token, cl_int words,
    cl_int inner_words, cl_int left_extent, cl_int right_extent) {
  return unsupported("udononnx_concat2_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_gather_axis0_f32(
    cl_uint data_token, cl_uint indices_token, cl_uint output_token,
    cl_int words, cl_int inner_words, cl_int axis_extent, cl_int index_words) {
  return unsupported("udononnx_gather_axis0_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_cast_i64_f32(cl_uint input_token,
                                                   cl_uint output_token,
                                                   cl_int words) {
  return unsupported("udononnx_cast_i64_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_equal_f32(
    cl_uint left_token, cl_uint right_token, cl_uint output_token, cl_int words,
    cl_int ranks, cl_int left_shape01, cl_int left_shape23,
    cl_int right_shape01, cl_int right_shape23, cl_int output_shape01,
    cl_int output_shape23) {
  return unsupported("udononnx_equal_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_where_f32(
    cl_uint condition_token, cl_uint true_token, cl_uint false_token,
    cl_uint output_token, cl_int words, cl_int ranks, cl_int condition_shape01,
    cl_int condition_shape23, cl_int true_shape01, cl_int true_shape23,
    cl_int false_shape01, cl_int false_shape23, cl_int output_shape01,
    cl_int output_shape23) {
  return unsupported("udononnx_where_f32");
}
cl_int __vrc_opencl_dispatch_udononnx_scatter_nd_f32(
    cl_uint data_token, cl_uint indices_token, cl_uint updates_token,
    cl_uint output_token, cl_int words, cl_int rank, cl_int shape01,
    cl_int shape23, cl_int tuple_rank, cl_int update_count, cl_int slice_words,
    cl_int index_words) {
  return unsupported("udononnx_scatter_nd_f32");
}
} // extern "C"
