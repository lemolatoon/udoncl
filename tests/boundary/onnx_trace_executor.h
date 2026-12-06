// The Device work of an ONNX Host trace (onnx_host_interpreter.py): its
// synthesized kernels draw on the native fragment renderer from the HLSL
// udonclc emits for them, and so do the library kernels the trace declares
// (library lines: the HLSL a Unity build gets for them) where the buffers
// are resident on a hardware adapter (on any device with
// UDONCL_NATIVE_LIBRARY_GPU=1). Any other library kernel, and every one on
// WARP or with UDONCL_NATIVE_LIBRARY_GPU=0, runs its OpenCL C source
// compiled for the CPU, one call per output word, exactly as the Device
// kernel indexes its buffers. onnx_host_trace.cpp documents the commands.
//
// The CPU builds of the library kernels are defined here: include this
// header in one translation unit of a program.
#pragma once

#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

size_t udononnx_reindex_cpu_gid;
size_t udonblas_arena_sgemm_cpu_gid_x;
size_t udonblas_arena_sgemm_cpu_gid_y;
size_t udondnn_large_pointwise_cpu_gid_x;
size_t udondnn_large_pointwise_cpu_gid_y;
size_t udondnn_large_convolution_cpu_gid_x;
size_t udondnn_large_convolution_cpu_gid_y;
size_t udononnx_unary_cpu_gid;
size_t udononnx_matmul_nbits_cpu_gid;
size_t udondnn_arena_softmax_cpu_gid_x;
size_t udondnn_arena_softmax_cpu_gid_y;
size_t udonaten_arena_rms_cpu_gid_x;
size_t udonaten_arena_rms_cpu_gid_y;

#include "../../libraries/udonblas/device/arena_sgemm.cl"
#include "../../libraries/udononnxoperators/device/reindex.cl"
#include "../../libraries/udononnxoperators/device/unary.cl"
#include "../../libraries/udononnxoperators/device/matmul_nbits.cl"
// It maps sqrt to sqrtf for the CPU build.
#include "../../libraries/udonaten/device/arena_rms_norm.cl"
// They map exp (and log) to expf for the CPU build.
#include "../../libraries/udondnn/device/arena_softmax.cl"
#include "../../libraries/udondnn/device/large_pointwise.cl"
#include "../../libraries/udondnn/device/large_convolution.cl"

namespace onnx_trace {
inline std::vector<std::string> split(const std::string &line) {
  std::istringstream stream(line);
  std::vector<std::string> words;
  for (std::string word; stream >> word;)
    words.push_back(word);
  return words;
}

inline uint32_t hex(const std::string &text) {
  return static_cast<uint32_t>(std::stoul(text, nullptr, 16));
}

constexpr uint32_t surfaceWidth = 8192;

struct Fused {
  std::string name, hlsl;
  uint32_t id, words, width, height, inputs, scalars;
  /// Rows of the input textures (0: height).
  uint32_t inputHeight = 0;
  /// Words per texel (4: the rgba32_float texel format).
  uint32_t texelWords = 1;
  /// A compact draw may have a different pitch for each input.
  std::vector<uint32_t> inputWidths;
};

/// A library kernel drawn from the HLSL a Unity build gets for it: which
/// dispatch arguments are its input textures (in texture slot order), its
/// target and the words of its scalar payload (-1: a word no argument
/// fills).
struct Library {
  std::string name, hlsl;
  uint32_t id, words, width, height, texelWords, longest, output;
  std::vector<uint32_t> inputs;
  std::vector<int> payload;
};

/// Whether the library kernels draw on a resident device: by default only
/// on a hardware adapter (`hardware`); on WARP their CPU builds are faster
/// than their HLSL is to compile and rasterize in software.
/// UDONCL_NATIVE_LIBRARY_GPU=1 draws them on any device, =0 on none.
inline bool libraryOnGpu(bool hardware) {
  const char *setting = std::getenv("UDONCL_NATIVE_LIBRARY_GPU");
  return setting ? std::string(setting) != "0" : hardware;
}

using Words = std::vector<uint32_t>;

inline float asFloat(uint32_t word) {
  float value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

inline int32_t asInt(uint32_t word) { return static_cast<int32_t>(word); }

/// The kernels a trace declares (its fused, library and vertex lines) and
/// the native renderer that draws them.
struct Kernels {
  std::map<std::string, Fused> fused;
  std::map<std::string, Library> library;
  std::string vertex;
  std::optional<native_opencl::Session> session;
  /// The declared library kernels draw (start).
  bool librariesDrawn = false;

  /// Takes a fused, library or vertex line; false for any other command.
  bool declare(const std::vector<std::string> &words) {
    if (words[0] == "vertex") {
      vertex = words[1];
      return true;
    }
    if (words[0] == "library") {
      declareLibrary(words);
      return true;
    }
    if (words[0] != "fused")
      return false;
    Fused kernel{words[1],
                 words[2],
                 static_cast<uint32_t>(1000 + fused.size()),
                 static_cast<uint32_t>(std::stoul(words[3])),
                 static_cast<uint32_t>(std::stoul(words[4])),
                 static_cast<uint32_t>(std::stoul(words[5])),
                 static_cast<uint32_t>(std::stoul(words[6])),
                 static_cast<uint32_t>(std::stoul(words[7]))};
    if (words.size() > 9)
      kernel.texelWords = static_cast<uint32_t>(std::stoul(words[9]));
    if (words.size() > 10) {
      std::istringstream pitches(words[10]);
      for (std::string item; std::getline(pitches, item, ',');)
        kernel.inputWidths.push_back(static_cast<uint32_t>(std::stoul(item)));
    }
    if (words.size() > 8) {
      size_t inputWords = std::stoul(words[8]);
      size_t rows = (inputWords + kernel.width - 1) / kernel.width;
      if (rows > kernel.height)
        kernel.inputHeight = static_cast<uint32_t>(rows);
    }
    fused[kernel.name] = kernel;
    return true;
  }

  /// library <name> <hlsl> <words> <width> <height> <texel words>
  ///   <longest input words> <output> <inputs> <payload>
  /// (comma-separated argument indices; `_` a payload word no argument
  /// fills, `-` an empty list).
  void declareLibrary(const std::vector<std::string> &words) {
    if (words.size() != 11)
      throw std::runtime_error("library line of " +
                               std::to_string(words.size()) + " words");
    auto number = [&](size_t index) {
      return static_cast<uint32_t>(std::stoul(words[index]));
    };
    auto list = [&](size_t index) {
      std::vector<int> values;
      if (words[index] == "-")
        return values;
      std::istringstream stream(words[index]);
      for (std::string item; std::getline(stream, item, ',');)
        values.push_back(item == "_" ? -1 : std::stoi(item));
      return values;
    };
    Library kernel{
        words[1],  words[2],  static_cast<uint32_t>(100000 + library.size()),
        number(3), number(4), number(5),
        number(6), number(7), number(8)};
    for (int input : list(9)) {
      if (input < 0)
        throw std::runtime_error(kernel.name + ": input without argument");
      kernel.inputs.push_back(static_cast<uint32_t>(input));
    }
    kernel.payload = list(10);
    library[kernel.name] = kernel;
  }

  /// Compiles every declared fragment; a rejected shader throws with the
  /// compiler diagnostics. Without synthesized kernels no renderer is made.
  /// With `memory` (Executor::resident), the kernels draw its buffers by
  /// handle.
  /// The library kernels draw where the buffers are resident on a device
  /// (their inputs may be far longer than the surface they write, which
  /// only a resident texture holds as it is) that libraryOnGpu takes.
  void start(native_opencl::ResidentMemory *memory = nullptr) {
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto &[name, kernel] : fused) {
      native_opencl::GatherBinding binding{
          kernel.id,   kernel.words, kernel.scalars, name,
          kernel.hlsl, kernel.width, kernel.height,  kernel.inputs};
      binding.inputHeight = kernel.inputHeight;
      binding.texelWords = kernel.texelWords;
      binding.inputWidths = kernel.inputWidths;
      bindings.push_back(binding);
    }
    librariesDrawn =
        memory && memory->onDevice() && libraryOnGpu(memory->onHardware());
    // A kernel without input textures has no gather binding: its CPU build
    // runs.
    std::erase_if(
        library, [](const auto &entry) { return entry.second.inputs.empty(); });
    for (const auto &[name, kernel] : library) {
      if (!librariesDrawn)
        break;
      native_opencl::GatherBinding binding{
          kernel.id,
          kernel.words,
          static_cast<uint32_t>(kernel.payload.size()),
          name,
          kernel.hlsl,
          kernel.width,
          kernel.height,
          static_cast<uint32_t>(kernel.inputs.size())};
      binding.texelWords = kernel.texelWords;
      size_t rows = (size_t(kernel.longest) + kernel.width - 1) / kernel.width;
      if (rows > kernel.height)
        binding.inputHeight = static_cast<uint32_t>(rows);
      bindings.push_back(binding);
    }
    if (!bindings.empty())
      session.emplace("", bindings, vertex, memory);
  }

  std::string deviceName() const {
    return session ? session->deviceName() : "none";
  }
};

/// Resident Device memory unless UDONCL_NATIVE_RESIDENT is 0.
inline std::unique_ptr<native_opencl::ResidentMemory> residentMemory() {
  const char *setting = std::getenv("UDONCL_NATIVE_RESIDENT");
  if (setting && std::string(setting) == "0")
    return nullptr;
  return std::make_unique<native_opencl::ResidentMemory>();
}

class Executor {
public:
  std::map<uint32_t, Words> buffers;
  uint32_t minimumWords = 16384;
  /// The buffers stay on the GPU between the draws of the synthesized
  /// kernels: a draw reads its inputs' textures and writes its output's,
  /// and the words move between memory and the GPU only where the Host
  /// touches them (read and write below: the Host commands, the library
  /// kernels run as CPU builds, copies to and from memory). With
  /// UDONCL_NATIVE_RESIDENT=0 every draw uploads its inputs and reads its
  /// output back instead.
  std::unique_ptr<native_opencl::ResidentMemory> resident = residentMemory();

  Words &buffer(uint32_t handle) {
    auto found = buffers.find(handle);
    if (found == buffers.end())
      throw std::runtime_error("unknown buffer " + std::to_string(handle));
    return found->second;
  }
  /// The buffer's words for the Host to read: current in memory.
  Words &read(uint32_t handle) {
    Words &words = buffer(handle);
    if (resident)
      resident->hostRead(handle);
    return words;
  }
  /// The buffer's words for the Host to write (`whole`: every word of it).
  Words &write(uint32_t handle, bool whole) {
    Words &words = buffer(handle);
    if (resident)
      resident->hostWrite(handle, whole);
    return words;
  }
  /// A new buffer of at least `words` words, zero.
  Words &create(uint32_t handle, size_t words) {
    if (resident)
      resident->forget(handle);
    // The library kernels mask their addresses to a power of two of at
    // least 16384 words.
    Words &created = buffers[handle] =
        Words(std::max<size_t>(words, minimumWords), 0u);
    if (resident) {
      auto fill = fillWords.find(handle);
      resident->track(handle, created.data(), created.size(),
                      fill == fillWords.end() ? 0u : fill->second);
    }
    return created;
  }
  void release(uint32_t handle) {
    if (resident)
      resident->forget(handle);
    buffers.erase(handle);
    fillWords.erase(handle);
  }
  /// Copies words between buffers; the ranges of one buffer must not
  /// overlap.
  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words) {
    if (resident) {
      buffer(source);
      buffer(destination);
      resident->copy(source, destination, sourceWord, destinationWord, words);
      return;
    }
    Words &from = buffer(source), &to = buffer(destination);
    for (size_t word = 0; word < words; ++word)
      to.at(destinationWord + word) = from.at(sourceWord + word);
  }
  float *floats(uint32_t handle) {
    return reinterpret_cast<float *>(read(handle).data());
  }
  const unsigned *unsignedWords(uint32_t handle) {
    return reinterpret_cast<const unsigned *>(read(handle).data());
  }

  /// Runs `body` once per word of the output buffer, as the Device kernel
  /// runs once per fragment of its surface.
  template <typename Body>
  void forEachWord(uint32_t output, size_t &gid, Body body) {
    size_t words = write(output, false).size();
    for (gid = 0; gid < words; ++gid)
      body();
  }
  template <typename Body>
  void forEachWord2D(uint32_t output, size_t &x, size_t &y, Body body) {
    size_t words = write(output, false).size();
    for (size_t gid = 0; gid < words; ++gid) {
      x = gid % surfaceWidth;
      y = gid / surfaceWidth;
      body();
    }
  }

  void library(const std::string &name, const std::vector<uint32_t> &a) {
    auto expect = [&](size_t count) {
      if (a.size() != count)
        throw std::runtime_error(name + ": " + std::to_string(a.size()) +
                                 " arguments");
    };
    if (name == "udonblas_arena_sgemm") {
      expect(9);
      forEachWord2D(a[2], udonblas_arena_sgemm_cpu_gid_x,
                    udonblas_arena_sgemm_cpu_gid_y, [&] {
                      udonblas_arena_sgemm(
                          floats(a[0]), floats(a[1]), floats(a[2]), asInt(a[3]),
                          asInt(a[4]), asInt(a[5]), asInt(a[6]), asInt(a[7]),
                          asFloat(a[8]));
                    });
    } else if (name == "udonblas_arena_sgemm_strided_batched" ||
               name == "udonblas_arena_sgemm_strided_batched_large" ||
               name == "udonblas_arena_sgemm_strided_batched_wide" ||
               name == "udonblas_arena_sgemm_strided_batched_deep") {
      expect(13);
      auto kernel = name == "udonblas_arena_sgemm_strided_batched"
                        ? udonblas_arena_sgemm_strided_batched
                    : name == "udonblas_arena_sgemm_strided_batched_large"
                        ? udonblas_arena_sgemm_strided_batched_large
                    : name == "udonblas_arena_sgemm_strided_batched_wide"
                        ? udonblas_arena_sgemm_strided_batched_wide
                        : udonblas_arena_sgemm_strided_batched_deep;
      forEachWord2D(a[2], udonblas_arena_sgemm_cpu_gid_x,
                    udonblas_arena_sgemm_cpu_gid_y, [&] {
                      kernel(floats(a[0]), floats(a[1]), floats(a[2]),
                             asInt(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                             asInt(a[7]), asInt(a[8]), asInt(a[9]),
                             asInt(a[10]), asInt(a[11]), asFloat(a[12]));
                    });
    } else if (name == "udononnx_cast_i64_f32") {
      expect(3);
      forEachWord(a[1], udononnx_reindex_cpu_gid, [&] {
        udononnx_cast_i64_f32(unsignedWords(a[0]), floats(a[1]), asInt(a[2]));
      });
    } else if (name == "udononnx_equal_f32") {
      expect(11);
      forEachWord(a[2], udononnx_reindex_cpu_gid, [&] {
        udononnx_equal_f32(floats(a[0]), floats(a[1]), floats(a[2]),
                           asInt(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                           asInt(a[7]), asInt(a[8]), asInt(a[9]), asInt(a[10]));
      });
    } else if (name == "udononnx_where_f32") {
      expect(14);
      forEachWord(a[3], udononnx_reindex_cpu_gid, [&] {
        udononnx_where_f32(floats(a[0]), floats(a[1]), floats(a[2]),
                           floats(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                           asInt(a[7]), asInt(a[8]), asInt(a[9]), asInt(a[10]),
                           asInt(a[11]), asInt(a[12]), asInt(a[13]));
      });
    } else if (name == "udononnx_concat2_f32") {
      expect(7);
      forEachWord(a[2], udononnx_reindex_cpu_gid, [&] {
        udononnx_concat2_f32(floats(a[0]), floats(a[1]), floats(a[2]),
                             asInt(a[3]), asInt(a[4]), asInt(a[5]),
                             asInt(a[6]));
      });
    } else if (name == "udondnn_large_activation") {
      expect(9);
      forEachWord2D(a[2], udondnn_large_pointwise_cpu_gid_x,
                    udondnn_large_pointwise_cpu_gid_y, [&] {
                      udondnn_large_activation_forward(
                          floats(a[0]), floats(a[1]), floats(a[2]), asInt(a[3]),
                          asInt(a[4]), asInt(a[5]), asFloat(a[6]),
                          asFloat(a[7]), asFloat(a[8]));
                    });
    } else if (name == "udondnn_large_convolution") {
      expect(16);
      forEachWord2D(a[3], udondnn_large_convolution_cpu_gid_x,
                    udondnn_large_convolution_cpu_gid_y, [&] {
                      udondnn_large_convolution_forward(
                          floats(a[0]), floats(a[1]), floats(a[2]),
                          floats(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                          asInt(a[7]), asInt(a[8]), asInt(a[9]), asInt(a[10]),
                          asInt(a[11]), asInt(a[12]), asInt(a[13]),
                          asFloat(a[14]), asFloat(a[15]));
                    });
    } else if (name == "udondnn_large_op_tensor") {
      expect(15);
      forEachWord2D(a[3], udondnn_large_pointwise_cpu_gid_x,
                    udondnn_large_pointwise_cpu_gid_y, [&] {
                      udondnn_large_op_tensor(
                          floats(a[0]), floats(a[1]), floats(a[2]),
                          floats(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                          asInt(a[7]), asInt(a[8]), asInt(a[9]), asInt(a[10]),
                          asInt(a[11]), asFloat(a[12]), asFloat(a[13]),
                          asFloat(a[14]));
                    });
    } else if (name == "udononnx_slice_f32") {
      expect(16);
      forEachWord(a[1], udononnx_reindex_cpu_gid, [&] {
        udononnx_slice_f32(floats(a[0]), floats(a[1]), asInt(a[2]), asInt(a[3]),
                           asInt(a[4]), asInt(a[5]), asInt(a[6]), asInt(a[7]),
                           asInt(a[8]), asInt(a[9]), asInt(a[10]), asInt(a[11]),
                           asInt(a[12]), asInt(a[13]), asInt(a[14]),
                           asInt(a[15]));
      });
    } else if (name == "udononnx_transpose_f32") {
      expect(8);
      forEachWord(a[1], udononnx_reindex_cpu_gid, [&] {
        udononnx_transpose_f32(floats(a[0]), floats(a[1]), asInt(a[2]),
                               asInt(a[3]), asInt(a[4]), asInt(a[5]),
                               asInt(a[6]), asInt(a[7]));
      });
    } else if (name == "udononnx_expand_f32") {
      expect(11);
      forEachWord(a[1], udononnx_reindex_cpu_gid, [&] {
        udononnx_expand_f32(floats(a[0]), floats(a[1]), asInt(a[2]),
                            asInt(a[3]), asInt(a[4]), asInt(a[5]), asInt(a[6]),
                            asInt(a[7]), asInt(a[8]), asInt(a[9]),
                            asInt(a[10]));
      });
    } else if (name == "udononnx_gather_block_quantized_q4") {
      expect(8);
      forEachWord(a[4], udononnx_reindex_cpu_gid, [&] {
        udononnx_gather_block_quantized_q4(
            unsignedWords(a[0]), unsignedWords(a[1]), floats(a[2]),
            unsignedWords(a[3]), floats(a[4]), asInt(a[5]), asInt(a[6]),
            asInt(a[7]));
      });
    } else if (name == "udononnx_gather_axis0_f32") {
      expect(7);
      forEachWord(a[2], udononnx_reindex_cpu_gid, [&] {
        udononnx_gather_axis0_f32(floats(a[0]), unsignedWords(a[1]),
                                  floats(a[2]), asInt(a[3]), asInt(a[4]),
                                  asInt(a[5]), asInt(a[6]));
      });
    } else if (name == "udononnx_matmul_nbits_q4") {
      expect(11);
      forEachWord(a[4], udononnx_matmul_nbits_cpu_gid, [&] {
        udononnx_matmul_nbits_q4(floats(a[0]), unsignedWords(a[1]),
                                 floats(a[2]), floats(a[3]), floats(a[4]),
                                 asInt(a[5]), asInt(a[6]), asInt(a[7]),
                                 asInt(a[8]), asInt(a[9]), asInt(a[10]));
      });
    } else if (name == "udononnx_matmul_nbits_q4_zero_points") {
      expect(12);
      forEachWord(a[5], udononnx_matmul_nbits_cpu_gid, [&] {
        udononnx_matmul_nbits_q4_zero_points(
            floats(a[0]), unsignedWords(a[1]), floats(a[2]),
            unsignedWords(a[3]), floats(a[4]), floats(a[5]), asInt(a[6]),
            asInt(a[7]), asInt(a[8]), asInt(a[9]), asInt(a[10]), asInt(a[11]));
      });
    } else if (name == "udonaten_arena_rms_norm_reduce") {
      expect(4);
      forEachWord2D(a[1], udonaten_arena_rms_cpu_gid_x,
                    udonaten_arena_rms_cpu_gid_y, [&] {
                      udonaten_arena_rms_norm_reduce(floats(a[0]), floats(a[1]),
                                                     asInt(a[2]), asInt(a[3]));
                    });
    } else if (name == "udonaten_arena_rms_norm_finalize") {
      expect(8);
      forEachWord2D(a[3], udonaten_arena_rms_cpu_gid_x,
                    udonaten_arena_rms_cpu_gid_y, [&] {
                      udonaten_arena_rms_norm_finalize(
                          floats(a[0]), floats(a[1]), floats(a[2]),
                          floats(a[3]), asInt(a[4]), asInt(a[5]), asFloat(a[6]),
                          asInt(a[7]));
                    });
    } else if (name == "udondnn_arena_softmax") {
      expect(8);
      forEachWord2D(a[1], udondnn_arena_softmax_cpu_gid_x,
                    udondnn_arena_softmax_cpu_gid_y, [&] {
                      udondnn_arena_softmax_forward(
                          floats(a[0]), floats(a[1]), asInt(a[2]), asInt(a[3]),
                          asInt(a[4]), asInt(a[5]), asInt(a[6]), asInt(a[7]));
                    });
    } else if (name == "udononnx_unary_f32") {
      expect(4);
      forEachWord(a[1], udononnx_unary_cpu_gid, [&] {
        udononnx_unary_f32(floats(a[0]), floats(a[1]), asInt(a[2]),
                           asInt(a[3]));
      });
    } else {
      throw std::runtime_error("no CPU build of library kernel " + name);
    }
  }

  /// The word every buffer was last filled with: a buffer smaller than the
  /// surface of a synthesized kernel that reads it is padded with it for
  /// the draw, as if it had been allocated at that surface.
  std::map<uint32_t, uint32_t> fillWords;
  unsigned dispatches = 0, draws = 0, libraryDraws = 0;
  /// Seconds the CPU builds of the library kernels took.
  double cpuLibrarySeconds = 0;

  /// Draws the declared library kernel `kernel` with the arguments of its
  /// dispatch.
  void drawLibrary(const Library &kernel,
                   const std::vector<uint32_t> &arguments,
                   native_opencl::Session &session) {
    auto argument = [&](size_t index) {
      if (index >= arguments.size())
        throw std::runtime_error(kernel.name + ": " +
                                 std::to_string(arguments.size()) +
                                 " arguments");
      return arguments[index];
    };
    std::vector<uint32_t> inputs;
    for (uint32_t index : kernel.inputs)
      inputs.push_back(argument(index));
    uint32_t output = argument(kernel.output);
    for (uint32_t handle : inputs)
      buffer(handle);
    buffer(output);
    std::vector<uint32_t> payload;
    for (int index : kernel.payload)
      payload.push_back(index < 0 ? 0u : argument(size_t(index)));
    session.drawResident(
        kernel.id, inputs.data(), inputs.size(), output,
        reinterpret_cast<const unsigned char *>(payload.data()),
        payload.size() * 4);
    ++draws;
    ++libraryDraws;
  }

  /// Runs one trace command other than fused and vertex.
  void execute(const std::vector<std::string> &command, Kernels &kernels) {
    const std::string &verb = command[0];
    if (verb == "buffer") {
      create(hex(command[1]), std::stoul(command[2]));
    } else if (verb == "words") {
      size_t count = std::stoul(command[2]);
      Words &buffer =
          write(hex(command[1]), count >= this->buffer(hex(command[1])).size());
      for (size_t index = 0; index < count; ++index)
        buffer.at(index) = hex(command[3 + index]);
    } else if (verb == "load") {
      size_t bytes = std::stoul(command[2]);
      Words &buffer = write(hex(command[1]),
                            bytes >= this->buffer(hex(command[1])).size() * 4);
      std::ifstream payload(command[3], std::ios::binary);
      if (!payload || bytes > buffer.size() * 4)
        throw std::runtime_error("cannot load " + command[3]);
      payload.read(reinterpret_cast<char *>(buffer.data()),
                   static_cast<std::streamsize>(bytes));
      if (payload.gcount() != static_cast<std::streamsize>(bytes))
        throw std::runtime_error("short payload " + command[3]);
    } else if (verb == "fill") {
      Words &buffer = write(hex(command[1]), true);
      std::fill(buffer.begin(), buffer.end(), hex(command[2]));
      fillWords[hex(command[1])] = hex(command[2]);
      if (resident)
        resident->setPadWord(hex(command[1]), hex(command[2]));
    } else if (verb == "dispatch") {
      std::vector<uint32_t> arguments;
      size_t count = std::stoul(command[2]);
      for (size_t index = 0; index < count; ++index)
        arguments.push_back(hex(command[3 + index]));
      ++dispatches;
      auto found = kernels.fused.find(command[1]);
      if (found == kernels.fused.end()) {
        auto declared = kernels.library.find(command[1]);
        if (kernels.librariesDrawn && declared != kernels.library.end()) {
          drawLibrary(declared->second, arguments, *kernels.session);
          return;
        }
        auto started = std::chrono::steady_clock::now();
        library(command[1], arguments);
        cpuLibrarySeconds += std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        return;
      }
      const Fused &kernel = found->second;
      if (arguments.size() != kernel.inputs + 1 + kernel.scalars)
        throw std::runtime_error(kernel.name + ": wrong argument count");
      if (resident) {
        // Inputs, then the output, by handle; the scalars follow.
        for (uint32_t index = 0; index <= kernel.inputs; ++index)
          buffer(arguments[index]);
        kernels.session->drawResident(kernel.id, arguments.data(),
                                      kernel.inputs, arguments[kernel.inputs],
                                      reinterpret_cast<const unsigned char *>(
                                          arguments.data() + kernel.inputs + 1),
                                      kernel.scalars * 4);
        ++draws;
        return;
      }
      // The renderer binds every input as a whole draw surface.
      std::vector<Words> paddedCopies;
      paddedCopies.reserve(kernel.inputs + 1);
      auto surface = [&](uint32_t handle, size_t words) {
        Words &buffer = this->buffer(handle);
        if (buffer.size() >= words)
          return reinterpret_cast<const unsigned char *>(buffer.data());
        paddedCopies.push_back(buffer);
        paddedCopies.back().resize(words, fillWords[handle]);
        return reinterpret_cast<const unsigned char *>(
            paddedCopies.back().data());
      };
      size_t inputWords = kernel.inputHeight
                              ? size_t(kernel.width) * kernel.inputHeight
                              : kernel.words;
      std::vector<const unsigned char *> inputs;
      for (uint32_t index = 0; index < kernel.inputs; ++index)
        inputs.push_back(surface(arguments[index], inputWords));
      Words &output = this->buffer(arguments[kernel.inputs]);
      const unsigned char *target =
          surface(arguments[kernel.inputs], kernel.words);
      std::vector<uint32_t> scalars(arguments.begin() + kernel.inputs + 1,
                                    arguments.end());
      Words result(kernel.words);
      // The draw starts from the target's words, which a partial-output
      // kernel keeps where it writes nothing.
      if (!kernels.session->drawGather(
              kernel.id, inputs.data(), inputs.size(), kernel.words * 4,
              reinterpret_cast<const unsigned char *>(scalars.data()),
              scalars.size() * 4,
              reinterpret_cast<unsigned char *>(result.data()), target))
        throw std::runtime_error("draw failed for " + kernel.name);
      ++draws;
      std::copy(result.begin(),
                result.begin() + std::min(result.size(), output.size()),
                output.begin());
    } else if (verb == "copy") {
      size_t sourceByte = std::stoul(command[3]),
             destinationByte = std::stoul(command[4]),
             bytes = std::stoul(command[5]);
      if (sourceByte % 4 || destinationByte % 4 || bytes % 4)
        throw std::runtime_error("unaligned copy");
      copy(hex(command[1]), hex(command[2]), sourceByte / 4,
           destinationByte / 4, bytes / 4);
    } else if (verb == "save") {
      Words &buffer = read(hex(command[1]));
      size_t words = std::stoul(command[2]);
      std::ofstream output(command[3], std::ios::binary);
      output.write(reinterpret_cast<const char *>(buffer.data()),
                   static_cast<std::streamsize>(words * 4));
      if (!output)
        throw std::runtime_error("cannot write " + command[3]);
    } else {
      throw std::runtime_error("unknown trace command " + verb);
    }
  }
};

} // namespace onnx_trace
