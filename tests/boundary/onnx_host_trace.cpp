// Executes the Device work an ONNX Host run records
// (tests/boundary/onnx_host_interpreter.py): synthesized kernels draw on the
// native fragment renderer from the HLSL udonclc emits for them, and library
// kernels run their OpenCL C sources compiled for the CPU, one call per
// output word, exactly as the Device kernels index their buffers. The trace
// is a text file of one command per line:
//
//   fused <name> <hlsl> <words> <width> <height> <inputs> <scalars>
//         [<input words>]                  (the longest input, default words)
//   vertex <hlsl>
//   buffer <handle> <words>
//   words <handle> <count> <word>...         (hexadecimal words)
//   fill <handle> <word>
//   load <handle> <bytes> <path>             (a static tensor payload)
//   dispatch <kernel> <count> <argument>...  (hexadecimal 32-bit words)
//   copy <source> <destination> <source-byte> <destination-byte> <bytes>
//   save <handle> <words> <path>
//
// Buffer handles and scalars of a dispatch are in kernel argument order;
// a synthesized kernel takes its inputs, then its result, then its scalars.
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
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

namespace {
constexpr uint32_t surfaceWidth = 8192;

struct Fused {
  std::string name, hlsl;
  uint32_t id, words, width, height, inputs, scalars;
  /// Rows of the input textures (0: height).
  uint32_t inputHeight = 0;
};

using Words = std::vector<uint32_t>;

float asFloat(uint32_t word) {
  float value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

int32_t asInt(uint32_t word) { return static_cast<int32_t>(word); }

class Executor {
public:
  std::map<uint32_t, Words> buffers;
  uint32_t minimumWords = 16384;

  Words &buffer(uint32_t handle) {
    auto found = buffers.find(handle);
    if (found == buffers.end())
      throw std::runtime_error("unknown buffer " + std::to_string(handle));
    return found->second;
  }
  float *floats(uint32_t handle) {
    return reinterpret_cast<float *>(buffer(handle).data());
  }
  const unsigned *unsignedWords(uint32_t handle) {
    return reinterpret_cast<const unsigned *>(buffer(handle).data());
  }

  /// Runs `body` once per word of the output buffer, as the Device kernel
  /// runs once per fragment of its surface.
  template <typename Body>
  void forEachWord(uint32_t output, size_t &gid, Body body) {
    size_t words = buffer(output).size();
    for (gid = 0; gid < words; ++gid)
      body();
  }
  template <typename Body>
  void forEachWord2D(uint32_t output, size_t &x, size_t &y, Body body) {
    size_t words = buffer(output).size();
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
};

std::vector<std::string> split(const std::string &line) {
  std::istringstream stream(line);
  std::vector<std::string> words;
  for (std::string word; stream >> word;)
    words.push_back(word);
  return words;
}

uint32_t hex(const std::string &text) {
  return static_cast<uint32_t>(std::stoul(text, nullptr, 16));
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: onnx-host-trace <trace>\n";
    return 2;
  }
  try {
    std::ifstream input(argv[1]);
    if (!input)
      throw std::runtime_error(std::string("cannot read ") + argv[1]);
    std::vector<std::vector<std::string>> commands;
    std::map<std::string, Fused> fused;
    std::string vertex;
    for (std::string line; std::getline(input, line);) {
      auto words = split(line);
      if (words.empty())
        continue;
      if (words[0] == "fused") {
        Fused kernel{words[1],
                     words[2],
                     static_cast<uint32_t>(1000 + fused.size()),
                     static_cast<uint32_t>(std::stoul(words[3])),
                     static_cast<uint32_t>(std::stoul(words[4])),
                     static_cast<uint32_t>(std::stoul(words[5])),
                     static_cast<uint32_t>(std::stoul(words[6])),
                     static_cast<uint32_t>(std::stoul(words[7]))};
        if (words.size() > 8) {
          size_t inputWords = std::stoul(words[8]);
          size_t rows = (inputWords + kernel.width - 1) / kernel.width;
          if (rows > kernel.height)
            kernel.inputHeight = static_cast<uint32_t>(rows);
        }
        fused[kernel.name] = kernel;
      } else if (words[0] == "vertex") {
        vertex = words[1];
      } else {
        commands.push_back(words);
      }
    }
    std::vector<native_opencl::GatherBinding> bindings;
    for (const auto &[name, kernel] : fused) {
      native_opencl::GatherBinding binding{
          kernel.id,   kernel.words, kernel.scalars, name,
          kernel.hlsl, kernel.width, kernel.height,  kernel.inputs};
      binding.inputHeight = kernel.inputHeight;
      bindings.push_back(binding);
    }
    // Constructing the session compiles every fragment; a rejected shader
    // throws with the compiler diagnostics. A trace without synthesized
    // kernels needs no renderer.
    std::optional<native_opencl::Session> session;
    if (!bindings.empty())
      session.emplace("", bindings, vertex);

    Executor executor;
    // The word every buffer was last filled with: a buffer smaller than the
    // surface of a synthesized kernel that reads it is padded with it for
    // the draw, as if it had been allocated at that surface.
    std::map<uint32_t, uint32_t> fillWords;
    unsigned dispatches = 0, draws = 0;
    for (const auto &command : commands) {
      const std::string &verb = command[0];
      if (verb == "buffer") {
        size_t words = std::stoul(command[2]);
        // The library kernels mask their addresses to a power of two of at
        // least 16384 words.
        executor.buffers[hex(command[1])] =
            Words(std::max<size_t>(words, executor.minimumWords), 0u);
      } else if (verb == "words") {
        Words &buffer = executor.buffer(hex(command[1]));
        size_t count = std::stoul(command[2]);
        for (size_t index = 0; index < count; ++index)
          buffer.at(index) = hex(command[3 + index]);
      } else if (verb == "load") {
        Words &buffer = executor.buffer(hex(command[1]));
        size_t bytes = std::stoul(command[2]);
        std::ifstream payload(command[3], std::ios::binary);
        if (!payload || bytes > buffer.size() * 4)
          throw std::runtime_error("cannot load " + command[3]);
        payload.read(reinterpret_cast<char *>(buffer.data()),
                     static_cast<std::streamsize>(bytes));
        if (payload.gcount() != static_cast<std::streamsize>(bytes))
          throw std::runtime_error("short payload " + command[3]);
      } else if (verb == "fill") {
        Words &buffer = executor.buffer(hex(command[1]));
        std::fill(buffer.begin(), buffer.end(), hex(command[2]));
        fillWords[hex(command[1])] = hex(command[2]);
      } else if (verb == "dispatch") {
        std::vector<uint32_t> arguments;
        size_t count = std::stoul(command[2]);
        for (size_t index = 0; index < count; ++index)
          arguments.push_back(hex(command[3 + index]));
        ++dispatches;
        auto found = fused.find(command[1]);
        if (found == fused.end()) {
          executor.library(command[1], arguments);
          continue;
        }
        const Fused &kernel = found->second;
        if (arguments.size() != kernel.inputs + 1 + kernel.scalars)
          throw std::runtime_error(kernel.name + ": wrong argument count");
        // The renderer binds every input as a whole draw surface.
        std::vector<Words> paddedCopies;
        paddedCopies.reserve(kernel.inputs + 1);
        auto surface = [&](uint32_t handle, size_t words) {
          Words &buffer = executor.buffer(handle);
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
        Words &output = executor.buffer(arguments[kernel.inputs]);
        const unsigned char *target =
            surface(arguments[kernel.inputs], kernel.words);
        std::vector<uint32_t> scalars(arguments.begin() + kernel.inputs + 1,
                                      arguments.end());
        Words result(kernel.words);
        // The draw starts from the target's words, which a partial-output
        // kernel keeps where it writes nothing.
        if (!session->drawGather(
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
        Words &source = executor.buffer(hex(command[1]));
        Words &destination = executor.buffer(hex(command[2]));
        size_t sourceByte = std::stoul(command[3]),
               destinationByte = std::stoul(command[4]),
               bytes = std::stoul(command[5]);
        if (sourceByte % 4 || destinationByte % 4 || bytes % 4)
          throw std::runtime_error("unaligned copy");
        for (size_t word = 0; word < bytes / 4; ++word)
          destination.at(destinationByte / 4 + word) =
              source.at(sourceByte / 4 + word);
      } else if (verb == "save") {
        Words &buffer = executor.buffer(hex(command[1]));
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
    std::cout << "dispatches=" << dispatches << " draws=" << draws
              << " device=\"" << (session ? session->deviceName() : "none")
              << "\"\n";
    return 0;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
