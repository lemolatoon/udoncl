// Runs the water MD Device kernels of a Unity library artifact on the native
// fragment renderer (D3D11 WARP on Windows, Lavapipe on Linux).
//
// usage: water-md-runner <vertex shader>
// Commands on stdin, one per line, fields separated by spaces:
//   kernel <name> <id> <fragment> <output words> <inputs> <scalars>
//          <input rows> <texel words>
//       declares a kernel; every texture is 8192 words wide, the target has
//       ceil(words / 8192) rows and every input <input rows>.
//   session                    compiles the declared kernels
//   load <buffer> <file>       reads a buffer from raw little-endian words
//   save <buffer> <file>       writes a buffer
//   run <kernel> <output> <input,...> <scalar words in hex or ->
//       dispatches a kernel; inputs are buffer names separated by commas
// Prints "ok <draws>" at the end.
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t surfaceWidth = 8192;

struct Kernel {
  uint32_t id = 0, words = 0, inputs = 0, scalars = 0, inputRows = 0;
};

std::vector<std::string> fields(const std::string &line, char separator) {
  std::vector<std::string> result;
  std::stringstream stream(line);
  std::string field;
  while (std::getline(stream, field, separator))
    if (!field.empty())
      result.push_back(field);
  return result;
}

uint32_t number(const std::string &text) {
  return static_cast<uint32_t>(std::stoul(text, nullptr, 0));
}

std::vector<uint32_t> readWords(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    throw std::runtime_error("cannot read " + path);
  std::streamsize bytes = file.tellg();
  if (bytes % 4)
    throw std::runtime_error("partial word in " + path);
  std::vector<uint32_t> words(size_t(bytes) / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(words.data()), bytes);
  return words;
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: water-md-runner <vertex shader>\n";
    return 2;
  }
  std::map<std::string, Kernel> kernels;
  std::vector<native_opencl::GatherBinding> bindings;
  std::map<std::string, std::vector<uint32_t>> buffers;
  std::unique_ptr<native_opencl::Session> session;
  std::string line;
  size_t lineNumber = 0;
  try {
    while (std::getline(std::cin, line)) {
      ++lineNumber;
      auto command = fields(line, ' ');
      if (command.empty())
        continue;
      const std::string &verb = command[0];
      if (verb == "kernel" && command.size() == 9 && !session) {
        Kernel kernel{number(command[2]), number(command[4]),
                      number(command[5]), number(command[6]),
                      number(command[7])};
        uint32_t rows = (kernel.words + surfaceWidth - 1) / surfaceWidth;
        native_opencl::GatherBinding binding{
            kernel.id,  kernel.words, kernel.scalars, command[1],
            command[3], surfaceWidth, rows,           kernel.inputs};
        binding.globalWidth =
            kernel.words < surfaceWidth ? kernel.words : surfaceWidth;
        binding.globalHeight = rows;
        binding.texelWords = number(command[8]);
        binding.inputHeight = kernel.inputRows;
        bindings.push_back(binding);
        kernels[command[1]] = kernel;
      } else if (verb == "session" && command.size() == 1 && !session) {
        session =
            std::make_unique<native_opencl::Session>("", bindings, argv[1]);
      } else if (verb == "load" && command.size() == 3) {
        buffers[command[1]] = readWords(command[2]);
      } else if (verb == "save" && command.size() == 3) {
        auto found = buffers.find(command[1]);
        if (found == buffers.end())
          throw std::runtime_error("no buffer " + command[1]);
        std::ofstream file(command[2], std::ios::binary);
        file.write(reinterpret_cast<const char *>(found->second.data()),
                   std::streamsize(found->second.size() * 4));
        if (!file)
          throw std::runtime_error("cannot write " + command[2]);
      } else if (verb == "run" && command.size() == 5 && session) {
        auto found = kernels.find(command[1]);
        if (found == kernels.end())
          throw std::runtime_error("no kernel " + command[1]);
        const Kernel &kernel = found->second;
        auto names = fields(command[3], ',');
        if (names.size() != kernel.inputs)
          throw std::runtime_error("input count of " + command[1]);
        // Every input texture holds `inputRows` rows of 8192 words: the
        // rows the kernel's proven reads reach. A shorter buffer is padded
        // with zero words, a longer one cut to those rows.
        size_t inputWords = size_t(surfaceWidth) * kernel.inputRows;
        std::vector<std::vector<uint32_t>> inputs;
        for (const std::string &name : names) {
          auto buffer = buffers.find(name);
          if (buffer == buffers.end())
            throw std::runtime_error("no buffer " + name);
          inputs.push_back(buffer->second);
          inputs.back().resize(inputWords, 0u);
        }
        std::vector<const unsigned char *> pointers;
        for (const auto &input : inputs)
          pointers.push_back(
              reinterpret_cast<const unsigned char *>(input.data()));
        std::vector<uint32_t> scalars;
        if (command[4] != "-")
          for (const std::string &word : fields(command[4], ','))
            scalars.push_back(number("0x" + word));
        if (scalars.size() != kernel.scalars)
          throw std::runtime_error("scalar count of " + command[1]);
        std::vector<uint32_t> output(kernel.words, 0xdeadbeefu);
        if (!session->drawGather(
                kernel.id, pointers.data(), pointers.size(), kernel.words * 4,
                reinterpret_cast<const unsigned char *>(scalars.data()),
                scalars.size() * 4,
                reinterpret_cast<unsigned char *>(output.data())))
          throw std::runtime_error("draw failed for " + command[1]);
        buffers[command[2]] = std::move(output);
      } else {
        throw std::runtime_error("malformed command");
      }
    }
  } catch (const std::exception &failure) {
    std::cerr << "line " << lineNumber << ": " << line << ": " << failure.what()
              << "\n";
    return 1;
  }
  std::cout << "ok draws=" << (session ? session->drawCount() : 0)
            << " device=\"" << (session ? session->deviceName() : "") << "\"\n";
  return 0;
}
