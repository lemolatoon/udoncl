// Executes the Device work an ONNX Host run records
// (tests/boundary/onnx_host_interpreter.py): synthesized kernels draw on the
// native fragment renderer from the HLSL udonclc emits for them, and so do
// the declared library kernels, from the HLSL a Unity build gets for them,
// where the buffers stay resident on a hardware adapter (on any device with
// UDONCL_NATIVE_LIBRARY_GPU=1). Other library kernels (all of them on WARP
// or with UDONCL_NATIVE_LIBRARY_GPU=0) run their OpenCL C sources compiled
// for the CPU, one call per output word, exactly as the Device kernels index
// their buffers. The trace is a text file of one command per line:
//
//   fused <name> <hlsl> <words> <width> <height> <inputs> <scalars>
//         [<input words> [<texel words>]]  (the longest input, default words;
//                                           1 or 4 words per texel)
//   library <name> <hlsl> <words> <width> <height> <texel words>
//         <longest input words> <output> <inputs> <payload>
//                                          (onnx_trace_executor.h)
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
#include "onnx_trace_executor.h"
#include <iostream>

using namespace onnx_trace;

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
    Kernels kernels;
    for (std::string line; std::getline(input, line);) {
      auto words = split(line);
      if (!words.empty() && !kernels.declare(words))
        commands.push_back(words);
    }
    Executor executor;
    kernels.start(executor.resident.get());
    for (const auto &command : commands)
      executor.execute(command, kernels);
    std::cout << "dispatches=" << executor.dispatches
              << " draws=" << executor.draws << " device=\""
              << kernels.deviceName() << "\"";
    // What moved between memory and the GPU (whole buffers).
    if (executor.resident) {
      auto moved = executor.resident->counters();
      std::cout << " resident=" << executor.resident->onDevice()
                << " uploads=" << moved.uploads
                << " readbacks=" << moved.readbacks
                << " device_copies=" << moved.deviceCopies
                << " relayouts=" << moved.relayouts
                << " peak_resident_bytes=" << moved.peakResidentBytes;
    }
    // Library dispatches drawn, and the time of the others' CPU builds.
    std::cout << " library_draws=" << executor.libraryDraws
              << " cpu_library_seconds=" << executor.cpuLibrarySeconds;
    std::cout << "\n";
    return 0;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
