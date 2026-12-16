// Resident Device memory of the native gather session: the same sequence of
// Host writes, draws, device copies and Host reads runs once through
// drawGather, where every draw uploads its inputs and reads its target back
// (with the padding of onnx-host-trace), and once through ResidentMemory and
// drawResident, where the buffers stay on the GPU between draws. Every Host
// read must see bit-identical words, and the resident run must read back
// only at the Host reads of buffers a draw wrote and upload only buffers the
// Host wrote. A buffer plan past UDONCL_NATIVE_RESIDENT_BYTES must fail with
// an error that names the budget. The compiled shaders go to the
// UDONCL_NATIVE_SHADER_CACHE directory: the second run finds them there,
// and entries that do not hold their source are compiled again.
//
// usage: native-resident-memory <scratch directory>
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t width = 8192, height = 2, surface = width * height;
constexpr uint32_t poison = 0x7FC00001;
enum Kernel : uint32_t { scaleAdd = 1, sum2, partial, shift };
using Words = std::vector<uint32_t>;

const char *prologue = R"(Texture2D<float4> _VRC_Input : register(t0);
Texture2D<float4> _VRC_Input1 : register(t1);
cbuffer Params : register(b13) { float scale; float offset; };
uint load(Texture2D<float4> input, uint index) {
  float4 texel = input.Load(int3(int(index % 8192u), int(index / 8192u), 0));
  uint2 bytes = uint2(texel.yw * 65280.0 + texel.xz * 255.0 + 0.5);
  return bytes.x | (bytes.y << 16u);
}
float4 store(uint bits) {
  return float4(bits & 255u, (bits >> 8u) & 255u, (bits >> 16u) & 255u,
                (bits >> 24u) & 255u) / 255.0;
}
float4 frag(float4 position : SV_POSITION) : SV_Target {
  uint i = uint(position.y) * 8192u + uint(position.x);
)";

std::string shader(const std::filesystem::path &directory, const char *name,
                   const char *body) {
  auto path = directory / (std::string(name) + ".hlsl");
  std::ofstream(path) << prologue << body << "}\n";
  return path.string();
}

std::vector<native_opencl::GatherBinding>
bindings(const std::filesystem::path &directory) {
  auto binding = [](uint32_t id, uint32_t scalars, const char *name,
                    std::string path, uint32_t inputs) {
    return native_opencl::GatherBinding{id,   surface, scalars, name,
                                        path, width,   height,  inputs};
  };
  return {
      binding(scaleAdd, 2, "scale_add",
              shader(directory, "scale_add",
                     "  precise float x = asfloat(load(_VRC_Input, i));\n"
                     "  precise float y = x * scale + offset;\n"
                     "  return store(asuint(y));\n"),
              1),
      binding(sum2, 0, "sum2",
              shader(directory, "sum2",
                     "  precise float a = asfloat(load(_VRC_Input, i));\n"
                     "  precise float b = asfloat(load(_VRC_Input1, i));\n"
                     "  precise float c = a + b;\n"
                     "  return store(asuint(c));\n"),
              2),
      // A partial-output kernel: odd words keep the target's words.
      binding(partial, 0, "partial",
              shader(directory, "partial",
                     "  if (i & 1u) discard;\n"
                     "  return store(load(_VRC_Input, i) + 3u);\n"),
              1),
      // Reads the next word: past the surface it reads a zero texel.
      binding(shift, 0, "shift",
              shader(directory, "shift",
                     "  return store(load(_VRC_Input, i + 1u) ^ 0x5u);\n"),
              1),
  };
}

// The Host buffers and what a run does with them.
class Machine {
public:
  virtual ~Machine() = default;
  std::map<uint32_t, Words> memory;
  std::map<uint32_t, uint32_t> pads;
  virtual void create(uint32_t handle, size_t words, uint32_t pad) = 0;
  // The Host writes `words` at `first`; `fill` writes every word.
  virtual void write(uint32_t handle, size_t first, const Words &words) = 0;
  virtual void fill(uint32_t handle, uint32_t word) = 0;
  virtual void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
                    std::vector<float> scalars) = 0;
  virtual void copy(uint32_t source, uint32_t destination, size_t sourceWord,
                    size_t destinationWord, size_t words) = 0;
  virtual Words read(uint32_t handle) = 0;
};

// Today's path: every draw goes through memory, as onnx-host-trace runs it.
class InMemory final : public Machine {
  native_opencl::Session session;

public:
  explicit InMemory(const std::filesystem::path &directory)
      : session("", bindings(directory), "") {}
  void create(uint32_t handle, size_t words, uint32_t pad) override {
    memory[handle] = Words(words, pad);
    pads[handle] = pad;
  }
  void write(uint32_t handle, size_t first, const Words &words) override {
    std::copy(words.begin(), words.end(), memory.at(handle).begin() + first);
  }
  void fill(uint32_t handle, uint32_t word) override {
    std::fill(memory.at(handle).begin(), memory.at(handle).end(), word);
    pads[handle] = word;
  }
  void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
            std::vector<float> scalars) override {
    std::vector<Words> padded;
    padded.reserve(inputs.size() + 1);
    auto surfaceOf = [&](uint32_t handle) {
      padded.push_back(memory.at(handle));
      padded.back().resize(std::max<size_t>(padded.back().size(), surface),
                           pads[handle]);
      return reinterpret_cast<const unsigned char *>(padded.back().data());
    };
    std::vector<const unsigned char *> bytes;
    for (uint32_t input : inputs)
      bytes.push_back(surfaceOf(input));
    const unsigned char *target = surfaceOf(output);
    Words result(surface);
    if (!session.drawGather(
            id, bytes.data(), bytes.size(), surface * 4,
            reinterpret_cast<const unsigned char *>(scalars.data()),
            scalars.size() * 4,
            reinterpret_cast<unsigned char *>(result.data()), target))
      throw std::runtime_error("in-memory draw failed");
    Words &out = memory.at(output);
    std::copy(result.begin(),
              result.begin() + std::min(result.size(), out.size()),
              out.begin());
  }
  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words) override {
    for (size_t word = 0; word < words; ++word)
      memory.at(destination).at(destinationWord + word) =
          memory.at(source).at(sourceWord + word);
  }
  Words read(uint32_t handle) override { return memory.at(handle); }
};

class Resident final : public Machine {
public:
  native_opencl::ResidentMemory resident;
  native_opencl::Session session;
  explicit Resident(const std::filesystem::path &directory)
      : session("", bindings(directory), "", &resident) {}
  void create(uint32_t handle, size_t words, uint32_t pad) override {
    memory[handle] = Words(words, pad);
    pads[handle] = pad;
    resident.track(handle, memory[handle].data(), words, pad);
  }
  void write(uint32_t handle, size_t first, const Words &words) override {
    resident.hostWrite(handle,
                       first == 0 && words.size() >= memory[handle].size());
    std::copy(words.begin(), words.end(), memory.at(handle).begin() + first);
  }
  void fill(uint32_t handle, uint32_t word) override {
    resident.hostWrite(handle, true);
    std::fill(memory.at(handle).begin(), memory.at(handle).end(), word);
    resident.setPadWord(handle, word);
  }
  void draw(uint32_t id, std::vector<uint32_t> inputs, uint32_t output,
            std::vector<float> scalars) override {
    session.drawResident(
        id, inputs.data(), inputs.size(), output,
        reinterpret_cast<const unsigned char *>(scalars.data()),
        scalars.size() * 4);
  }
  void copy(uint32_t source, uint32_t destination, size_t sourceWord,
            size_t destinationWord, size_t words) override {
    resident.copy(source, destination, sourceWord, destinationWord, words);
  }
  Words read(uint32_t handle) override {
    resident.hostRead(handle);
    return memory.at(handle);
  }
};

uint32_t bits(float value) {
  uint32_t word;
  std::memcpy(&word, &value, 4);
  return word;
}

Words pattern(size_t words, uint32_t seed) {
  Words result(words);
  uint32_t state = seed;
  for (auto &word : result) {
    state = state * 1664525u + 1013904223u;
    // Finite floats of moderate magnitude, with some exact small integers.
    word = bits(float(int32_t(state >> 8) % 4096) / 64.0f);
  }
  return result;
}

enum Buffer : uint32_t { A = 0x10, B, C, D, E, S, T };

// One step of the scenario: its name, then the check of a resident run.
using Check = std::function<void(const native_opencl::ResidentCounters &)>;
struct Recorder {
  std::vector<std::pair<std::string, Words>> reads;
};

void expect(bool condition, const std::string &what) {
  if (!condition)
    throw std::runtime_error("expectation failed: " + what);
}

// Runs the scenario; `checkpoint` sees each named point.
void scenario(Machine &m, Recorder &recorder,
              const std::function<void(const std::string &)> &checkpoint) {
  auto read = [&](uint32_t handle, const std::string &label) {
    recorder.reads.push_back({label, m.read(handle)});
    checkpoint(label);
  };
  for (uint32_t handle : {A, B, C, D, E})
    m.create(handle, surface, 0);
  // Smaller than the surface: draws read their pad word past their words.
  m.create(S, 10000, poison);
  m.create(T, 10000, poison);
  m.write(A, 0, pattern(surface, 1));
  m.write(S, 0, pattern(10000, 2));
  m.write(T, 0, pattern(10000, 3));
  checkpoint("written");
  // A chain whose intermediates the Host never reads.
  m.draw(scaleAdd, {A}, B, {2.0f, 1.0f});
  m.draw(scaleAdd, {B}, C, {0.5f, -3.0f});
  m.draw(sum2, {C, A}, D, {});
  checkpoint("chain");
  read(D, "chain D");
  // A Host write between draws reaches the next draw.
  m.write(A, 5, Words(16, bits(-7.25f)));
  m.draw(sum2, {A, B}, E, {});
  read(E, "host write E");
  // A Host read after a draw sees its output; a second read moves nothing.
  read(B, "read B");
  read(B, "read B again");
  // In place: the draw reads its target's words from before the draw.
  m.draw(shift, {D}, D, {});
  read(D, "in-place D");
  // Partial output keeps the target's odd words.
  m.draw(partial, {A}, C, {});
  read(C, "partial C");
  // Buffers shorter than the surface: pad words in, only their words out.
  m.draw(sum2, {S, T}, T, {});
  m.draw(shift, {S}, E, {});
  read(T, "short T");
  read(E, "short shift E");
  // Copies between rows at different column offsets, from a buffer a draw
  // wrote, then from a buffer the Host wrote.
  m.draw(scaleAdd, {C}, D, {3.0f, 0.5f});
  m.copy(D, E, 8000, 8190, 400);
  m.copy(A, E, 3, 16000, 100);
  m.copy(E, E, 8100, 8400, 200); // Within one buffer, not overlapping.
  read(E, "copied E");
  // A whole Host write (a fill) replaces the GPU copy and the pad word.
  m.fill(S, 0x3F800000);
  m.draw(sum2, {S, A}, C, {});
  read(C, "filled S");

  // A Host operation consumes a draw, writes a new buffer, and the Device
  // consumes that value. Negation changes only the sign bit of these floats.
  m.draw(scaleAdd, {C}, D, {0.5f, 2.0f});
  auto negated = m.read(D);
  for (auto &word : negated)
    word ^= 0x80000000u;
  m.write(E, 0, negated);
  m.draw(sum2, {E, A}, B, {});
  read(B, "host transform");
  read(B, "host transform again");
  checkpoint("end");
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: native-resident-memory <scratch directory>\n";
    return 2;
  }
  try {
    std::filesystem::path directory(argv[1]);
    std::filesystem::remove_all(directory / "shaders");
    std::filesystem::create_directories(directory);
    _putenv_s("UDONCL_NATIVE_SHADER_CACHE",
              (directory / "shaders").string().c_str());
    auto cached = [&] {
      std::vector<std::string> entries;
      if (std::filesystem::exists(directory / "shaders"))
        for (const auto &entry :
             std::filesystem::directory_iterator(directory / "shaders")) {
          std::ifstream file(entry.path(), std::ios::binary);
          entries.emplace_back(std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>());
        }
      return entries;
    };
    Recorder want, got;
    {
      InMemory reference(directory);
      scenario(reference, want, [](const std::string &) {});
    }
    auto compiled = cached();
    native_opencl::ResidentCounters end;
    bool gpu = false;
    {
      Resident run(directory);
      gpu = run.resident.onDevice();
      scenario(run, got, [&](const std::string &label) {
        auto c = run.resident.counters();
        if (!gpu)
          return;
        auto at = [&](uint64_t draws, uint64_t uploads, uint64_t readbacks) {
          expect(c.draws == draws && c.uploads == uploads &&
                     c.readbacks == readbacks,
                 label + ": draws=" + std::to_string(c.draws) +
                     " uploads=" + std::to_string(c.uploads) +
                     " readbacks=" + std::to_string(c.readbacks) +
                     ", expected " + std::to_string(draws) + "/" +
                     std::to_string(uploads) + "/" + std::to_string(readbacks));
        };
        // Uploads: A and each target the Host wrote (B, C, D: their zeros).
        if (label == "written")
          at(0, 0, 0);
        else if (label == "chain")
          at(3, 4, 0);
        else if (label == "chain D")
          at(3, 4, 1);
        // A again (written), E (a new target).
        else if (label == "host write E")
          at(4, 6, 2);
        else if (label == "read B")
          at(4, 6, 3);
        else if (label == "read B again")
          at(4, 6, 3);
        else if (label == "in-place D")
          at(5, 6, 4);
        else if (label == "partial C")
          at(6, 6, 5); // C, written by a draw, never read until now.
        else if (label == "short T")
          at(8, 8, 6); // S and T uploaded once each.
        else if (label == "short shift E")
          at(8, 8, 7);
        else if (label == "copied E")
          at(9, 8, 8); // The copies ran on the GPU.
        else if (label == "filled S")
          at(10, 9, 9);
        else if (label == "end") {
          at(12, 10, 11);
          expect(c.relayouts == 0 && c.deviceCopies == 3,
                 "no relayout and three device copies");
        }
        end = c;
      });
    }
    unsigned mismatched = 0;
    // The shaders of the first run, one entry each, served the second.
    auto reused = cached();
    if (compiled.empty() || reused != compiled) {
      std::cerr << "shader cache: " << compiled.size() << " entries, then "
                << reused.size() << (reused == compiled ? "" : " others")
                << "\n";
      ++mismatched;
    }
    for (const auto &entry :
         std::filesystem::directory_iterator(directory / "shaders"))
      std::ofstream(entry.path(), std::ios::binary) << "stale";
    expect(want.reads.size() == got.reads.size(), "read count");
    for (size_t index = 0; index < want.reads.size(); ++index) {
      const auto &[label, words] = want.reads[index];
      size_t differ = 0;
      for (size_t word = 0; word < words.size(); ++word)
        differ += words[word] != got.reads[index].second.at(word);
      if (differ) {
        std::cerr << label << ": " << differ << " words differ\n";
        ++mismatched;
      }
    }
    // A buffer plan past the device budget fails with a clear error.
    std::string budgetError;
    _putenv_s("UDONCL_NATIVE_RESIDENT_BYTES", "100000");
    try {
      Resident small(directory);
      if (small.resident.onDevice()) {
        small.create(A, surface, 0);
        small.create(B, surface, 0);
        small.draw(scaleAdd, {A}, B, {1.0f, 0.0f});
      }
    } catch (const std::exception &failure) {
      budgetError = failure.what();
    }
    _putenv_s("UDONCL_NATIVE_RESIDENT_BYTES", "");
    if (gpu && budgetError.find("budget") == std::string::npos) {
      std::cerr << "no budget error: '" << budgetError << "'\n";
      ++mismatched;
    }
    // The stale entries were compiled again and replaced.
    if (cached() != compiled) {
      std::cerr << "stale shader cache entries were not replaced\n";
      ++mismatched;
    }
    std::cout << "reads=" << want.reads.size() << " mismatched=" << mismatched
              << " resident=" << gpu << " draws=" << end.draws
              << " uploads=" << end.uploads << " readbacks=" << end.readbacks
              << " device_copies=" << end.deviceCopies
              << " peak_bytes=" << end.peakResidentBytes << "\n";
    return mismatched ? 1 : 0;
  } catch (const std::exception &failure) {
    std::cerr << failure.what() << "\n";
    return 1;
  }
}
