// Runs the water MD Host C (examples/water-md/host.c, compiled natively and
// linked into this program) on the native fragment renderer (D3D11 WARP on
// Windows, Lavapipe on Linux).
//
// This file implements the OpenCL API subset the Host calls. Every kernel
// launch draws the kernel's fragment shader from the example's Unity library
// artifact through native_opencl::Session::drawGather, so the Host runs the
// same shaders Unity imports. The implementation enforces the contracts of
// the Unity target that a native OpenCL would not: a launch names the
// constant NDRange the artifact records, sets every argument, writes one
// output buffer of exactly the kernel's words, never reads its own output
// (a Blit cannot sample its target), and reads only initialized buffers.
//
// usage: water-md-host-runner <vertex shader>
// Commands on stdin, one per line, fields separated by spaces:
//   kernel <name> <id> <fragment> <output words> <global width>
//          <global height> <input rows> <texel words> <arguments>
//       declares a kernel; <arguments> has one letter per kernel argument:
//       r (a buffer it reads), w (the buffer it writes) or s (a scalar).
//   session                     compiles the declared kernels
//   initialize <seed>           the Host exports; each prints
//   step <steps>                "<command> status=<status> dispatches=<n>"
//   dispose
//   grid <file>                 set_temperature_grid with the int32 words of
//                               <file> as the U# int[]
//   parameters <gravity> <friction>
//                               set_parameters with two float bit patterns
//                               in hex
//   measure                     measure_liquid_fraction
//   fraction <length> <file>    read_liquid_fraction into a U# int[] of
//                               <length>, then writes it to <file>
//   premelt <file>              initialize_from_liquid_fraction with the
//                               int32 words of <file> as the U# int[]
//   load particles <file>       writes raw little-endian words into the
//                               public buffer, as U# TryWriteParticles does
//   save particles <file>       writes the public buffer to <file>
//   save output <kernel> <file> writes the output buffer of the last launch
//                               of <kernel>, as it is now
//   save input <kernel> <index> <file>
//                               writes the <index>-th buffer the last launch
//                               of <kernel> read, as it is now
//   trace <file>                writes the launches since the last trace,
//                               one per line: <kernel> <output buffer id>
//                               <input buffer ids, comma separated>
//                               <scalar words in hex, comma separated or ->,
//                               after a first line "particles <id>"
//   fail build                  makes the next clBuildProgram fail with
//                               CL_BUILD_PROGRAM_FAILURE
//   live                        prints "live objects=<n> stale=<m>": the
//                               objects not yet released, and the releases
//                               so far of an object that was not live (a
//                               handle the Host kept after releasing it)
// Prints "ok draws=<n>" at the end.
#define CL_TARGET_OPENCL_VERSION 120
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <CL/cl.h>
#include <udoncl/array.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
// The public state buffer and the exports of examples/water-md/host.c.
extern cl_mem particles;
int initialize(int seed);
int step(int steps);
int set_temperature_grid(udon_int32_array_t grid);
int set_parameters(float gravity, float friction);
int measure_liquid_fraction(void);
int read_liquid_fraction(udon_int32_array_t fraction);
int initialize_from_liquid_fraction(udon_int32_array_t fraction);
int dispose(void);
}

namespace {
constexpr uint32_t surfaceWidth = 8192;

struct KernelInfo {
  std::string name;
  uint32_t id = 0, words = 0, globalWidth = 0, globalHeight = 0;
  uint32_t inputRows = 0;
  std::string arguments;
};

struct Launch {
  std::string kernel;
  uint32_t output = 0;
  std::vector<uint32_t> inputs;
  std::vector<uint32_t> scalars;
};
} // namespace

struct _cl_platform_id {
  int unused;
};
struct _cl_device_id {
  int unused;
};
struct _cl_context {
  int unused;
};
struct _cl_command_queue {
  cl_context context;
};
struct _cl_program {
  cl_context context;
  bool built = false;
};
struct _cl_mem {
  uint32_t id = 0;
  cl_mem_flags flags = 0;
  std::vector<uint32_t> words;
  bool initialized = false;
};
struct _cl_kernel {
  const KernelInfo *info = nullptr;
  std::vector<cl_mem> buffers;
  std::vector<uint32_t> scalars;
  std::vector<bool> set;
};

namespace {
_cl_platform_id platformObject;
_cl_device_id deviceObject;
std::map<std::string, KernelInfo> kernelInfos;
std::unique_ptr<native_opencl::Session> session;
std::set<void *> live;
std::map<uint32_t, cl_mem> buffersById;
uint32_t nextBuffer = 1;
std::vector<Launch> launches;
std::map<std::string, Launch> lastLaunch;
uint64_t dispatches = 0;
bool failNextBuild = false;
uint64_t staleReleases = 0;

template <typename T> bool alive(T *object) {
  return object && live.count(object);
}

void setError(cl_int *errcode, cl_int status) {
  if (errcode)
    *errcode = status;
}
} // namespace

extern "C" {
CL_API_ENTRY cl_int CL_API_CALL clGetPlatformIDs(cl_uint entries,
                                                 cl_platform_id *platforms,
                                                 cl_uint *count) {
  if ((!entries && platforms) || (!platforms && !count))
    return CL_INVALID_VALUE;
  if (platforms)
    platforms[0] = &platformObject;
  if (count)
    *count = 1;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id platform,
                                               cl_device_type type,
                                               cl_uint entries,
                                               cl_device_id *devices,
                                               cl_uint *count) {
  if (platform != &platformObject)
    return CL_INVALID_PLATFORM;
  if (!(type & CL_DEVICE_TYPE_GPU))
    return CL_DEVICE_NOT_FOUND;
  if ((!entries && devices) || (!devices && !count))
    return CL_INVALID_VALUE;
  if (devices)
    devices[0] = &deviceObject;
  if (count)
    *count = 1;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_context CL_API_CALL clCreateContext(
    const cl_context_properties *, cl_uint count, const cl_device_id *devices,
    void(CL_CALLBACK *)(const char *, const void *, size_t, void *), void *,
    cl_int *errcode) {
  if (count != 1 || !devices || devices[0] != &deviceObject) {
    setError(errcode, CL_INVALID_DEVICE);
    return nullptr;
  }
  auto *context = new _cl_context{};
  live.insert(context);
  setError(errcode, CL_SUCCESS);
  return context;
}

CL_API_ENTRY cl_command_queue CL_API_CALL
clCreateCommandQueue(cl_context context, cl_device_id device,
                     cl_command_queue_properties, cl_int *errcode) {
  if (!alive(context)) {
    setError(errcode, CL_INVALID_CONTEXT);
    return nullptr;
  }
  if (device != &deviceObject) {
    setError(errcode, CL_INVALID_DEVICE);
    return nullptr;
  }
  auto *queue = new _cl_command_queue{context};
  live.insert(queue);
  setError(errcode, CL_SUCCESS);
  return queue;
}

CL_API_ENTRY cl_mem CL_API_CALL clCreateBuffer(cl_context context,
                                               cl_mem_flags flags, size_t bytes,
                                               void *host, cl_int *errcode) {
  cl_mem_flags access =
      flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY);
  if (!alive(context)) {
    setError(errcode, CL_INVALID_CONTEXT);
    return nullptr;
  }
  if (flags != access || (access & (access - 1)) || host) {
    setError(errcode, CL_INVALID_VALUE);
    return nullptr;
  }
  if (!bytes || bytes % 4) {
    setError(errcode, CL_INVALID_BUFFER_SIZE);
    return nullptr;
  }
  auto *buffer = new _cl_mem{};
  buffer->id = nextBuffer++;
  buffer->flags = access ? access : CL_MEM_READ_WRITE;
  buffer->words.assign(bytes / 4, 0u);
  live.insert(buffer);
  buffersById[buffer->id] = buffer;
  setError(errcode, CL_SUCCESS);
  return buffer;
}

CL_API_ENTRY cl_program CL_API_CALL
clCreateProgramWithSource(cl_context context, cl_uint count, const char **,
                          const size_t *, cl_int *errcode) {
  if (!alive(context)) {
    setError(errcode, CL_INVALID_CONTEXT);
    return nullptr;
  }
  if (count != 1) {
    setError(errcode, CL_INVALID_VALUE);
    return nullptr;
  }
  auto *program = new _cl_program{context};
  live.insert(program);
  setError(errcode, CL_SUCCESS);
  return program;
}

CL_API_ENTRY cl_int CL_API_CALL
clBuildProgram(cl_program program, cl_uint, const cl_device_id *, const char *,
               void(CL_CALLBACK *)(cl_program, void *), void *) {
  if (!alive(program))
    return CL_INVALID_PROGRAM;
  if (failNextBuild) {
    failNextBuild = false;
    return CL_BUILD_PROGRAM_FAILURE;
  }
  program->built = true;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_kernel CL_API_CALL clCreateKernel(cl_program program,
                                                  const char *name,
                                                  cl_int *errcode) {
  if (!alive(program)) {
    setError(errcode, CL_INVALID_PROGRAM);
    return nullptr;
  }
  if (!program->built) {
    setError(errcode, CL_INVALID_PROGRAM_EXECUTABLE);
    return nullptr;
  }
  auto found = name ? kernelInfos.find(name) : kernelInfos.end();
  if (found == kernelInfos.end()) {
    setError(errcode, CL_INVALID_KERNEL_NAME);
    return nullptr;
  }
  auto *kernel = new _cl_kernel{};
  kernel->info = &found->second;
  size_t count = found->second.arguments.size();
  kernel->buffers.assign(count, nullptr);
  kernel->scalars.assign(count, 0u);
  kernel->set.assign(count, false);
  live.insert(kernel);
  setError(errcode, CL_SUCCESS);
  return kernel;
}

CL_API_ENTRY cl_int CL_API_CALL clSetKernelArg(cl_kernel kernel, cl_uint index,
                                               size_t size, const void *value) {
  if (!alive(kernel))
    return CL_INVALID_KERNEL;
  if (index >= kernel->info->arguments.size())
    return CL_INVALID_ARG_INDEX;
  if (!value)
    return CL_INVALID_ARG_VALUE;
  if (kernel->info->arguments[index] == 's') {
    if (size != 4)
      return CL_INVALID_ARG_SIZE;
    std::memcpy(&kernel->scalars[index], value, 4);
  } else {
    if (size != sizeof(cl_mem))
      return CL_INVALID_ARG_SIZE;
    cl_mem buffer;
    std::memcpy(&buffer, value, sizeof buffer);
    if (!alive(buffer))
      return CL_INVALID_MEM_OBJECT;
    kernel->buffers[index] = buffer;
  }
  kernel->set[index] = true;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clEnqueueNDRangeKernel(
    cl_command_queue queue, cl_kernel kernel, cl_uint dimensions,
    const size_t *offset, const size_t *global, const size_t *local,
    cl_uint waits, const cl_event *, cl_event *event) {
  if (!alive(queue))
    return CL_INVALID_COMMAND_QUEUE;
  if (!alive(kernel))
    return CL_INVALID_KERNEL;
  if (waits || event)
    return CL_INVALID_EVENT_WAIT_LIST;
  const KernelInfo &info = *kernel->info;
  if (dimensions != (info.globalHeight > 1 ? 2u : 1u))
    return CL_INVALID_WORK_DIMENSION;
  for (cl_uint axis = 0; axis < dimensions; ++axis) {
    size_t expected = axis == 0 ? info.globalWidth : info.globalHeight;
    if (!global || global[axis] != expected)
      return CL_INVALID_GLOBAL_WORK_SIZE;
    if (offset && offset[axis])
      return CL_INVALID_GLOBAL_OFFSET;
    if (local && local[axis] != 1)
      return CL_INVALID_WORK_GROUP_SIZE;
  }
  cl_mem output = nullptr;
  std::vector<cl_mem> inputs;
  std::vector<uint32_t> scalars;
  for (size_t index = 0; index < info.arguments.size(); ++index) {
    if (!kernel->set[index])
      return CL_INVALID_KERNEL_ARGS;
    char kind = info.arguments[index];
    if (kind == 's') {
      scalars.push_back(kernel->scalars[index]);
      continue;
    }
    cl_mem buffer = kernel->buffers[index];
    if (!alive(buffer))
      return CL_INVALID_MEM_OBJECT;
    if (kind == 'w')
      output = buffer;
    else
      inputs.push_back(buffer);
  }
  if (!output || output->words.size() != info.words ||
      output->flags == CL_MEM_READ_ONLY)
    return CL_INVALID_MEM_OBJECT;
  std::vector<std::vector<uint32_t>> padded;
  for (cl_mem input : inputs) {
    // A Blit cannot sample its own target.
    if (input == output || input->flags == CL_MEM_WRITE_ONLY ||
        !input->initialized)
      return CL_INVALID_OPERATION;
    padded.push_back(input->words);
    padded.back().resize(size_t(surfaceWidth) * info.inputRows, 0u);
  }
  std::vector<const unsigned char *> pointers;
  for (const auto &input : padded)
    pointers.push_back(reinterpret_cast<const unsigned char *>(input.data()));
  std::vector<uint32_t> result(info.words, 0xdeadbeefu);
  if (!session->drawGather(
          info.id, pointers.data(), pointers.size(), info.words * 4,
          reinterpret_cast<const unsigned char *>(scalars.data()),
          scalars.size() * 4, reinterpret_cast<unsigned char *>(result.data())))
    return CL_OUT_OF_RESOURCES;
  output->words = std::move(result);
  output->initialized = true;
  Launch launch{info.name, output->id, {}, scalars};
  for (cl_mem input : inputs)
    launch.inputs.push_back(input->id);
  launches.push_back(launch);
  lastLaunch[info.name] = launch;
  ++dispatches;
  return CL_SUCCESS;
}

static cl_int transfer(cl_command_queue queue, cl_mem buffer, cl_bool blocking,
                       size_t offset, size_t bytes, void *pointer,
                       cl_uint waits, cl_event *event, bool write) {
  if (!alive(queue))
    return CL_INVALID_COMMAND_QUEUE;
  if (!alive(buffer))
    return CL_INVALID_MEM_OBJECT;
  if (waits || event)
    return CL_INVALID_EVENT_WAIT_LIST;
  size_t size = buffer->words.size() * 4;
  if (!pointer || (blocking != CL_TRUE && blocking != CL_FALSE) || !bytes ||
      offset > size || bytes > size - offset || offset % 4 || bytes % 4)
    return CL_INVALID_VALUE;
  auto *data = reinterpret_cast<unsigned char *>(buffer->words.data());
  if (write) {
    // A partial upload would leave the rest uninitialized.
    if (offset || bytes != size)
      return CL_INVALID_VALUE;
    std::memcpy(data, pointer, bytes);
    buffer->initialized = true;
  } else {
    if (!buffer->initialized)
      return CL_INVALID_OPERATION;
    std::memcpy(pointer, data + offset, bytes);
  }
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL
clEnqueueWriteBuffer(cl_command_queue queue, cl_mem buffer, cl_bool blocking,
                     size_t offset, size_t bytes, const void *pointer,
                     cl_uint waits, const cl_event *, cl_event *event) {
  return transfer(queue, buffer, blocking, offset, bytes,
                  const_cast<void *>(pointer), waits, event, true);
}

CL_API_ENTRY cl_int CL_API_CALL
clEnqueueReadBuffer(cl_command_queue queue, cl_mem buffer, cl_bool blocking,
                    size_t offset, size_t bytes, void *pointer, cl_uint waits,
                    const cl_event *, cl_event *event) {
  return transfer(queue, buffer, blocking, offset, bytes, pointer, waits, event,
                  false);
}

CL_API_ENTRY cl_int CL_API_CALL clFinish(cl_command_queue queue) {
  return alive(queue) ? CL_SUCCESS : CL_INVALID_COMMAND_QUEUE;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseMemObject(cl_mem buffer) {
  if (!alive(buffer)) {
    ++staleReleases;
    return CL_INVALID_MEM_OBJECT;
  }
  live.erase(buffer);
  buffersById.erase(buffer->id);
  delete buffer;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseKernel(cl_kernel kernel) {
  if (!alive(kernel)) {
    ++staleReleases;
    return CL_INVALID_KERNEL;
  }
  live.erase(kernel);
  delete kernel;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseProgram(cl_program program) {
  if (!alive(program)) {
    ++staleReleases;
    return CL_INVALID_PROGRAM;
  }
  live.erase(program);
  delete program;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue queue) {
  if (!alive(queue)) {
    ++staleReleases;
    return CL_INVALID_COMMAND_QUEUE;
  }
  live.erase(queue);
  delete queue;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseContext(cl_context context) {
  if (!alive(context)) {
    ++staleReleases;
    return CL_INVALID_CONTEXT;
  }
  live.erase(context);
  delete context;
  return CL_SUCCESS;
}
}

namespace {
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

void writeWords(const std::string &path, const std::vector<uint32_t> &words) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(words.data()),
             std::streamsize(words.size() * 4));
  if (!file)
    throw std::runtime_error("cannot write " + path);
}

cl_mem bufferWithId(uint32_t id) {
  auto found = buffersById.find(id);
  if (found == buffersById.end())
    throw std::runtime_error("no live buffer " + std::to_string(id));
  return found->second;
}

const Launch &lastLaunchOf(const std::string &kernel) {
  auto found = lastLaunch.find(kernel);
  if (found == lastLaunch.end())
    throw std::runtime_error("no launch of " + kernel);
  return found->second;
}

float floatBits(const std::string &text) {
  uint32_t word = static_cast<uint32_t>(std::stoul(text, nullptr, 16));
  float value;
  std::memcpy(&value, &word, sizeof value);
  return value;
}

// A U# int[] of the int32 words of a file.
struct IntArray {
  std::vector<int32_t> values;
  udon_int32_array_native_t array{};
  explicit IntArray(const std::vector<uint32_t> &words)
      : values(words.begin(), words.end()) {
    array.data = values.data();
    array.length = static_cast<int32_t>(values.size());
  }
};

void report(const std::string &command, int status, uint64_t before) {
  std::cout << command << " status=" << status
            << " dispatches=" << dispatches - before << "\n";
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: water-md-host-runner <vertex shader>\n";
    return 2;
  }
  std::vector<native_opencl::GatherBinding> bindings;
  std::string line;
  size_t lineNumber = 0;
  try {
    while (std::getline(std::cin, line)) {
      ++lineNumber;
      auto command = fields(line, ' ');
      if (command.empty())
        continue;
      const std::string &verb = command[0];
      uint64_t before = dispatches;
      if (verb == "kernel" && command.size() == 10 && !session) {
        KernelInfo info{command[1],         number(command[2]),
                        number(command[4]), number(command[5]),
                        number(command[6]), number(command[7]),
                        command[9]};
        uint32_t scalars = 0, inputs = 0;
        for (char kind : info.arguments)
          scalars += kind == 's', inputs += kind == 'r';
        uint32_t rows = (info.words + surfaceWidth - 1) / surfaceWidth;
        native_opencl::GatherBinding binding{
            info.id,    info.words,   scalars, info.name,
            command[3], surfaceWidth, rows,    inputs};
        binding.globalWidth =
            info.words < surfaceWidth ? info.words : surfaceWidth;
        binding.globalHeight = rows;
        binding.texelWords = number(command[8]);
        binding.inputHeight = info.inputRows;
        bindings.push_back(binding);
        kernelInfos[info.name] = info;
      } else if (verb == "session" && command.size() == 1 && !session) {
        session =
            std::make_unique<native_opencl::Session>("", bindings, argv[1]);
      } else if (verb == "initialize" && command.size() == 2 && session) {
        report(verb, initialize(int(number(command[1]))), before);
      } else if (verb == "step" && command.size() == 2 && session) {
        report(verb, step(std::stoi(command[1])), before);
      } else if (verb == "grid" && command.size() == 2 && session) {
        IntArray grid(readWords(command[1]));
        report(verb, set_temperature_grid(&grid.array), before);
      } else if (verb == "parameters" && command.size() == 3 && session) {
        report(verb,
               set_parameters(floatBits(command[1]), floatBits(command[2])),
               before);
      } else if (verb == "measure" && command.size() == 1 && session) {
        report(verb, measure_liquid_fraction(), before);
      } else if (verb == "fraction" && command.size() == 3 && session) {
        IntArray fraction(std::vector<uint32_t>(number(command[1]), 0u));
        report(verb, read_liquid_fraction(&fraction.array), before);
        writeWords(command[2], std::vector<uint32_t>(fraction.values.begin(),
                                                     fraction.values.end()));
      } else if (verb == "premelt" && command.size() == 2 && session) {
        IntArray fraction(readWords(command[1]));
        report(verb, initialize_from_liquid_fraction(&fraction.array), before);
      } else if (verb == "fail" && command.size() == 2 &&
                 command[1] == "build") {
        failNextBuild = true;
      } else if (verb == "dispose" && command.size() == 1) {
        report(verb, dispose(), before);
      } else if (verb == "load" && command.size() == 3 &&
                 command[1] == "particles") {
        if (!alive(particles))
          throw std::runtime_error("particles is not a live buffer");
        auto words = readWords(command[2]);
        if (words.size() != particles->words.size())
          throw std::runtime_error("particles has another size");
        particles->words = words;
        particles->initialized = true;
      } else if (verb == "save" && command.size() == 3 &&
                 command[1] == "particles") {
        if (!alive(particles))
          throw std::runtime_error("particles is not a live buffer");
        writeWords(command[2], particles->words);
      } else if (verb == "save" && command.size() == 4 &&
                 command[1] == "output") {
        writeWords(command[3],
                   bufferWithId(lastLaunchOf(command[2]).output)->words);
      } else if (verb == "save" && command.size() == 5 &&
                 command[1] == "input") {
        const Launch &launch = lastLaunchOf(command[2]);
        uint32_t index = number(command[3]);
        if (index >= launch.inputs.size())
          throw std::runtime_error("no input " + command[3]);
        writeWords(command[4], bufferWithId(launch.inputs[index])->words);
      } else if (verb == "trace" && command.size() == 2) {
        std::ofstream file(command[1]);
        file << "particles " << (alive(particles) ? particles->id : 0) << "\n";
        for (const Launch &launch : launches) {
          file << launch.kernel << " " << launch.output << " ";
          for (size_t i = 0; i < launch.inputs.size(); ++i)
            file << (i ? "," : "") << launch.inputs[i];
          file << " ";
          if (launch.scalars.empty())
            file << "-";
          for (size_t i = 0; i < launch.scalars.size(); ++i) {
            char word[9];
            std::snprintf(word, sizeof word, "%08x", launch.scalars[i]);
            file << (i ? "," : "") << word;
          }
          file << "\n";
        }
        if (!file)
          throw std::runtime_error("cannot write " + command[1]);
        launches.clear();
      } else if (verb == "live" && command.size() == 1) {
        std::cout << "live objects=" << live.size()
                  << " stale=" << staleReleases << "\n";
      } else {
        throw std::runtime_error("malformed command");
      }
      std::cout.flush();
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
