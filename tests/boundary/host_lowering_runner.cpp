// Runs a minimal Host C of tests/build/host_lowering (compiled natively and
// linked into this program) on the native fragment renderer (D3D11 WARP on
// Windows, Lavapipe on Linux).
//
// This file implements the OpenCL API subset the Hosts call. Every kernel
// launch draws the kernel's fragment shader from the Host's Unity library
// artifact through native_opencl::Session::drawGather, so the Host runs the
// shaders Unity imports. Like tests/boundary/water_md_host_runner.cpp it
// enforces the contracts of the Unity target: a launch names the constant
// NDRange the artifact records, sets every argument, writes one output buffer
// of exactly the kernel's words, never reads its own output and reads only
// initialized buffers. Every Host exports initialize(), run(int),
// read_result(int) and dispose().
//
// usage: host-lowering-runner <vertex shader>
// Commands on stdin, one per line, fields separated by spaces:
//   kernel <name> <id> <fragment> <words> <arguments>
//       declares a kernel; <arguments> has one letter per kernel argument:
//       r (a buffer it reads), w (the buffer it writes) or s (a scalar).
//   session                     compiles the declared kernels
//   initialize                  the exports; each prints
//   run <argument>              "<command> status=<status> dispatches=<n>"
//   dispose
//   result <count>              prints "result <words>": the float bit
//                               patterns of read_result(0 .. count - 1) in
//                               hex, comma separated
//   live                        prints "live objects=<n>"
//   trace                       prints "trace <launches>": the launches
//                               since the last trace, "<kernel>:<input
//                               buffer ids>-><output buffer id>", comma
//                               separated, or "-"
// Prints "ok draws=<n>" at the end.
#define CL_TARGET_OPENCL_VERSION 120
#include "VRC/Testing/NativeOpenCL/Runtime.h"
#include <CL/cl.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
int initialize(void);
int run(int argument);
float read_result(int index);
int dispose(void);
}

namespace {
struct KernelInfo {
  std::string name;
  uint32_t id = 0, words = 0;
  std::string arguments;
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
uint32_t nextBuffer = 1;
std::vector<std::string> launches;
uint64_t dispatches = 0;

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
  if (dimensions != 1)
    return CL_INVALID_WORK_DIMENSION;
  if (!global || global[0] != info.words)
    return CL_INVALID_GLOBAL_WORK_SIZE;
  if (offset && offset[0])
    return CL_INVALID_GLOBAL_OFFSET;
  if (local && local[0] != 1)
    return CL_INVALID_WORK_GROUP_SIZE;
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
  std::vector<const unsigned char *> pointers;
  for (cl_mem input : inputs) {
    // A Blit cannot sample its own target.
    if (input == output || input->flags == CL_MEM_WRITE_ONLY ||
        !input->initialized || input->words.size() != info.words)
      return CL_INVALID_OPERATION;
    pointers.push_back(
        reinterpret_cast<const unsigned char *>(input->words.data()));
  }
  std::vector<uint32_t> result(info.words, 0xdeadbeefu);
  if (!session->drawGather(
          info.id, pointers.data(), pointers.size(), info.words * 4,
          reinterpret_cast<const unsigned char *>(scalars.data()),
          scalars.size() * 4, reinterpret_cast<unsigned char *>(result.data())))
    return CL_OUT_OF_RESOURCES;
  output->words = std::move(result);
  output->initialized = true;
  std::string launch = info.name + ":";
  for (size_t index = 0; index < inputs.size(); ++index)
    launch += (index ? "+" : "") + std::to_string(inputs[index]->id);
  launches.push_back(launch + "->" + std::to_string(output->id));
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
      offset || bytes != size)
    return CL_INVALID_VALUE;
  auto *data = reinterpret_cast<unsigned char *>(buffer->words.data());
  if (write) {
    std::memcpy(data, pointer, bytes);
    buffer->initialized = true;
  } else {
    if (!buffer->initialized)
      return CL_INVALID_OPERATION;
    std::memcpy(pointer, data, bytes);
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

CL_API_ENTRY cl_int CL_API_CALL clReleaseMemObject(cl_mem buffer) {
  if (!alive(buffer))
    return CL_INVALID_MEM_OBJECT;
  live.erase(buffer);
  delete buffer;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseKernel(cl_kernel kernel) {
  if (!alive(kernel))
    return CL_INVALID_KERNEL;
  live.erase(kernel);
  delete kernel;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseProgram(cl_program program) {
  if (!alive(program))
    return CL_INVALID_PROGRAM;
  live.erase(program);
  delete program;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue queue) {
  if (!alive(queue))
    return CL_INVALID_COMMAND_QUEUE;
  live.erase(queue);
  delete queue;
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL clReleaseContext(cl_context context) {
  if (!alive(context))
    return CL_INVALID_CONTEXT;
  live.erase(context);
  delete context;
  return CL_SUCCESS;
}
}

namespace {
std::vector<std::string> fields(const std::string &line) {
  std::vector<std::string> result;
  std::stringstream stream(line);
  std::string field;
  while (stream >> field)
    result.push_back(field);
  return result;
}

uint32_t number(const std::string &text) {
  return static_cast<uint32_t>(std::stoul(text, nullptr, 0));
}

void report(const std::string &command, int status, uint64_t before) {
  std::cout << command << " status=" << status
            << " dispatches=" << dispatches - before << "\n";
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: host-lowering-runner <vertex shader>\n";
    return 2;
  }
  std::vector<native_opencl::GatherBinding> bindings;
  std::string line;
  size_t lineNumber = 0;
  try {
    while (std::getline(std::cin, line)) {
      ++lineNumber;
      auto command = fields(line);
      if (command.empty())
        continue;
      const std::string &verb = command[0];
      uint64_t before = dispatches;
      if (verb == "kernel" && command.size() == 6 && !session) {
        KernelInfo info{command[1], number(command[2]), number(command[4]),
                        command[5]};
        uint32_t scalars = 0, inputs = 0;
        for (char kind : info.arguments)
          scalars += kind == 's', inputs += kind == 'r';
        bindings.push_back({info.id, info.words, scalars, info.name, command[3],
                            info.words, 1, inputs});
        kernelInfos[info.name] = info;
      } else if (verb == "session" && command.size() == 1 && !session) {
        session =
            std::make_unique<native_opencl::Session>("", bindings, argv[1]);
      } else if (verb == "initialize" && command.size() == 1) {
        report(verb, initialize(), before);
      } else if (verb == "run" && command.size() == 2) {
        report(verb, run(std::stoi(command[1])), before);
      } else if (verb == "dispose" && command.size() == 1) {
        report(verb, dispose(), before);
      } else if (verb == "result" && command.size() == 2) {
        std::cout << "result ";
        for (uint32_t index = 0; index < number(command[1]); ++index) {
          float value = read_result(static_cast<int>(index));
          uint32_t word;
          std::memcpy(&word, &value, sizeof word);
          char text[16];
          std::snprintf(text, sizeof text, "%s%08x", index ? "," : "", word);
          std::cout << text;
        }
        std::cout << "\n";
      } else if (verb == "live" && command.size() == 1) {
        std::cout << "live objects=" << live.size() << "\n";
      } else if (verb == "trace" && command.size() == 1) {
        std::cout << "trace ";
        for (size_t index = 0; index < launches.size(); ++index)
          std::cout << (index ? "," : "") << launches[index];
        std::cout << (launches.empty() ? "-" : "") << "\n";
        launches.clear();
      } else {
        throw std::runtime_error("invalid command: " + line);
      }
    }
    std::cout << "ok draws=" << (session ? session->drawCount() : 0) << "\n";
    return 0;
  } catch (const std::exception &failure) {
    std::cerr << "line " << lineNumber << ": " << failure.what() << "\n";
    return 1;
  }
}
