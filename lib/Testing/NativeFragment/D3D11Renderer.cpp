#include "Renderer.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
namespace {
std::string hex(HRESULT result) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%08lX",
                static_cast<unsigned long>(result));
  return text;
}
std::string reasonName(HRESULT reason) {
  switch (reason) {
  case DXGI_ERROR_DEVICE_HUNG:
    return "DXGI_ERROR_DEVICE_HUNG (the GPU timed out: TDR)";
  case DXGI_ERROR_DEVICE_REMOVED:
    return "DXGI_ERROR_DEVICE_REMOVED (the adapter was removed)";
  case DXGI_ERROR_DEVICE_RESET:
    return "DXGI_ERROR_DEVICE_RESET (a badly formed command reset the device)";
  case DXGI_ERROR_DRIVER_INTERNAL_ERROR:
    return "DXGI_ERROR_DRIVER_INTERNAL_ERROR";
  case DXGI_ERROR_INVALID_CALL:
    return "DXGI_ERROR_INVALID_CALL";
  case E_OUTOFMEMORY:
    return "E_OUTOFMEMORY (out of video or system memory)";
  case S_OK:
    return "S_OK";
  default:
    return hex(reason);
  }
}
// A failure names its HRESULT; once the device is gone it also names
// GetDeviceRemovedReason, so a TDR or an out-of-memory removal reads as one
// instead of as garbage output.
void check(HRESULT result, ID3D11Device *device = nullptr) {
  if (SUCCEEDED(result))
    return;
  std::string message =
      "D3D11 native fragment operation failed: " + reasonName(result);
  if (device &&
      (result == DXGI_ERROR_DEVICE_REMOVED ||
       result == DXGI_ERROR_DEVICE_HUNG || result == DXGI_ERROR_DEVICE_RESET ||
       FAILED(device->GetDeviceRemovedReason())))
    message +=
        "; device removed: " + reasonName(device->GetDeviceRemovedReason());
  throw std::runtime_error(message);
}
std::string narrow(const wchar_t *text) {
  std::string result;
  for (; *text; ++text)
    result += *text < 0x80 ? char(*text) : '?';
  return result;
}
std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return text;
}
// UDONCL_NATIVE_D3D11_DEVICE selects the device: unset or "warp" keeps the
// WARP software device; "hardware" takes the high-performance hardware
// adapter; "hardware:NAME" takes the first hardware adapter whose name
// contains NAME (case-insensitive). WARP renderers keep a device each, as
// before; hardware renderers share one device so a model with hundreds of
// kernels opens the GPU once.
struct Device {
  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> context;
  std::string name;
  bool shared = false;
};
Device createWarp() {
  Device result;
  D3D_FEATURE_LEVEL requested = D3D_FEATURE_LEVEL_11_0, actual;
  check(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &requested,
                          1, D3D11_SDK_VERSION, &result.device, &actual,
                          &result.context));
  result.name = "Direct3D11 WARP (software)";
  return result;
}
Device createHardware(const std::string &wanted) {
  ComPtr<IDXGIFactory6> factory;
  check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
  std::string needle = lower(wanted);
  std::string seen;
  ComPtr<IDXGIAdapter1> adapter;
  for (UINT index = 0;; ++index) {
    ComPtr<IDXGIAdapter1> candidate;
    HRESULT found = factory->EnumAdapterByGpuPreference(
        index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&candidate));
    if (found == DXGI_ERROR_NOT_FOUND)
      break;
    check(found);
    DXGI_ADAPTER_DESC1 desc{};
    check(candidate->GetDesc1(&desc));
    std::string name = narrow(desc.Description);
    seen += (seen.empty() ? "" : ", ") + name;
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
      continue;
    if (needle.empty() || lower(name).find(needle) != std::string::npos) {
      adapter = candidate;
      break;
    }
  }
  if (!adapter)
    throw std::runtime_error(
        "UDONCL_NATIVE_D3D11_DEVICE: no hardware adapter" +
        (needle.empty() ? std::string() : " matching '" + wanted + "'") +
        " among: " + (seen.empty() ? std::string("none") : seen));
  DXGI_ADAPTER_DESC1 desc{};
  check(adapter->GetDesc1(&desc));
  Device result;
  D3D_FEATURE_LEVEL requested = D3D_FEATURE_LEVEL_11_0, actual;
  check(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0,
                          &requested, 1, D3D11_SDK_VERSION, &result.device,
                          &actual, &result.context));
  result.name = "Direct3D11 " + narrow(desc.Description) + " (hardware)";
  result.shared = true;
  return result;
}
Device openDevice() {
  const char *setting = std::getenv("UDONCL_NATIVE_D3D11_DEVICE");
  std::string value = setting ? setting : "";
  if (value.empty() || value == "warp")
    return createWarp();
  if (value != "hardware" && value.rfind("hardware:", 0) != 0)
    throw std::runtime_error("UDONCL_NATIVE_D3D11_DEVICE must be warp, "
                             "hardware or hardware:NAME, not '" +
                             value + "'");
  static Device shared =
      createHardware(value == "hardware" ? "" : value.substr(9));
  return shared;
}
// Compiled shaders are kept in the directory UDONCL_NATIVE_SHADER_CACHE
// names, if any: the compiler takes about a minute for a long unrolled
// kernel (the arena SGEMMs), and one source always compiles to the same
// bytecode. An entry holds its whole key (flags, target, entry point,
// source), which a hit must match; a write goes through a file of its own
// that is renamed into place, so concurrent processes may share the
// directory. A cache that cannot be read or written is skipped.
constexpr UINT compileFlags =
    D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_IEEE_STRICTNESS;
std::string cacheKey(const std::string &source, const char *entry,
                     const char *target) {
  return std::to_string(compileFlags) + '\n' + target + '\n' + entry + '\n' +
         source;
}
std::filesystem::path cachePath(const std::string &key) {
  const char *directory = std::getenv("UDONCL_NATIVE_SHADER_CACHE");
  if (!directory || !*directory)
    return {};
  uint64_t hash = 14695981039346656037ull; // FNV-1a
  for (unsigned char byte : key)
    hash = (hash ^ byte) * 1099511628211ull;
  char name[32];
  std::snprintf(name, sizeof name, "%016llx.dxbc",
                static_cast<unsigned long long>(hash));
  return std::filesystem::path(directory) / name;
}
ComPtr<ID3DBlob> cachedShader(const std::filesystem::path &path,
                              const std::string &key) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    return nullptr;
  std::string stored(std::istreambuf_iterator<char>(file), {});
  if (stored.size() <= key.size() + 1 || stored.compare(0, key.size(), key) ||
      stored[key.size()] != '\0')
    return nullptr;
  size_t bytes = stored.size() - key.size() - 1;
  ComPtr<ID3DBlob> code;
  if (FAILED(D3DCreateBlob(bytes, &code)))
    return nullptr;
  std::memcpy(code->GetBufferPointer(), stored.data() + key.size() + 1, bytes);
  return code;
}
void storeShader(const std::filesystem::path &path, const std::string &key,
                 ID3DBlob &code) {
  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  auto partial = path;
  partial += "." + std::to_string(GetCurrentProcessId()) + ".tmp";
  {
    std::ofstream file(partial, std::ios::binary);
    file.write(key.data(), static_cast<std::streamsize>(key.size()));
    file.put('\0');
    file.write(static_cast<const char *>(code.GetBufferPointer()),
               static_cast<std::streamsize>(code.GetBufferSize()));
    if (!file)
      return (void)std::filesystem::remove(partial, error);
  }
  std::filesystem::rename(partial, path, error);
  if (error)
    std::filesystem::remove(partial, error);
}
ComPtr<ID3DBlob> compile(const std::string &source, const char *entry,
                         const char *target) {
  std::string key = cacheKey(source, entry, target);
  auto path = cachePath(key);
  if (!path.empty())
    if (auto code = cachedShader(path, key))
      return code;
  ComPtr<ID3DBlob> code, errors;
  HRESULT result =
      D3DCompile(source.data(), source.size(), nullptr, nullptr, nullptr, entry,
                 target, compileFlags, 0, &code, &errors);
  if (FAILED(result))
    throw std::runtime_error(
        errors
            ? std::string(static_cast<const char *>(errors->GetBufferPointer()),
                          errors->GetBufferSize())
            : "HLSL compilation failed");
  if (!path.empty())
    storeShader(path, key, *code.Get());
  return code;
}
class Renderer final : public FragmentRenderer {
  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> context;
  ComPtr<ID3D11VertexShader> vertex;
  ComPtr<ID3D11PixelShader> fragment;
  ComPtr<ID3D11Texture2D> target, staging;
  std::vector<ComPtr<ID3D11Texture2D>> inputs;
  std::vector<ComPtr<ID3D11ShaderResourceView>> inputViews;
  uint32_t width = 1, height = 1, inputCount = 0, texelWords = 1;
  uint32_t inputHeight = 1;
  bool gather = false;
  ComPtr<ID3D11RenderTargetView> view;
  ComPtr<ID3D11Buffer> uniform;
  ComPtr<ID3D11RasterizerState> raster;
  std::string name;
  bool transient = false;
  void verify(HRESULT result) const { check(result, device.Get()); }
  // The target, staging and input textures. A hardware renderer creates them
  // for each draw and releases them after the readback, so the GPU holds one
  // kernel's textures at a time rather than every kernel's at once.
  void allocate() {
    D3D11_TEXTURE2D_DESC texture{};
    texture.Width = width / texelWords;
    texture.Height = height;
    texture.MipLevels = texture.ArraySize = 1;
    texture.Format = texelWords == 4 ? DXGI_FORMAT_R32G32B32A32_FLOAT
                                     : DXGI_FORMAT_R8G8B8A8_UNORM;
    texture.SampleDesc.Count = 1;
    texture.BindFlags = D3D11_BIND_RENDER_TARGET;
    verify(device->CreateTexture2D(&texture, nullptr, &target));
    verify(device->CreateRenderTargetView(target.Get(), nullptr, &view));
    if (gather) {
      texture.BindFlags = D3D11_BIND_SHADER_RESOURCE;
      texture.Height = inputHeight;
      inputs.resize(inputCount);
      inputViews.resize(inputCount);
      for (uint32_t index = 0; index < inputCount; ++index) {
        verify(device->CreateTexture2D(&texture, nullptr, &inputs[index]));
        verify(device->CreateShaderResourceView(inputs[index].Get(), nullptr,
                                                &inputViews[index]));
      }
    }
    texture.BindFlags = 0;
    texture.Height = height;
    texture.Usage = D3D11_USAGE_STAGING;
    texture.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    verify(device->CreateTexture2D(&texture, nullptr, &staging));
  }
  void release() {
    ID3D11ShaderResourceView *nullViews[15]{};
    context->PSSetShaderResources(0, inputCount, nullViews);
    context->OMSetRenderTargets(0, nullptr, nullptr);
    view.Reset();
    target.Reset();
    staging.Reset();
    inputViews.clear();
    inputs.clear();
    context->Flush();
  }

public:
  explicit Renderer(const std::string &path, uint32_t x = 0, uint32_t y = 1,
                    uint32_t inputsRequested = 1, uint32_t wordsPerTexel = 1,
                    uint32_t inputRows = 0)
      : width(x ? x : 1), height(y), inputCount(x ? inputsRequested : 0),
        texelWords(wordsPerTexel), inputHeight(inputRows ? inputRows : y),
        gather(x != 0) {
    if (!height || uint64_t(width) * height > vrc::vrcgpu::gatherMaxWords ||
        uint64_t(width) * inputHeight > vrc::vrcgpu::gatherMaxWords ||
        inputCount > 13 || (gather && !inputCount) ||
        (texelWords != 1 && texelWords != 4) || width % texelWords != 0)
      throw std::runtime_error("gather extent exceeds supported profile");
    Device opened = openDevice();
    device = opened.device;
    context = opened.context;
    name = opened.name;
    transient = opened.shared;
    std::ifstream file(path, std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read HLSL");
    auto pixel = compile(std::string(std::istreambuf_iterator<char>(file), {}),
                         "frag", "ps_5_0");
    auto triangle = compile(
        "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id "
        "== 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0.0, 1.0); }",
        "vert", "vs_5_0");
    verify(device->CreatePixelShader(
        pixel->GetBufferPointer(), pixel->GetBufferSize(), nullptr, &fragment));
    verify(device->CreateVertexShader(triangle->GetBufferPointer(),
                                      triangle->GetBufferSize(), nullptr,
                                      &vertex));
    if (!transient)
      allocate();
    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = 64;
    buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    verify(device->CreateBuffer(&buffer, nullptr, &uniform));
    D3D11_RASTERIZER_DESC rasterDesc{};
    rasterDesc.FillMode = D3D11_FILL_SOLID;
    rasterDesc.CullMode = D3D11_CULL_NONE;
    rasterDesc.DepthClipEnable = TRUE;
    verify(device->CreateRasterizerState(&rasterDesc, &raster));
  }
  std::string deviceName() const override { return name; }
  std::array<uint8_t, 4> draw(float value) override {
    auto bytes = drawWords(
        {},
        std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(&value), 4));
    std::array<uint8_t, 4> result;
    std::memcpy(result.data(), bytes.data(), 4);
    return result;
  }
  std::vector<uint8_t>
  drawWords(std::span<const uint8_t> state, std::span<const uint8_t> scalars,
            std::span<const uint8_t> destination = {}) override {
    size_t inputBytes = size_t(width) * inputHeight * 4;
    size_t targetBytes = size_t(width) * height * 4;
    if (scalars.size() > 64 ||
        (gather ? state.size() != inputBytes * inputCount : !state.empty()) ||
        (!destination.empty() &&
         (!gather || destination.size() != targetBytes)))
      throw std::runtime_error("invalid fragment input/payload size");
    if (transient)
      allocate();
    uint8_t data[64]{};
    if (!scalars.empty())
      std::memcpy(data, scalars.data(), scalars.size());
    context->UpdateSubresource(uniform.Get(), 0, nullptr, data, 0, 0);
    if (gather) {
      ID3D11ShaderResourceView *nullViews[15]{};
      context->PSSetShaderResources(0, inputCount, nullViews);
      ID3D11ShaderResourceView *views[15]{};
      for (uint32_t index = 0; index < inputCount; ++index) {
        context->UpdateSubresource(inputs[index].Get(), 0, nullptr,
                                   state.data() + inputBytes * index, width * 4,
                                   0);
        views[index] = inputViews[index].Get();
      }
      context->PSSetShaderResources(0, inputCount, views);
    }
    float clear[4]{1, 0, 1, 1};
    if (!destination.empty())
      context->UpdateSubresource(target.Get(), 0, nullptr, destination.data(),
                                 width * 4, 0);
    else if (texelWords == 1)
      context->ClearRenderTargetView(view.Get(), clear);
    else if (transient) {
      // A new texture's contents are undefined on hardware; WARP's start at
      // zero.
      float zero[4]{};
      context->ClearRenderTargetView(view.Get(), zero);
    }
    ID3D11RenderTargetView *rt = view.Get();
    context->OMSetRenderTargets(1, &rt, nullptr);
    context->OMSetBlendState(nullptr, nullptr, 0xffffffff);
    D3D11_VIEWPORT viewport{0, 0, float(width / texelWords), float(height),
                            0, 1};
    context->RSSetViewports(1, &viewport);
    context->RSSetState(raster.Get());
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetShader(vertex.Get(), nullptr, 0);
    context->PSSetShader(fragment.Get(), nullptr, 0);
    ID3D11Buffer *cb = uniform.Get();
    context->PSSetConstantBuffers(gather ? 13 : 0, 1, &cb);
    context->Draw(3, 0);
    context->CopyResource(staging.Get(), target.Get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    verify(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped));
    std::vector<uint8_t> result(width * height * 4);
    for (uint32_t row = 0; row < height; ++row)
      std::memcpy(result.data() + size_t(row) * width * 4,
                  static_cast<const uint8_t *>(mapped.pData) +
                      size_t(row) * mapped.RowPitch,
                  size_t(width) * 4);
    context->Unmap(staging.Get(), 0);
    if (transient)
      release();
    return result;
  }
};
// The resident device: one D3D11 device whose textures hold Device buffers
// between draws. Its kernels draw straight from input textures into the
// target texture, which keeps its texels where a fragment discards.
uint64_t residentBudget(ID3D11Device *device, bool hardware) {
  if (const char *setting = std::getenv("UDONCL_NATIVE_RESIDENT_BYTES")) {
    char *end = nullptr;
    unsigned long long value = std::strtoull(setting, &end, 10);
    if (!*setting || *end)
      throw std::runtime_error(
          "UDONCL_NATIVE_RESIDENT_BYTES must be a number of bytes, not '" +
          std::string(setting) + "'");
    return value;
  }
  if (!hardware)
    return UINT64_MAX;
  ComPtr<IDXGIDevice> dxgi;
  ComPtr<IDXGIAdapter> adapter;
  ComPtr<IDXGIAdapter3> adapter3;
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) ||
      FAILED(dxgi->GetAdapter(&adapter)) || FAILED(adapter.As(&adapter3)) ||
      FAILED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                            &info)))
    return UINT64_MAX;
  // What the OS lets this process use beyond what it already does.
  return info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
}
std::string mebibytes(uint64_t bytes) {
  return std::to_string(bytes / (1024 * 1024)) + " MiB";
}
class Resident;
class Texture final : public ResidentTexture {
public:
  Resident *owner;
  ComPtr<ID3D11Texture2D> texture;
  ComPtr<ID3D11RenderTargetView> target;
  ComPtr<ID3D11ShaderResourceView> view;
  uint32_t words, height, texel;
  uint64_t size;
  Texture(Resident *device, uint32_t w, uint32_t h, uint32_t t, uint64_t bytes)
      : owner(device), words(w), height(h), texel(t), size(bytes) {}
  ~Texture() override;
  uint32_t width() const override { return words; }
  uint32_t rows() const override { return height; }
  uint32_t texelWords() const override { return texel; }
};
class Kernel final : public ResidentKernel {
public:
  ComPtr<ID3D11PixelShader> fragment;
  uint32_t width, height, inputCount, texelWords;
};
// Calls `segment(word, x, y, words)` for each piece of the word range
// [first, first + count) that stays in one row of a `width`-word texture.
template <typename Segment>
void rowSegments(size_t first, size_t count, uint32_t width, Segment segment) {
  while (count) {
    size_t x = first % width, y = first / width;
    size_t words = std::min<size_t>(count, width - x);
    segment(first, uint32_t(x), uint32_t(y), words);
    first += words;
    count -= words;
  }
}
class Resident final : public ResidentDevice {
  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> context;
  ComPtr<ID3D11VertexShader> vertex;
  ComPtr<ID3D11Buffer> uniform;
  ComPtr<ID3D11RasterizerState> raster;
  std::string name;
  uint64_t limit = UINT64_MAX, used = 0;
  bool onHardware = false;
  void verify(HRESULT result) const { check(result, device.Get()); }
  static Texture &cast(ResidentTexture &texture) {
    return static_cast<Texture &>(texture);
  }
  void requireAligned(const Texture &texture, size_t first, size_t count,
                      const char *what) const {
    if (first % texture.texel || count % texture.texel ||
        first + count > size_t(texture.words) * texture.height)
      throw std::runtime_error(std::string("resident ") + what +
                               " outside its texture or not texel aligned");
  }
  void unbind() {
    ID3D11ShaderResourceView *nullViews[15]{};
    context->PSSetShaderResources(0, 15, nullViews);
    context->OMSetRenderTargets(0, nullptr, nullptr);
  }

public:
  Resident() {
    Device opened = openDevice();
    device = opened.device;
    context = opened.context;
    name = opened.name;
    onHardware = opened.shared;
    limit = residentBudget(device.Get(), onHardware);
    auto triangle = compile(
        "float4 vert(uint id : SV_VertexID) : SV_Position { return float4(id "
        "== 2 ? 3.0 : -1.0, id == 1 ? 3.0 : -1.0, 0.0, 1.0); }",
        "vert", "vs_5_0");
    verify(device->CreateVertexShader(triangle->GetBufferPointer(),
                                      triangle->GetBufferSize(), nullptr,
                                      &vertex));
    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = 64;
    buffer.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    verify(device->CreateBuffer(&buffer, nullptr, &uniform));
    D3D11_RASTERIZER_DESC rasterDesc{};
    rasterDesc.FillMode = D3D11_FILL_SOLID;
    rasterDesc.CullMode = D3D11_CULL_NONE;
    rasterDesc.DepthClipEnable = TRUE;
    verify(device->CreateRasterizerState(&rasterDesc, &raster));
  }
  ~Resident() override { unbind(); }
  void released(uint64_t bytes) { used -= bytes; }
  std::string deviceName() const override { return name; }
  bool hardware() const override { return onHardware; }
  uint64_t bytes() const override { return used; }
  uint64_t budget() const override { return limit; }
  std::unique_ptr<ResidentTexture> create(uint32_t width, uint32_t rows,
                                          uint32_t texelWords) override {
    if ((texelWords != 1 && texelWords != 4) || !width || !rows ||
        width % texelWords ||
        width / texelWords > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION ||
        rows > D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION)
      throw std::runtime_error("resident buffer of " + std::to_string(width) +
                               " x " + std::to_string(rows) +
                               " words exceeds a D3D11 texture");
    uint64_t size = uint64_t(width) * rows * 4;
    if (size > limit || used > limit - size)
      throw std::runtime_error(
          "resident Device buffers need " + mebibytes(used + size) +
          " (a new " + mebibytes(size) + " buffer on top of " +
          mebibytes(used) + "), more than the " + mebibytes(limit) +
          " budget of " + name +
          "; the session's buffer plan does not fit in video memory "
          "(UDONCL_NATIVE_RESIDENT_BYTES sets the budget)");
    auto result =
        std::make_unique<Texture>(this, width, rows, texelWords, size);
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = width / texelWords;
    desc.Height = rows;
    desc.MipLevels = desc.ArraySize = 1;
    desc.Format = texelWords == 4 ? DXGI_FORMAT_R32G32B32A32_FLOAT
                                  : DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    verify(device->CreateTexture2D(&desc, nullptr, &result->texture));
    verify(device->CreateRenderTargetView(result->texture.Get(), nullptr,
                                          &result->target));
    verify(device->CreateShaderResourceView(result->texture.Get(), nullptr,
                                            &result->view));
    used += size;
    return result;
  }
  void write(ResidentTexture &handle, size_t first,
             std::span<const uint8_t> bytes) override {
    Texture &texture = cast(handle);
    size_t count = bytes.size() / 4;
    requireAligned(texture, first, count, "write");
    unbind();
    uint32_t texel = texture.texel;
    // Whole rows go in one update; a partial row in its own.
    while (count) {
      size_t x = first % texture.words, y = first / texture.words;
      size_t rows = x == 0 ? count / texture.words : 0;
      size_t words = rows ? rows * texture.words
                          : std::min<size_t>(count, texture.words - x);
      D3D11_BOX box{UINT(x / texel),
                    UINT(y),
                    0,
                    UINT((x + (rows ? texture.words : words)) / texel),
                    UINT(y + (rows ? rows : 1)),
                    1};
      context->UpdateSubresource(texture.texture.Get(), 0, &box,
                                 bytes.data() + (bytes.size() / 4 - count) * 4,
                                 texture.words * 4, 0);
      first += words;
      count -= words;
    }
  }
  void read(ResidentTexture &handle, size_t first,
            std::span<uint8_t> bytes) override {
    Texture &texture = cast(handle);
    size_t count = bytes.size() / 4;
    requireAligned(texture, first, count, "read");
    if (!count)
      return;
    unbind();
    uint32_t firstRow = uint32_t(first / texture.words);
    uint32_t lastRow = uint32_t((first + count - 1) / texture.words);
    D3D11_TEXTURE2D_DESC desc{};
    texture.texture->GetDesc(&desc);
    desc.Height = lastRow - firstRow + 1;
    desc.BindFlags = 0;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    verify(device->CreateTexture2D(&desc, nullptr, &staging));
    D3D11_BOX box{0, firstRow, 0, desc.Width, lastRow + 1, 1};
    context->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0,
                                   texture.texture.Get(), 0, &box);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    verify(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped));
    rowSegments(first, count, texture.words,
                [&](size_t word, uint32_t x, uint32_t y, size_t words) {
                  std::memcpy(bytes.data() + (word - first) * 4,
                              static_cast<const uint8_t *>(mapped.pData) +
                                  size_t(y - firstRow) * mapped.RowPitch +
                                  size_t(x) * 4,
                              words * 4);
                });
    context->Unmap(staging.Get(), 0);
  }
  void copy(ResidentTexture &sourceHandle, size_t sourceWord,
            ResidentTexture &destinationHandle, size_t destinationWord,
            size_t count) override {
    Texture &source = cast(sourceHandle),
            &destination = cast(destinationHandle);
    if (source.words != destination.words || source.texel != destination.texel)
      throw std::runtime_error("resident copy between texture layouts");
    requireAligned(source, sourceWord, count, "copy source");
    requireAligned(destination, destinationWord, count, "copy destination");
    if (!count)
      return;
    unbind();
    ID3D11Texture2D *from = source.texture.Get();
    ComPtr<ID3D11Texture2D> temporary;
    if (&source == &destination) {
      // A copy within one texture goes through a copy of it, so an
      // overlapping range reads the words from before the copy.
      D3D11_TEXTURE2D_DESC desc{};
      source.texture->GetDesc(&desc);
      desc.BindFlags = 0;
      verify(device->CreateTexture2D(&desc, nullptr, &temporary));
      context->CopyResource(temporary.Get(), from);
      from = temporary.Get();
    }
    uint32_t width = source.words, texel = source.texel;
    // Each piece stays in one row of both textures.
    while (count) {
      size_t sx = sourceWord % width, dx = destinationWord % width;
      size_t words = std::min({count, width - sx, width - dx});
      D3D11_BOX box{
          UINT(sx / texel),           UINT(sourceWord / width),     0,
          UINT((sx + words) / texel), UINT(sourceWord / width + 1), 1};
      context->CopySubresourceRegion(
          destination.texture.Get(), 0, UINT(dx / texel),
          UINT(destinationWord / width), 0, from, 0, &box);
      sourceWord += words;
      destinationWord += words;
      count -= words;
    }
  }
  std::unique_ptr<ResidentKernel> kernel(const std::string &path,
                                         uint32_t width, uint32_t height,
                                         uint32_t inputCount,
                                         uint32_t texelWords) override {
    if (!width || !height || !inputCount || inputCount > 13 ||
        (texelWords != 1 && texelWords != 4) || width % texelWords)
      throw std::runtime_error("gather extent exceeds supported profile");
    std::ifstream file(path, std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read HLSL");
    auto pixel = compile(std::string(std::istreambuf_iterator<char>(file), {}),
                         "frag", "ps_5_0");
    auto result = std::make_unique<Kernel>();
    verify(device->CreatePixelShader(pixel->GetBufferPointer(),
                                     pixel->GetBufferSize(), nullptr,
                                     &result->fragment));
    result->width = width;
    result->height = height;
    result->inputCount = inputCount;
    result->texelWords = texelWords;
    return result;
  }
  void draw(ResidentKernel &handle, std::span<ResidentTexture *const> inputs,
            ResidentTexture &targetHandle,
            std::span<const uint8_t> scalars) override {
    Kernel &kernel = static_cast<Kernel &>(handle);
    Texture &target = cast(targetHandle);
    if (inputs.size() != kernel.inputCount || scalars.size() > 64 ||
        target.texel != kernel.texelWords || target.words < kernel.width)
      throw std::runtime_error("invalid resident draw");
    unbind();
    uint8_t data[64]{};
    if (!scalars.empty())
      std::memcpy(data, scalars.data(), scalars.size());
    context->UpdateSubresource(uniform.Get(), 0, nullptr, data, 0, 0);
    // An input that is the target reads a copy of it from before the draw:
    // one resource cannot be read and rendered at once.
    ComPtr<ID3D11Texture2D> before;
    ComPtr<ID3D11ShaderResourceView> beforeView;
    ID3D11ShaderResourceView *views[15]{};
    for (size_t index = 0; index < inputs.size(); ++index) {
      Texture &input = cast(*inputs[index]);
      if (input.texel != kernel.texelWords)
        throw std::runtime_error("resident input of another texel format");
      if (&input == &target) {
        if (!before) {
          D3D11_TEXTURE2D_DESC desc{};
          target.texture->GetDesc(&desc);
          desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
          verify(device->CreateTexture2D(&desc, nullptr, &before));
          context->CopyResource(before.Get(), target.texture.Get());
          verify(device->CreateShaderResourceView(before.Get(), nullptr,
                                                  &beforeView));
        }
        views[index] = beforeView.Get();
      } else {
        views[index] = input.view.Get();
      }
    }
    ID3D11RenderTargetView *rt = target.target.Get();
    context->OMSetRenderTargets(1, &rt, nullptr);
    context->PSSetShaderResources(0, UINT(inputs.size()), views);
    context->OMSetBlendState(nullptr, nullptr, 0xffffffff);
    D3D11_VIEWPORT viewport{
        0, 0, float(kernel.width / kernel.texelWords), float(kernel.height),
        0, 1};
    context->RSSetViewports(1, &viewport);
    context->RSSetState(raster.Get());
    context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    context->VSSetShader(vertex.Get(), nullptr, 0);
    context->PSSetShader(kernel.fragment.Get(), nullptr, 0);
    ID3D11Buffer *cb = uniform.Get();
    context->PSSetConstantBuffers(13, 1, &cb);
    context->Draw(3, 0);
    unbind();
  }
};
Texture::~Texture() { owner->released(size); }
} // namespace
std::unique_ptr<FragmentRenderer>
createFragmentRenderer(const std::string &shader, const std::string &) {
  return std::make_unique<Renderer>(shader);
}

std::unique_ptr<FragmentRenderer>
createGatherRenderer(const std::string &shader, const std::string &,
                     uint32_t width, uint32_t height, uint32_t inputCount,
                     uint32_t texelWords, uint32_t inputHeight,
                     const std::vector<GatherInputShape> &inputShapes) {
  if (!width || !height || uint64_t(width) * height < 1 || !inputCount)
    throw std::runtime_error("invalid gather extent");
  if (!inputShapes.empty())
    throw std::runtime_error(
        "Independent input textures require resident D3D11");
  return std::make_unique<Renderer>(shader, width, height, inputCount,
                                    texelWords, inputHeight);
}

std::unique_ptr<ResidentDevice> createResidentDevice() {
  return std::make_unique<Resident>();
}
