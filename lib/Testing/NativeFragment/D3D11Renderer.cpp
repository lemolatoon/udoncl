#include "Renderer.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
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
ComPtr<ID3DBlob> compile(const std::string &source, const char *entry,
                         const char *target) {
  ComPtr<ID3DBlob> code, errors;
  HRESULT result = D3DCompile(
      source.data(), source.size(), nullptr, nullptr, nullptr, entry, target,
      D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_IEEE_STRICTNESS, 0, &code,
      &errors);
  if (FAILED(result))
    throw std::runtime_error(
        errors
            ? std::string(static_cast<const char *>(errors->GetBufferPointer()),
                          errors->GetBufferSize())
            : "HLSL compilation failed");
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
} // namespace
std::unique_ptr<FragmentRenderer>
createFragmentRenderer(const std::string &shader, const std::string &) {
  return std::make_unique<Renderer>(shader);
}

std::unique_ptr<FragmentRenderer>
createGatherRenderer(const std::string &shader, const std::string &,
                     uint32_t width, uint32_t height, uint32_t inputCount,
                     uint32_t texelWords, uint32_t inputHeight) {
  if (!width || !height || uint64_t(width) * height < 1 || !inputCount)
    throw std::runtime_error("invalid gather extent");
  return std::make_unique<Renderer>(shader, width, height, inputCount,
                                    texelWords, inputHeight);
}
