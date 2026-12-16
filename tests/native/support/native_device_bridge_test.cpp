#include "Arena.h"
#include "Device.h"
#include "DeviceArtifact.h"
#include "DeviceTest.h"

#include "mlir/ExecutionEngine/AsyncRuntime.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

namespace udoncl::testing {
namespace {

class DeviceBridgeTest : public DeviceTest {
protected:
  void TearDown() override { udonclNativeDeviceClose(); }

  void Open(const char *mode, const char *staticTensors = "[]") {
    const auto path = outputDirectory() / "manifest.json";
    std::ofstream(path) << "{\"native_mode\":\"" << mode
                        << "\",\"device\":{\"kernels\":[]},\"static_tensors\":"
                        << staticTensors << '}';
    ASSERT_EQ(udonclNativeDeviceOpen(outputDirectory().u8string().c_str()), 0);
    const std::array<unsigned char, 64> image{};
    ASSERT_EQ(__vrc_native_host_reset(image.data(), image.size()), 0);
  }
};

TEST_F(DeviceBridgeTest, TransfersLogicalBytesInSubmissionOrder) {
  ASSERT_NO_FATAL_FAILURE(Open("async"));
  const uint32_t original = __vrc_native_device_allocate(21, 13);
  const uint32_t copy = __vrc_native_device_allocate(22, 13);
  ASSERT_NE(original, 0);
  ASSERT_NE(copy, 0);
  ASSERT_NE(original, copy);

  __vrc_native_host_store(8, 0x44332211, 4, 4);
  const int32_t upload = __vrc_native_device_upload(original, 0, 4, 8);
  ASSERT_GT(upload, 0);
  __vrc_native_host_store(8, 0xffffffff, 4, 4);
  const int32_t copied = __vrc_native_device_copy(original, copy, 1, 1, 3);
  ASSERT_GT(copied, 0);
  __vrc_native_host_store(12, 0xab, 1, 1);
  const int32_t filled = __vrc_native_device_fill(copy, 4, 9, 12, 1);
  ASSERT_GT(filled, 0);
  const int32_t readback = __vrc_native_device_readback(copy, 0, 13, 16);
  ASSERT_GT(readback, 0);
  EXPECT_EQ(__vrc_native_device_wait(readback), 0);
  EXPECT_EQ(__vrc_native_device_wait(upload), 0);
  EXPECT_EQ(__vrc_native_device_wait(copied), 0);
  EXPECT_EQ(__vrc_native_device_wait(filled), 0);
  EXPECT_EQ(__vrc_native_host_load(16, 4, 4), 0x44332200);
  EXPECT_EQ(__vrc_native_host_load(20, 8, 4), 0xabababababababab);
  EXPECT_EQ(__vrc_native_host_load(28, 1, 1), 0xab);

  EXPECT_LT(__vrc_native_device_wait(
                __vrc_native_device_readback(copy, UINT32_MAX, 4, 16)),
            0);
  EXPECT_LT(__vrc_native_device_upload(original, 0, 4, UINT32_MAX), 0);
  EXPECT_EQ(__vrc_native_device_wait(__vrc_native_device_release(original)), 0);
  EXPECT_LT(__vrc_native_device_wait(
                __vrc_native_device_readback(original, 0, 4, 16)),
            0);
}

TEST_F(DeviceBridgeTest, ConsumesAnAsyncTicketExactlyOnce) {
  ASSERT_NO_FATAL_FAILURE(Open("async"));
  const int32_t ticket = __vrc_native_device_release(0x7777);
  ASSERT_GT(ticket, 0);
  using namespace mlir::runtime;
  auto *completion =
      static_cast<AsyncValue *>(__vrc_native_device_async(ticket));
  ASSERT_NE(completion, nullptr);
  mlirAsyncRuntimeAwaitValue(completion);
  int32_t status = 0;
  std::memcpy(&status, mlirAsyncRuntimeGetValueStorage(completion),
              sizeof(status));
  EXPECT_EQ(status, -38);
  mlirAsyncRuntimeDropRef(completion, 1);
  EXPECT_EQ(__vrc_native_device_wait(ticket), -58);
}

TEST_F(DeviceBridgeTest, KeepsSequenceScratchPrivateToItsDevice) {
  ASSERT_NO_FATAL_FAILURE(Open("sync"));
  const auto token = __vrc_native_device_sequence_scratch(42, 24);
  ASSERT_NE(token, 0);
  EXPECT_EQ(__vrc_native_device_sequence_scratch(42, 24), token);
  EXPECT_EQ(__vrc_native_device_sequence_scratch(42, 28), 0);
  EXPECT_NE(__vrc_native_device_sequence_scratch(43, 24), token);
  EXPECT_NE(__vrc_native_device_allocate(42, 24), token);
  udonclNativeDeviceClose();
  ASSERT_NO_FATAL_FAILURE(Open("sync"));
  EXPECT_NE(__vrc_native_device_sequence_scratch(42, 28), 0);
}

TEST_F(DeviceBridgeTest, PreservesReadOnlyStaticTensorBytes) {
  const auto payload = outputDirectory() / "tensor.bin";
  std::ofstream(payload, std::ios::binary).write("\x12\x34\x56\x78", 4);
  ASSERT_NO_FATAL_FAILURE(
      Open("sync", R"([{"id":0,"path":"tensor.bin","byte_length":4}])"));
  EXPECT_EQ(__vrc_native_device_readback(UINT32_MAX, 0, 4, 8), 0);
  EXPECT_EQ(__vrc_native_host_load(8, 4, 4), 0x78563412);
  EXPECT_LT(__vrc_native_device_upload(UINT32_MAX, 0, 4, 8), 0);
  EXPECT_LT(__vrc_native_device_release(UINT32_MAX), 0);
}

TEST_F(DeviceBridgeTest, ResolvesOnlyInRangeLogicalWordCounts) {
  using namespace vrc::native_host;
  KernelArgument arg{KernelArgument::Input, 64, BufferWordLimit{{0}, 1, {2}}};
  EXPECT_EQ(requiredBufferBytes(arg, {7, 4, 3}), 24);
  EXPECT_EQ(requiredBufferBytes(arg, {0, 4, 3}), 0);
  EXPECT_FALSE(requiredBufferBytes(arg, {UINT32_MAX, 4, 3}));
  EXPECT_FALSE(requiredBufferBytes(arg, {7, 0, 3}));
  EXPECT_FALSE(requiredBufferBytes(arg, {7, 4, UINT32_MAX}));
  EXPECT_FALSE(requiredBufferBytes(arg, {100, 4, 3}));
  arg.wordLimit = BufferWordLimit{{0, 1, 2}, std::nullopt, {}};
  EXPECT_FALSE(requiredBufferBytes(arg, {INT32_MAX, INT32_MAX, INT32_MAX}));
  EXPECT_EQ(requiredBufferBytes(arg, {INT32_MAX, INT32_MAX, 0}), 0);
}

TEST_F(DeviceBridgeTest, ChecksPackedConvolutionExtents) {
  using namespace vrc;
  using namespace vrc::native_host;
  const auto pack = [](uint32_t low, uint32_t high) {
    return low | (high << 16);
  };
  KernelArgument input{KernelArgument::Input, 65536,
                       BufferWordLimit{{4}, 8, {6}, {}, {{7}}, {{5}}}};
  const KernelArgument filter{KernelArgument::Input, 65536,
                              BufferWordLimit{{},
                                              std::nullopt,
                                              {},
                                              {{5, PackedU16Factor::Part::Low},
                                               {7, PackedU16Factor::Part::Low},
                                               {9}}}};
  std::vector<uint32_t> packet(16);
  packet[4] = 96;
  packet[5] = pack(4, 8);
  packet[6] = 8;
  packet[7] = pack(3, 4);
  packet[8] = 4;
  packet[9] = pack(1, 1);
  EXPECT_EQ(requiredBufferBytes(input, packet), 2048);
  EXPECT_EQ(requiredBufferBytes(filter, packet), 48);
  packet[4] = 97;
  EXPECT_EQ(requiredBufferBytes(input, packet), 3072);
  packet[7] = pack(3, 0);
  EXPECT_FALSE(requiredBufferBytes(input, packet));
  packet[7] = pack(3, 4);
  packet[8] = UINT32_MAX;
  EXPECT_FALSE(requiredBufferBytes(input, packet));
  packet[8] = 4;
  packet[9] = pack(0, 1);
  EXPECT_FALSE(requiredBufferBytes(filter, packet));
  packet[9] = pack(1, 1);
  input.requiredBytes = 3072 - 4;
  EXPECT_FALSE(requiredBufferBytes(input, packet));

  const KernelArgument previous{
      KernelArgument::Input, 65536,
      BufferWordLimit{{4}, std::nullopt, {}, {}, {}, {}, 15}};
  EXPECT_EQ(requiredBufferBytes(previous, packet), 0);
  packet[15] = 0x80000000u;
  EXPECT_EQ(requiredBufferBytes(previous, packet), 0);
  packet[15] = 0x3f800000u;
  EXPECT_EQ(requiredBufferBytes(previous, packet), 388);
  packet[15] = 0x7fc00000u;
  EXPECT_EQ(requiredBufferBytes(previous, packet), 388);
  packet.pop_back();
  EXPECT_FALSE(requiredBufferBytes(previous, packet));
}

TEST_F(DeviceBridgeTest, ChecksStridedBatchAndBroadcastExtents) {
  using namespace vrc;
  using namespace vrc::native_host;
  BufferWordLimit limit{{0, 1}, std::nullopt, {}};
  limit.stridedBatch = StridedBatch{2, 3};
  const KernelArgument input{KernelArgument::Input, 320, limit};
  EXPECT_EQ(requiredBufferBytes(input, {3, 5, 3, 20}), 220);
  EXPECT_EQ(requiredBufferBytes(input, {3, 5, 3, 0}), 60);
  EXPECT_EQ(requiredBufferBytes(input, {3, 5, 2, 65}), 320);
  EXPECT_FALSE(requiredBufferBytes(input, {3, 5, 2, 66}));
  EXPECT_FALSE(requiredBufferBytes(input, {3, 5, 2, UINT32_MAX}));
  EXPECT_FALSE(requiredBufferBytes(input, {3, 5, 0, 20}));
  EXPECT_FALSE(requiredBufferBytes(input, {3, 5, UINT32_MAX, 20}));
  EXPECT_FALSE(requiredBufferBytes(input, {3, 5, 3}));
}

TEST_F(DeviceBridgeTest, AdvancesVirtualFrameOnlyAtCheckpoint) {
  ASSERT_NO_FATAL_FAILURE(Open("scheduled"));
  EXPECT_EQ(udonclNativeDeviceVirtualFrames(), 1);
  EXPECT_EQ(__vrc_native_device_wait(__vrc_native_device_flush()), 0);
  EXPECT_EQ(udonclNativeDeviceVirtualFrames(), 1);
  EXPECT_EQ(__vrc_native_device_wait(__vrc_native_device_checkpoint()), 0);
  EXPECT_EQ(udonclNativeDeviceVirtualFrames(), 2);
}

TEST_F(DeviceBridgeTest, ChecksElementwiseBroadcastInputs) {
  using namespace vrc;
  using namespace vrc::native_host;
  const auto pack = [](uint32_t low, uint32_t high) {
    return low | high << 16;
  };
  BufferWordLimit limit{{0}, std::nullopt, {}};
  limit.broadcastInput = BroadcastInput{1, 0, 6, 2, 4};
  KernelArgument input{KernelArgument::Input, 40, limit};
  std::vector<uint32_t> words{30,         2 | 4 << 6, pack(2, 5),
                              pack(1, 1), pack(1, 3), pack(2, 5)};
  EXPECT_EQ(requiredBufferBytes(input, words), 40);
  input.requiredBytes = 36;
  EXPECT_FALSE(requiredBufferBytes(input, words));
  input.requiredBytes = 40;
  words[2] = pack(2, 6);
  EXPECT_FALSE(requiredBufferBytes(input, words));
  words[2] = pack(2, 5);
  words[0] = 29;
  EXPECT_FALSE(requiredBufferBytes(input, words));
  words[0] = 30;
  words[1] = 4 << 6;
  words[2] = pack(1, 1);
  EXPECT_EQ(requiredBufferBytes(input, words), 4);
  words.pop_back();
  EXPECT_FALSE(requiredBufferBytes(input, words));
}

TEST_F(DeviceBridgeTest, ChecksRankFiveExpandInputAndOutput) {
  using namespace vrc;
  using namespace vrc::native_host;
  const auto pack = [](uint32_t low, uint32_t high) {
    return low | high << 16;
  };
  BufferWordLimit limit{{2}, std::nullopt, {}};
  limit.broadcastInput = BroadcastInput{3, 0, 0, 4, 8, 7};
  KernelArgument input{KernelArgument::Input, 65536, limit};
  std::vector<uint32_t> words{
      11, 12, 48, 5, pack(1, 2), pack(1, 3), 4, 5, pack(2, 2), pack(1, 3), 4};
  EXPECT_EQ(requiredBufferBytes(input, words), 96);
  words[6] = 5;
  EXPECT_FALSE(requiredBufferBytes(input, words));
  words[6] = 4;
  words[2] = 47;
  EXPECT_FALSE(requiredBufferBytes(input, words));
  words[2] = 48;
  words[3] = 6;
  EXPECT_FALSE(requiredBufferBytes(input, words));
  words[3] = 0;
  EXPECT_EQ(requiredBufferBytes(input, words), 4);
  words.pop_back();
  EXPECT_FALSE(requiredBufferBytes(input, words));
}

} // namespace
} // namespace udoncl::testing
