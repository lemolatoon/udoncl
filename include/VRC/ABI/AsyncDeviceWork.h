#ifndef VRC_ABI_ASYNCDEVICEWORK_H
#define VRC_ABI_ASYNCDEVICEWORK_H

namespace vrc {
/// Tuple {instance, part, length} of a single externally visible enqueue.
inline constexpr char kOpenCLDispatchSequenceAttr[] =
    "vrc.opencl_dispatch_sequence";
inline constexpr unsigned kMaxOpenCLDispatchSequenceParts = 16;
inline constexpr char kTrackIssuedDeviceWorkAttr[] =
    "vrc.track_issued_device_work";
inline constexpr char kIssuedDeviceWorkAttr[] = "vrc.issued_device_work";
inline constexpr char kIssuedDeviceWorkSlot[] = "__udoncl_issued_device_work";
inline constexpr char kIssuedDeviceWorkActiveSlot[] =
    "__udoncl_issued_device_work_active";
inline constexpr int kDeviceUploadPatchWords = 32;
} // namespace vrc

#endif
