#ifndef VRC_ABI_ASYNCDEVICEWORK_H
#define VRC_ABI_ASYNCDEVICEWORK_H

namespace vrc {
inline constexpr char kTrackIssuedDeviceWorkAttr[] =
    "vrc.track_issued_device_work";
inline constexpr char kIssuedDeviceWorkAttr[] = "vrc.issued_device_work";
inline constexpr char kIssuedDeviceWorkSlot[] = "__udoncl_issued_device_work";
inline constexpr char kIssuedDeviceWorkActiveSlot[] =
    "__udoncl_issued_device_work_active";
inline constexpr int kDeviceUploadPatchWords = 32;
} // namespace vrc

#endif
