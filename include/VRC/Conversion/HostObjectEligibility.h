// The eligibility rule of the typed heaps
// (docs/architecture/host-typed-heaps.md): whether every use of every address
// of a Host object is traced and is a typed access. vrc-place-host-objects
// places the objects for which it holds; vrc-replace-once-host-allocations
// replaces a once-allocation with a static object only when it holds for that
// object.

#ifndef VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H
#define VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H

#include "VRC/Analysis/HostPointsTo.h"

#include <cstdint>
#include <string>

namespace vrc {

/// The reason of the most specific use of an address of `object` that is
/// neither an access nor a flow the analysis follows, or `clobbered` or
/// `address_exposed`, or empty.
std::string hostObjectUseReason(const HostMemoryObject &object);

/// Why the accesses of `object`, of `bytes` bytes, are neither those of a
/// Byte heap object nor typed accesses of partial structs, or empty.
std::string hostObjectAccessReason(const HostPointsTo &analysis,
                                   const HostMemoryObject &object,
                                   uint64_t bytes);

} // namespace vrc

#endif // VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H
