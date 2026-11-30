// The eligibility rule of the typed heaps
// (docs/architecture/host-typed-heaps.md): whether every use of every address
// of a Host object is traced and is a typed access. vrc-place-host-objects
// places the objects for which it holds; vrc-replace-once-host-allocations
// replaces a once-allocation with a static object only when it holds for that
// object; vrc-specialize-host-object-arguments clones a function only where
// the placement of its clones places an object.

#ifndef VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H
#define VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H

#include "VRC/Analysis/HostPointsTo.h"

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <string>
#include <vector>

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

/// Names every alloca `vrc.object_name = "<function>:alloca<n>"` by its
/// position in its function, as vrc-place-host-objects does first.
void nameHostAllocas(mlir::ModuleOp module);

/// What vrc-place-host-objects decides for an object it may place: an
/// internal global of address space 0 that is no Udon variable, or an
/// alloca.
struct HostObjectDecision {
  HostMemoryObject *object = nullptr;
  /// The symbol of a global, the `vrc.object_name` of an alloca.
  std::string name;
  /// Why it stays in the raw heap; empty when it is placed.
  std::string reason;
};

/// The decisions of vrc-place-host-objects for `module`, whose allocas are
/// named (nameHostAllocas), from `analysis` of it, without placing anything.
std::vector<HostObjectDecision>
decideHostObjectPlacement(mlir::ModuleOp module, const HostPointsTo &analysis);

} // namespace vrc

#endif // VRC_CONVERSION_HOSTOBJECTELIGIBILITY_H
