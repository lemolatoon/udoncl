// RUN: %python %S/Inputs/provenance-chain.py | %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance | %FileCheck %s

// CHECK: call @clReleaseMemObject(
// CHECK-SAME: vrc.static_device_operand_provenance
// CHECK-SAME: resource_ids = [0 : i32]
