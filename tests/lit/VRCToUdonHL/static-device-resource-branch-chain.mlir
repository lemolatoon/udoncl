// RUN: %python %S/Inputs/conditional-release-chain.py | %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance > %t
// RUN: %python %S/Inputs/conditional-release-chain.py --checks > %t.checks
// RUN: %FileCheck %t.checks < %t
// RUN: %FileCheck %s --check-prefix=COUNT < %t

// COUNT-COUNT-192: call @clReleaseMemObject({{.*}}resource_ids = [{{[0-9]+}} : i32]
// COUNT-NOT: call @clReleaseMemObject(
