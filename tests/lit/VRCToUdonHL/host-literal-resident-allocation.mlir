// RUN: %python %S/Inputs/resident-literal-inventory.py | %vrc-opt --vrc-allocate-host-literal-storage > %t
// RUN: %python %S/Inputs/resident-literal-inventory.py --checks > %t.checks
// RUN: %FileCheck %t.checks < %t
// RUN: %FileCheck %s < %t

// Each physical type starts its own resident color space. Unsupported
// source keys remain in the inventory but have no allocated color.
// CHECK: vrc.host_literal_allocations =
// CHECK-NOT: {{color = [0-9]+ : i32,[^{}]*key_id = "unsupported}}
// CHECK: vrc.host_literal_keys =
