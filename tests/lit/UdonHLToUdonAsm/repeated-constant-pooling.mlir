// RUN: %python %S/Inputs/repeated-constant-pooling.py | %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=__vrc_return_address_high' '--implicit-check-not=__vrc_return_address_byte' '--implicit-check-not=__vrc_return_address_shifted' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK-DAG: key_id = "SystemInt32:0x208"{{.*}}placement = "resident_shared"{{.*}}use_count = 2 : i64
// CHECK1-COUNT-1: initial = "520"
// CHECK1-NOT: initial = "520"
