// RUN: %python %S/Inputs/dense-buffer-selector.py | %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=name = "__udoncl_selector_buffer_1"' '--implicit-check-not=udonasm.push "__udoncl_selector_buffer_1"' '--implicit-check-not=name = "__udoncl_selector_buffer_130"' '--implicit-check-not=udonasm.push "__udoncl_selector_buffer_130"' '--implicit-check-not=name = "__udoncl_selector_buffer_260"' '--implicit-check-not=udonasm.push "__udoncl_selector_buffer_260"' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t

// CHECK-DAG: unity_buffer_id_direct_count = 260 : i64, unity_buffer_id_rematerialization_address_delta = 0 : i64, unity_buffer_id_rematerialization_attempts = 0 : i64, unity_buffer_id_rematerialized_count = 0 : i64, unity_buffer_id_rematerialized_ids = [], unity_buffer_id_requested_rematerialization_count = 0 : i64
// CHECK-DAG: name = "__udoncl_buffer_pool"
// CHECK1-COUNT-2: SystemObjectArray.__Get__SystemInt32__SystemObject
// CHECK1-NOT: SystemObjectArray.__Get__SystemInt32__SystemObject
