// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/../../unity/Inputs/async-buffer.mlir > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=name = "__vrc_f7_buffer_' < %t
// RUN: %FileCheck %s --check-prefix=CHECK1 < %t
// RUN: %vrc-translate --emit-udon-assembly %t -o %t.uasm
// RUN: %FileCheck %s --check-prefix=ASM < %t.uasm

// CHECK-DAG: name = "__udoncl_async_resume_state"
// CHECK-DAG: name = "__udoncl_async_completion_status"
// CHECK-DAG: name = "__udoncl_async_command_kind"
// CHECK-DAG: name = "__udoncl_async_command_buffer"
// CHECK-DAG: name = "__udoncl_async_command_offset"
// CHECK-DAG: name = "__udoncl_async_command_size"
// CHECK-DAG: name = "__udoncl_async_command_pointer"
// CHECK-DAG: name = "__vrc_f7_r_SystemInt32_0"
// CHECK-DAG: initial = "1", name = "__vrc_f7_upload_command"
// CHECK-DAG: initial = "2", name = "__vrc_f7_readback_command"
// CHECK-DAG: udonasm.jump 4294967292
// CHECK1-COUNT-3: udonasm.jump 4294967292
// CHECK1-NOT: udonasm.jump 4294967292

// ASM-DAG: .export transfer
// ASM-DAG: __vrc_f7_await_state_value: %SystemInt32, 0
// ASM-DAG: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
