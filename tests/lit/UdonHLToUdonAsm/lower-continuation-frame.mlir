// RUN: %vrc-opt --pass-pipeline=builtin.module(vrc-lower-await-to-continuations,vrc-lower-udonhl-to-udonasm) --verify-each %S/../../unity/Inputs/continuation.mlir > %t
// RUN: %FileCheck %s --check-prefix=CHECK < %t
// RUN: %vrc-translate --emit-udon-assembly %t -o %t.uasm
// RUN: %FileCheck %s --check-prefix=ASM < %t.uasm

// CHECK-DAG: name = "__vrc_f6_frame_0"
// CHECK-DAG: name = "__vrc_f6_frame_0_slot_0"
// CHECK-DAG: name = "__vrc_f6_frame_0_slot_1"
// CHECK-DAG: name = "__vrc_f6_resume_0"
// CHECK-DAG: name = "__vrc_f6_resume_1"
// CHECK-DAG: SystemInt32.__op_Equality__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: udonasm.jump 4294967292

// ASM-DAG: .export __0_resume
// ASM-DAG: __vrc_f6_frame_0_slot_0: %SystemInt32, 0
// ASM-DAG: __vrc_f6_frame_0_slot_1: %SystemInt32, 0
