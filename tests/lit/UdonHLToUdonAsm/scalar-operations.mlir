// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each %S/../../unity/Inputs/scalar.mlir > %t
// RUN: %FileCheck %s --check-prefix=CHECK '--implicit-check-not=func.func' '--implicit-check-not=arith.' < %t
// RUN: %vrc-translate --emit-udon-assembly %t -o %t.uasm
// RUN: %FileCheck %s --check-prefix=ASM < %t.uasm

// CHECK-DAG: udonasm.stage = "scalar-v1"
// CHECK-DAG: udonasm.push "__0_arg0__param"
// CHECK-DAG: udonasm.push "__0_arg1__param"
// CHECK-DAG: SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32
// CHECK-DAG: SystemSingle.__op_Multiplication__SystemSingle_SystemSingle__SystemSingle
// CHECK-DAG: SystemInt32.__op_LessThan__SystemInt32_SystemInt32__SystemBoolean
// CHECK-DAG: SystemSingle.__op_LessThan__SystemSingle_SystemSingle__SystemBoolean
// CHECK-DAG: SystemSingleArray.__Get__SystemInt32__SystemSingle
// CHECK-DAG: SystemSingleArray.__Set__SystemInt32_SystemSingle__SystemVoid
// CHECK-DAG: udonasm.jump_if_false
// CHECK-DAG: udonasm.jump 4294967292

// ASM-DAG: .data_start
// ASM-DAG: __0_arg0__param: %SystemInt32, null
// ASM-DAG: .export __0_add
// ASM-DAG: __0_add:
// ASM-DAG: EXTERN, "SystemInt32.__op_Addition__SystemInt32_SystemInt32__SystemInt32"
// ASM-DAG: .export __0_scale
// ASM-DAG: .export __0_sum_to
// ASM-DAG: .export __0_phase
// ASM-DAG: .export __0_array_sum
// ASM-DAG: __4_arg0__param: %SystemSingleArray, null
// ASM-DAG: __2_arg1__param: %SystemSingleArray, null
// ASM-DAG: JUMP, 0xFFFFFFFC
// ASM-DAG: .code_end
