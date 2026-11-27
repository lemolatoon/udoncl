// RUN: %vrc-opt --vrc-link-host-libraries="libraries=%/S/Inputs/link-host-libraries-func.mlir" %s | %FileCheck %s --implicit-check-not=unused_recovered --implicit-check-not="func.func private @twice_abs(i32)" --implicit-check-not="func.func private @lookup()"
// RUN: %vrc-opt --emit-bytecode %/S/Inputs/link-host-libraries-func.mlir -o %/t.mlirbc
// RUN: %vrc-opt --vrc-link-host-libraries="libraries=%/t.mlirbc" %s | %FileCheck %s --implicit-check-not=unused_recovered --implicit-check-not="func.func private @twice_abs(i32)" --implicit-check-not="func.func private @lookup()"

// The linker is dialect-agnostic: func.call, udonhl.call, udonhl.address_of
// and the relocation dictionaries of udonhl.global are references like any
// other. Pulled func.func definitions become private. The library static
// @table collides with the program global @table, so the pulled copy and the
// relocation that names it are renamed, while the program keeps its own.
// The library may also be MLIR bytecode.

// CHECK-LABEL: module {
// CHECK: "udonhl.global"() <{{{.*}}initial_value = 3 : i32{{.*}}sym_name = "table"}>
// CHECK: func.func @main(
// CHECK-NEXT: call @twice_abs(
// CHECK-NEXT: call @lookup()
// CHECK-NEXT: udonhl.address_of @table :
// CHECK: func.func private @twice_abs(
// CHECK-NEXT: udonhl.call @abs(
// CHECK: func.func private @lookup()
// CHECK-NEXT: udonhl.address_of @table_ptr :
// CHECK: func.func private @abs(
// CHECK: "udonhl.global"() <{{{.*}}linkage = "internal", relocations = [{addend = 0 : i32, offset = 0 : i32, symbol = @table_0}]{{.*}}sym_name = "table_ptr"}>
// CHECK: "udonhl.global"() <{{{.*}}initial_value = 7 : i32{{.*}}sym_name = "table_0"}>
module {
  "udonhl.global"() <{sym_name = "table", storage_type = i32, initial_value = 3 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  func.func private @twice_abs(i32) -> i32
  func.func private @lookup() -> !udonhl.ptr<0>
  func.func @main(%x: i32) -> (i32, !udonhl.ptr<0>, !udonhl.ptr<0>) {
    %a = func.call @twice_abs(%x) : (i32) -> i32
    %p = func.call @lookup() : () -> !udonhl.ptr<0>
    %q = udonhl.address_of @table : !udonhl.ptr<0>
    return %a, %p, %q : i32, !udonhl.ptr<0>, !udonhl.ptr<0>
  }
}
