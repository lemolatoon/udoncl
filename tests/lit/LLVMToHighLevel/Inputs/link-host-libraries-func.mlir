// Recovered (func dialect + UdonHL) host library for
// link-host-libraries-func.mlir (not a test itself).
module {
  // Statics: @table is reached only through the relocation of @table_ptr.
  "udonhl.global"() <{sym_name = "table", storage_type = i32, initial_value = 7 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64}> : () -> ()
  "udonhl.global"() <{sym_name = "table_ptr", storage_type = !udonhl.ptr<0>, initial_value = 0 : i32, linkage = "internal", address_space = 0 : i32, alignment = 4 : i64, relocations = [{addend = 0 : i32, offset = 0 : i32, symbol = @table}]}> : () -> ()

  func.func @lookup() -> !udonhl.ptr<0> {
    %p = udonhl.address_of @table_ptr : !udonhl.ptr<0>
    return %p : !udonhl.ptr<0>
  }
  func.func @abs(%x: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %negative = arith.cmpi slt, %x, %zero : i32
    %negated = arith.subi %zero, %x : i32
    %r = arith.select %negative, %negated, %x : i32
    return %r : i32
  }
  func.func @twice_abs(%x: i32) -> i32 {
    %a = udonhl.call @abs(%x) {call_policy = #udonhl<call_policy normal>} : (i32) -> i32
    %r = arith.addi %a, %a : i32
    return %r : i32
  }
  func.func @unused_recovered() -> i32 {
    %zero = arith.constant 0 : i32
    return %zero : i32
  }
}
