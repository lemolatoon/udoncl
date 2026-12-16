// RUN: %vrc-opt --vrc-discover-host-rematerialization --vrc-allocate-host-storage --vrc-analyze-host-storage %s | %FileCheck %s

// The simultaneously used integer results occupy separate writable colors.
// The float result uses its own color space and can reuse the integer number.
// CHECK: vrc.host_direct_color_allocations = [
// CHECK-SAME: color = [[#INTEGER:]] : i32, physical_type = "SystemInt32"{{[^}]*}}value_id = "function:live:region:0:block:0:operation:0:result:0"
// CHECK-SAME: color = [[#INTEGER+1]] : i32, physical_type = "SystemInt32"{{[^}]*}}value_id = "function:live:region:0:block:0:operation:1:result:0"
// CHECK-SAME: color = [[#INTEGER]] : i32, physical_type = "SystemSingle"{{[^}]*}}value_id = "function:live:region:0:block:0:operation:2:result:0"
// CHECK-SAME: vrc.host_writable_extents = [{extent = 4 : i32, physical_type = "SystemInt32", storage_domain = "writable"}, {extent = 3 : i32, physical_type = "SystemSingle", storage_domain = "writable"}]

module {
  func.func private @consume(i32, i32, f32)
  func.func @live(%left: i32, %right: i32, %x: f32, %y: f32) {
    %sum = arith.addi %left, %right : i32
    %difference = arith.subi %left, %right : i32
    %scaled = arith.mulf %x, %y : f32
    func.call @consume(%sum, %difference, %scaled) : (i32, i32, f32) -> ()
    return
  }
}
