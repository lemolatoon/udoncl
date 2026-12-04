// RUN: %vrc-opt %s | %FileCheck %s
// RUN: %vrc-opt %s --emit-bytecode | %vrc-opt - | %FileCheck %s

// CHECK: "artifact.linked"
// CHECK: module @host
// CHECK: module @device
// CHECK: "artifact.package"
// CHECK: "artifact.export"
// CHECK: "artifact.model"
// CHECK: "artifact.resource"
// CHECK: "artifact.static_tensor"
// CHECK: "artifact.finalized"
// CHECK: module @host attributes
// CHECK: udonasm.nop
// CHECK: "artifact.shard"
// CHECK: "artifact.placement"
module {
  "artifact.linked"() ({
    module @host {
      func.func @main() {
        return
      }
    }
    module @device {}
    "artifact.package"() ({
      "artifact.export"() {name = "main"} : () -> ()
      "artifact.model"() {name = "encoder"} : () -> ()
      "artifact.resource"() {name = "weights", kind = "bytes", path = "data/weights.bytes", byte_length = 4 : i64} : () -> ()
      "artifact.static_tensor"() {id = 7 : i64, name = "query.weight", byte_length = 4 : i64, resource = "weights", model = "encoder", source_id = 2 : i64} : () -> ()
    }) : () -> ()
  }) : () -> ()
  "artifact.finalized"() ({
    module @host attributes {udonasm.stage = "scalar-v1", udonasm.data = [], udonasm.exports = []} {
      udonasm.nop
    }
    "artifact.package"() ({
      "artifact.static_tensor"() {id = 7 : i64, name = "query.weight", byte_length = 4 : i64} : () -> ()
      "artifact.shard"() {index = 0 : i64, path = "static-shards/shard_0000.bytes", byte_length = 4 : i64} : () -> ()
      "artifact.placement"() {tensor_id = 7 : i64, shard_index = 0 : i64, tensor_offset = 0 : i64, shard_offset = 0 : i64, byte_length = 4 : i64} : () -> ()
    }) : () -> ()
  }) : () -> ()
}
