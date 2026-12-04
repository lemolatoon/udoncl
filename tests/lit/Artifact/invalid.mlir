// RUN: %vrc-opt %s --split-input-file --verify-diagnostics

// expected-error @+1 {{requires a named @host module}}
"artifact.linked"() ({
  module @device {}
  "artifact.package"() ({ ^bb0: }) : () -> ()
}) : () -> ()

// -----

// expected-error @+1 {{requires a finalized UdonAsm @host module}}
"artifact.finalized"() ({
  module @host {}
  "artifact.package"() ({ ^bb0: }) : () -> ()
}) : () -> ()

// -----

"artifact.linked"() ({
  module @host {}
  "artifact.package"() ({
    // expected-error @+1 {{requires a portable artifact-relative path}}
    "artifact.resource"() {name = "data", kind = "bytes", path = "data/NUL.bytes"} : () -> ()
  }) : () -> ()
}) : () -> ()

// -----

"artifact.linked"() ({
  module @host {}
  "artifact.package"() ({
    // expected-error @+1 {{requires a portable artifact-relative path}}
    "artifact.resource"() {name = "data", kind = "bytes", path = "data/../../outside"} : () -> ()
  }) : () -> ()
}) : () -> ()

// -----

"artifact.linked"() ({
  module @host {}
  // expected-error @+1 {{static tensor 0 references an unknown resource}}
  "artifact.package"() ({
    "artifact.static_tensor"() {id = 0 : i64, name = "weights", byte_length = 4 : i64, resource = "missing"} : () -> ()
  }) : () -> ()
}) : () -> ()

// -----

"artifact.linked"() ({
  module @host {}
  "artifact.package"() ({
    // expected-error @+1 {{requires a finalized artifact}}
    "artifact.shard"() {index = 0 : i64, path = "static-shards/shard_0000.bytes", byte_length = 4 : i64} : () -> ()
  }) : () -> ()
}) : () -> ()

// -----

"artifact.finalized"() ({
  module @host attributes {udonasm.stage = "scalar-v1", udonasm.data = [], udonasm.exports = []} {}
  // expected-error @+1 {{placements must cover shard 0 without gaps or overlap}}
  "artifact.package"() ({
    "artifact.static_tensor"() {id = 0 : i64, name = "weights", byte_length = 4 : i64} : () -> ()
    "artifact.shard"() {index = 0 : i64, path = "static-shards/shard_0000.bytes", byte_length = 4 : i64} : () -> ()
    "artifact.placement"() {tensor_id = 0 : i64, shard_index = 0 : i64, tensor_offset = 0 : i64, shard_offset = 1 : i64, byte_length = 3 : i64} : () -> ()
  }) : () -> ()
}) : () -> ()
