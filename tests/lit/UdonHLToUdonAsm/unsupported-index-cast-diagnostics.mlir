// RUN: %vrc-opt --vrc-lower-host-to-udonhl --verify-each --verify-diagnostics %s

module {
  func.func @wide_index(%value: i64) -> index {
    // expected-error@+1 {{vrc-pc Host index casts support only i32 and index}}
    %index = arith.index_cast %value : i64 to index
    return %index : index
  }
}
