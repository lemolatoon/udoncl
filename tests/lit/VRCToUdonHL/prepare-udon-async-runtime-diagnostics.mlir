// RUN: %vrc-opt --vrc-lower-host-to-async --async-func-to-async-runtime --vrc-prepare-udon-async-runtime --split-input-file --verify-diagnostics %s

// Reject stack allocation in a coroutine.
module {
  func.func @local_array(%event: !vrc.event) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    // expected-error@+1 {{'memref.alloca' op requires an ancestor op with AutomaticAllocationScope trait}}
    %local = memref.alloca() : memref<4xi32>
    %index = arith.constant 0 : index
    %status = vrc.await %event : (!vrc.event) -> i32
    %value = memref.load %local[%index] : memref<4xi32>
    return %value : i32
  }
}

// -----

// Reject a live memref argument.
module {
  func.func @passed_array(%event: !vrc.event,
                          %buffer: memref<4xi32>) -> i32 attributes {
    vrc.async_effect = "may_suspend"
  } {
    %index = arith.constant 0 : index
    // expected-error@+1 {{unsupported live-across-suspend value type: 'memref<4xi32>'}}
    %status = vrc.await %event : (!vrc.event) -> i32
    %value = memref.load %buffer[%index] : memref<4xi32>
    return %value : i32
  }
}

// -----

// Reject an unsupported spill type.
module {
  func.func @unsupported_spill(%event: !vrc.event, %value: f64) -> f64 attributes {
    vrc.async_effect = "may_suspend"
  } {
    // expected-error@+1 {{unsupported live-across-suspend value type: 'f64'}}
    %status = vrc.await %event : (!vrc.event) -> i32
    return %value : f64
  }
}
