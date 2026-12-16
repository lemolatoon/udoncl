// RUN: %vrc-opt --vrc-discover-static-device-resources --vrc-propagate-device-resource-provenance --split-input-file --verify-diagnostics %s

module {
  func.func private @clCreateBuffer() -> !udonhl.ptr<0>

  func.func @RejectOrderedResourceComparison() attributes {udoncl.export} {
    %zero = arith.constant 0 : i32
    %resource = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    %address = "udonhl.ptrtoint"(%resource) : (!udonhl.ptr<0>) -> i32
    // expected-error@+1 {{unsupported operation consumes a static device resource: arith.cmpi in @RejectOrderedResourceComparison}}
    %ordered = arith.cmpi ult, %address, %zero : i32
    return
  }
}
