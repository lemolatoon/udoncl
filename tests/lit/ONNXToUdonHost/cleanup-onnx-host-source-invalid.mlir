// RUN: %vrc-opt --udoncl-cleanup-onnx-host-source --allow-unregistered-dialect --verify-diagnostics --split-input-file %s

// expected-error @below {{ONNX Host source cleanup requires finalization}}
module {
}

// -----

// expected-error @below {{ONNX Host source has already been cleaned}}
module attributes {
  udoncl.onnx_host_finalized,
  udoncl.onnx_host_source_cleaned
} {
}

// -----

module attributes {udoncl.onnx_host_finalized} {
  // expected-error @below {{ONNX Host source symbol remains referenced by func.call in @retained}}
  func.func private @main_graph()
  func.func @retained() {
    func.call @main_graph() : () -> ()
    return
  }
}

// -----

module attributes {udoncl.onnx_host_finalized} {
  // expected-error @below {{ONNX Host source symbol remains referenced by func.func}}
  func.func private @main_graph()
  func.func private @retained() attributes {test.reference = @main_graph::@nested}
}

// -----

module attributes {udoncl.onnx_host_finalized} {
  // expected-error @below {{cannot prove ONNX Host source symbol uses}}
  func.func private @main_graph()
  "test.potential_symbol_table"() ({}) : () -> ()
}
