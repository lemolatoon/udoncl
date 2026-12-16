// RUN: %vrc-opt --vrc-lower-udonhl-to-udonasm --verify-each --verify-diagnostics %s

module {
  func.func @run() attributes {
    vrc.export_id = 1 : i32,
    vrc.parameter_names = [],
    vrc.public_name = "Run"
  } {
    func.call @recurse() : () -> ()
    return
  }
  // expected-error@+1 {{recursive internal Udon call graph has no static slot plan}}
  func.func private @recurse() {
    func.call @recurse() : () -> ()
    return
  }
}
