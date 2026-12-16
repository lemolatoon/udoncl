// RUN: %vrc-opt --vrc-lower-host-to-async --split-input-file --verify-diagnostics %s

// Reject a recursive call graph.
// expected-error@+1 {{recursive may-suspend Host call graph is not supported: recursive}}
module {
  func.func private @recursive(%event: !vrc.event) attributes {
    vrc.async_effect = "may_suspend"
  } {
    func.call @recursive(%event) : (!vrc.event) -> ()
    return
  }
}

// -----

// Reject async.execute.
module {
  func.func @unsupported() {
    // expected-error@+1 {{async.execute is not supported by the structured Udon Host model}}
    %token = async.execute {
      async.yield
    }
    async.await %token : !async.token
    return
  }
}
