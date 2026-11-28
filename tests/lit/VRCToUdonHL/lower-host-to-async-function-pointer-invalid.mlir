// RUN: %vrc-opt --split-input-file --verify-diagnostics --vrc-lower-host-to-async %s

// A function pointer (vrc.function_id) to a function that may suspend: a
// dispatcher would make every indirect call of its signature a suspension.

// expected-error @below {{cannot take the address of may-suspend Host function 'wait': a function that waits for Device work cannot be called through a pointer}}
func.func private @wait() attributes {vrc.async_effect = "may_suspend", vrc.function_id = 1 : i32} {
  return
}

// -----

// The same for a function that may suspend because it calls one.
func.func private @wait() attributes {vrc.async_effect = "may_suspend"} {
  return
}
// expected-error @below {{cannot take the address of may-suspend Host function 'outer': a function that waits for Device work cannot be called through a pointer}}
func.func private @outer() attributes {vrc.function_id = 2 : i32} {
  call @wait() : () -> ()
  return
}
