// RUN: %vrc-opt --vrc-lower-host-to-native --split-input-file --verify-diagnostics %s

func.func @forged(%bits: i32) -> !udonhl.ptr<200> {
  // expected-error @below {{Native Host object references can only be created from null or typed object operations}}
  %value = "udonhl.inttoptr"(%bits) : (i32) -> !udonhl.ptr<200>
  return %value : !udonhl.ptr<200>
}

// -----

// expected-error @below {{Native Host object slot has an observable byte address or a retyped access}}
"udonhl.global"() <{alignment = 4 : i64, initial_value = 0 : i32, linkage = "internal", storage_type = !udonhl.ptr<200>, sym_name = "message"}> : () -> ()

func.func @expose() -> !udonhl.ptr<0> {
  %slot = udonhl.address_of @message : !udonhl.ptr<0>
  return %slot : !udonhl.ptr<0>
}

// -----

func.func private @foreign(!udonhl.ptr<201>)

func.func @send(%array: !udonhl.ptr<201>) {
  // expected-error @below {{unsupported use of a Native Host object reference}}
  func.call @foreign(%array) : (!udonhl.ptr<201>) -> ()
  return
}
