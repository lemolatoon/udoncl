// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

// The units are C byte memory and the result is a System.String.

func.func @object_units(%units: !udonhl.ptr<200>, %count: i32) -> !udonhl.ptr<200> {
  // expected-error @+1 {{units must be a raw C pointer (address space 0)}}
  %text = udonhl.string_from_utf16 %units, %count : !udonhl.ptr<200> -> !udonhl.ptr<200>
  return %text : !udonhl.ptr<200>
}

// -----

func.func @array_result(%units: !udonhl.ptr<0>, %count: i32) -> !udonhl.ptr<201> {
  // expected-error @+1 {{object has the wrong address space}}
  %text = udonhl.string_from_utf16 %units, %count : !udonhl.ptr<0> -> !udonhl.ptr<201>
  return %text : !udonhl.ptr<201>
}
