// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

module {
  // expected-error@+1 {{assembler identifier}}
  udonasm.push ""
}

// -----

module {
  // expected-error@+1 {{assembler identifier}}
  udonasm.push "bad slot"
}

// -----

module {
  // expected-error@+1 {{assembler identifier}}
  udonasm.jump_indirect "bad-slot"
}

// -----

module {
  // expected-error@+1 {{aligned u32}}
  udonasm.jump -4
}

// -----

module {
  // expected-error@+1 {{aligned u32}}
  udonasm.jump 3
}

// -----

module {
  // expected-error@+1 {{aligned u32}}
  udonasm.jump 4294967296
}

// -----

module {
  // expected-error@+1 {{sentinel}}
  udonasm.jump_if_false 4294967292
}

// -----

module {
  // expected-error@+1 {{u32 annotation}}
  udonasm.annotation -1
}

// -----

module {
  // expected-error@+1 {{u32 annotation}}
  udonasm.annotation 4294967296
}

// -----

module {
  // expected-error@+1 {{extern signature}}
  udonasm.extern ""
}

// -----

module {
  // expected-error@+1 {{unknown}}
  udonasm.call
}

// -----

module {
  // expected-error@+1 {{slot}}
  "udonasm.push"() : () -> ()
}

// -----

module {
  // expected-error@+1 {{zero results}}
  "udonasm.copy"() : () -> i32
}
