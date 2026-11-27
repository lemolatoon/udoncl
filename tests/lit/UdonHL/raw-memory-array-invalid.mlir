// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

// The raw heap is an int array, and only a raw C pointer has a word of it.

func.func @string_heap() -> !udonhl.ptr<200> {
  // expected-error @+1 {{object has the wrong address space}}
  %heap = udonhl.raw_memory_array : !udonhl.ptr<200>
  return %heap : !udonhl.ptr<200>
}

// -----

func.func @object_word(%array: !udonhl.ptr<201>) -> i32 {
  // expected-error @+1 {{pointer must be a raw C pointer (address space 0)}}
  %index = udonhl.raw_word_index %array : !udonhl.ptr<201>
  return %index : i32
}
