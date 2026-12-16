// RUN: %vrc-opt --vrc-raise-llvm-memory --split-input-file --verify-diagnostics %s
module {
  llvm.func @dynamic(%count: i32) {
    // expected-error @below {{allocation count must be a positive static constant}}
    %a = llvm.alloca %count x i32 : (i32) -> !llvm.ptr
    llvm.return
  }
}

// -----
module {
  llvm.func @uninitialized() -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    // expected-error @below {{definite initialization is not proven}}
    %v = llvm.load %a {alignment = 4 : i64} : !llvm.ptr -> i32
    llvm.return %v : i32
  }
}

// -----
module {
  llvm.func @escape() -> i64 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    // expected-error @below {{pointer escapes or has an unsupported alias use}}
    %address = llvm.ptrtoint %a : !llvm.ptr to i64
    llvm.return %address : i64
  }
}

// -----
module {
  llvm.func @volatile() -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    // expected-error @below {{volatile and atomic accesses require explicit memory semantics}}
    %v = llvm.load volatile %a : !llvm.ptr -> i32
    llvm.return %v : i32
  }
}

// -----
module {
  llvm.func @unknown_attribute() -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    // expected-error @below {{unproven memory access attribute}}
    %v = llvm.load %a {unproven = true} : !llvm.ptr -> i32
    llvm.return %v : i32
  }
}

// -----
// expected-error @below {{invalid source LLVM data layout}}
module attributes {vrc.llvm_data_layout = "invalid-layout"} {
  llvm.func @bad_layout() {
    llvm.return
  }
}

// -----
module attributes {vrc.llvm_data_layout = "e-p:32:32"} {
  llvm.func @inconsistent_pointer_layout() {
    %one = llvm.mlir.constant(1 : i32) : i32
    // expected-error @below {{source and MLIR pointer layouts disagree}}
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    llvm.return
  }
}

// -----
module attributes {
  vrc.llvm_data_layout = "",
  dlti.dl_spec = #dlti.dl_spec<i32 = dense<[64, 64]> : vector<2xi64>>
} {
  llvm.func @padded_mlir_scalar() {
    %one = llvm.mlir.constant(1 : i32) : i32
    // expected-error @below {{MLIR scalar allocation stride has unsupported padding}}
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    llvm.return
  }
}

// -----
// expected-error @below {{conflicting captured and explicit LLVM data layouts}}
module attributes {vrc.llvm_data_layout = "", llvm.data_layout = "e-p:32:32"} {
  llvm.func @conflicting_layouts() {
    llvm.return
  }
}

// -----
// A constant byte offset into a float table that is not a whole number of
// floats reinterprets it.
module {
  llvm.mlir.global internal constant @table(dense<[1.0, 2.0]> : tensor<2xf32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x f32>
  llvm.func @unaligned_byte_offset() -> f32 {
    %two = llvm.mlir.constant(2 : i32) : i32
    %table = llvm.mlir.addressof @table : !llvm.ptr
    // expected-error @below {{GEP type reinterpretation or padded layout is unsupported}}
    %half = llvm.getelementptr %table[%two] : (!llvm.ptr, i32) -> !llvm.ptr, i8
    %value = llvm.load %half {alignment = 2 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}

// -----
// A run-time byte index into a float table may land between floats.
module {
  llvm.mlir.global internal constant @bytes(dense<[1.0, 2.0]> : tensor<2xf32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x f32>
  llvm.func @dynamic_byte_offset(%byte: i32) -> f32 {
    %mask = llvm.mlir.constant(4 : i32) : i32
    %masked = llvm.and %byte, %mask : i32
    %table = llvm.mlir.addressof @bytes : !llvm.ptr
    // expected-error @below {{GEP type reinterpretation or padded layout is unsupported}}
    %at = llvm.getelementptr %table[%masked] : (!llvm.ptr, i32) -> !llvm.ptr, i8
    %value = llvm.load %at {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}

// -----
// An equality exit bounds nothing when the index starts past the bound: it
// would run on until its increment wraps.
module {
  llvm.mlir.global internal @past(dense<0> : tensor<16xi32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<16 x i32>
  llvm.func @start_past_bound(%seed: i32) {
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c16 = llvm.mlir.constant(16 : i32) : i32
    %c20 = llvm.mlir.constant(20 : i32) : i32
    %values = llvm.mlir.addressof @past : !llvm.ptr
    llvm.br ^store(%c20 : i32)
  ^store(%index: i32):
    // expected-error @below {{GEP index bounds are not proven without signed overflow}}
    %slot = llvm.getelementptr %values[%index] : (!llvm.ptr, i32) -> !llvm.ptr, i32
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %c1 overflow<nsw, nuw> : i32
    %done = llvm.icmp "eq" %next, %c16 : i32
    llvm.cond_br %done, ^exit, ^store(%next : i32)
  ^exit:
    llvm.return
  }
}

// -----
// Nor when the bound changes from one iteration to the next: the index may
// step past it.
module {
  llvm.mlir.global internal @moving(dense<0> : tensor<16xi32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<16 x i32>
  llvm.func @moving_bound(%seed: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c15 = llvm.mlir.constant(15 : i32) : i32
    %values = llvm.mlir.addressof @moving : !llvm.ptr
    llvm.br ^store(%c0, %c15 : i32, i32)
  ^store(%index: i32, %bound: i32):
    // expected-error @below {{GEP index bounds are not proven without signed overflow}}
    %slot = llvm.getelementptr %values[%index] : (!llvm.ptr, i32) -> !llvm.ptr, i32
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %c1 overflow<nsw, nuw> : i32
    %flip = llvm.xor %bound, %c1 : i32
    %masked = llvm.and %flip, %c15 : i32
    %done = llvm.icmp "eq" %next, %masked : i32
    llvm.cond_br %done, ^exit, ^store(%next, %masked : i32, i32)
  ^exit:
    llvm.return
  }
}

// -----
// A loop that continues while the index equals a bound of unknown range
// bounds nothing either.
module {
  llvm.mlir.global internal @runtime(dense<0> : tensor<4xi32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<4 x i32>
  llvm.func @continue_on_runtime_bound(%seed: i32, %bound: i32) {
    %c0 = llvm.mlir.constant(0 : i32) : i32
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %values = llvm.mlir.addressof @runtime : !llvm.ptr
    llvm.br ^store(%c0 : i32)
  ^store(%index: i32):
    // expected-error @below {{GEP index bounds are not proven without signed overflow}}
    %slot = llvm.getelementptr %values[%index] : (!llvm.ptr, i32) -> !llvm.ptr, i32
    llvm.store %seed, %slot {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %c1 overflow<nsw, nuw> : i32
    %again = llvm.icmp "eq" %index, %bound : i32
    llvm.cond_br %again, ^store(%next : i32), ^exit
  ^exit:
    llvm.return
  }
}
