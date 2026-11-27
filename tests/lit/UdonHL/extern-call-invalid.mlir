// RUN: %vrc-opt --split-input-file --verify-diagnostics %s

func.func @empty(%x: f32) -> f32 {
  // expected-error @+1 {{requires a nonempty, single-line extern signature}}
  %r = udonhl.extern_call ""(%x) : (f32) -> f32
  return %r : f32
}

// -----

func.func @multiline(%x: f32) -> f32 {
  // expected-error @+1 {{requires a nonempty, single-line extern signature}}
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle\0Aa"(%x) : (f32) -> f32
  return %r : f32
}

// -----

func.func @two_results(%x: f32) {
  // expected-error @+1 {{has at most one result}}
  %r:2 = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> (f32, f32)
  return
}

// -----

func.func @double(%x: f64) {
  // expected-error @+1 {{operand #0 of type 'f64' has no Udon storage type}}
  udonhl.extern_call "SystemMath.__Sqrt__SystemDouble__SystemDouble"(%x) : (f64) -> ()
  return
}

// -----

func.func @llvm_pointer(%p: !llvm.ptr) {
  // expected-error @+1 {{operand #0 of type '!llvm.ptr' has no Udon storage type}}
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%p) : (!llvm.ptr) -> ()
  return
}

// -----

func.func @matrix(%m: memref<2x2xf32>) {
  // expected-error @+1 {{operand #0 of type 'memref<2x2xf32>' has no Udon storage type}}
  udonhl.extern_call "SystemArray.__Sort__SystemArray__SystemVoid"(%m) : (memref<2x2xf32>) -> ()
  return
}

// -----

func.func @vector_result() -> vector<4xf32> {
  // expected-error @+1 {{result of type 'vector<4xf32>' has no Udon storage type}}
  %r = udonhl.extern_call "UnityEngineVector4.__get_zero__UnityEngineVector4"() : () -> vector<4xf32>
  return %r : vector<4xf32>
}

// -----

// A raw C pointer is a byte address into the Host heap, not an Udon object.
func.func @raw_pointer(%p: !udonhl.ptr<0>) {
  // expected-error @+1 {{operand #0 of type '!udonhl.ptr<0>' has no Udon storage type}}
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%p) : (!udonhl.ptr<0>) -> ()
  return
}

// -----

// Only the reserved object address spaces are Udon objects in a stub.
llvm.func @llvm_device_pointer(%p: !llvm.ptr<1>) {
  // expected-error @+1 {{operand #0 of type '!llvm.ptr<1>' has no Udon storage type}}
  udonhl.extern_call "UnityEngineDebug.__Log__SystemObject__SystemVoid"(%p) : (!llvm.ptr<1>) -> ()
  llvm.return
}
