// RUN: %vrc-opt --vrc-lower-host-to-native --split-input-file --verify-diagnostics %s | %FileCheck %s

// CHECK-LABEL: func.func @square_root
func.func @square_root(%x: f32) -> f32 {
  // CHECK: %[[ROOT:.*]] = math.sqrt %arg0 : f32
  // CHECK: return %[[ROOT]] : f32
  %r = udonhl.extern_call "UnityEngineMathf.__Sqrt__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  return %r : f32
}

// -----

func.func @other_external(%x: f32) -> f32 {
  // expected-error @below {{unsupported extern in native Host lowering}}
  %r = udonhl.extern_call "UnityEngineMathf.__Abs__SystemSingle__SystemSingle"(%x) : (f32) -> f32
  return %r : f32
}
