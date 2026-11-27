// RUN: %vrc-opt --verify-diagnostics --vrc-lower-udonhl-to-udonasm %s

// System.Single.op_Inequality is true when an operand is NaN, so it is une,
// not the ordered one, which LowerHostToUdonHL expands before this lowering.

func.func @ordered_not_equal(%lhs: f32, %rhs: f32) -> i32 attributes {vrc.export_id = 1 : i32} {
  // expected-error @+1 {{unsupported floating comparison predicate one}}
  %different = arith.cmpf one, %lhs, %rhs : f32
  %one = arith.constant 1 : i32
  %zero = arith.constant 0 : i32
  %result = arith.select %different, %one, %zero : i32
  return %result : i32
}
