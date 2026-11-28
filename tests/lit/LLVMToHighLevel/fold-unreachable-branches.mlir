// RUN: %vrc-opt --split-input-file --vrc-fold-unreachable-branches %s | %FileCheck %s

// Clang makes the default of a switch that covers every value it can take
// an `unreachable` block (the canonical LLVM form). Reaching it is undefined
// behavior, so the last case becomes the default and the block goes away.

// CHECK-LABEL: llvm.func @switch_default(
// CHECK-SAME: %[[FLAG:[^:]+]]: i32)
// CHECK: llvm.switch %[[FLAG]] : i32, ^[[EIGHT:.+]] [
// CHECK-NEXT: 0: ^[[ZERO:[^,]+]],
// CHECK-NEXT: 5: ^[[ZERO]]
// CHECK-NEXT: ]
// CHECK-NOT: llvm.unreachable
llvm.func @switch_default(%flag: i32) -> i32 {
  llvm.switch %flag : i32, ^unreachable [
    0: ^zero,
    5: ^zero,
    8: ^eight
  ]
^zero:
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
^eight:
  %1 = llvm.mlir.constant(8 : i32) : i32
  llvm.return %1 : i32
^unreachable:
  llvm.unreachable
}

// -----

// The operands of the last case move to the default.

// CHECK-LABEL: llvm.func @switch_default_operands(
// CHECK-SAME: %[[FLAG:[^:]+]]: i32, %[[A:[^:]+]]: i32, %[[B:[^:]+]]: i32)
// CHECK: llvm.switch %[[FLAG]] : i32, ^[[JOIN:[^(]+]](%[[B]] : i32) [
// CHECK-NEXT: 1: ^[[JOIN]](%[[A]] : i32)
// CHECK-NEXT: ]
// CHECK-NOT: llvm.unreachable
llvm.func @switch_default_operands(%flag: i32, %a: i32, %b: i32) -> i32 {
  llvm.switch %flag : i32, ^unreachable(%a : i32) [
    1: ^join(%a : i32),
    2: ^join(%b : i32)
  ]
^join(%value: i32):
  llvm.return %value : i32
^unreachable(%ignored: i32):
  llvm.unreachable
}

// -----

// A case that is undefined behavior is dropped and falls to the default.

// CHECK-LABEL: llvm.func @switch_case(
// CHECK-SAME: %[[FLAG:[^:]+]]: i32)
// CHECK: llvm.switch %[[FLAG]] : i32, ^[[DEFAULT:.+]] [
// CHECK-NEXT: 3: ^[[THREE:.+]]
// CHECK-NEXT: ]
// CHECK-NOT: llvm.unreachable
llvm.func @switch_case(%flag: i32) -> i32 {
  llvm.switch %flag : i32, ^default [
    3: ^three,
    4: ^unreachable
  ]
^default:
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
^three:
  %1 = llvm.mlir.constant(3 : i32) : i32
  llvm.return %1 : i32
^unreachable:
  llvm.unreachable
}

// -----

// A conditional branch to an unreachable block always takes the other
// successor.

// CHECK-LABEL: llvm.func @conditional(
// CHECK-SAME: %[[CONDITION:[^:]+]]: i1, %[[A:[^:]+]]: i32)
// CHECK-NEXT: llvm.br ^[[JOIN:[^(]+]](%[[A]] : i32)
// CHECK-NOT: llvm.unreachable
llvm.func @conditional(%condition: i1, %a: i32) -> i32 {
  llvm.cond_br %condition, ^unreachable, ^join(%a : i32)
^join(%value: i32):
  llvm.return %value : i32
^unreachable:
  llvm.unreachable
}

// -----

// Every branch into the block is folded. A switch left without cases is a
// branch to its default.

// CHECK-LABEL: llvm.func @chain(
// CHECK-SAME: %[[CONDITION:[^:]+]]: i1, %[[FLAG:[^:]+]]: i32)
// CHECK-NEXT: llvm.br ^[[SWITCH:.+]]
// CHECK-NEXT: ^[[SWITCH]]:
// CHECK-NEXT: llvm.br ^[[ONE:.+]]
// CHECK-NOT: llvm.unreachable
llvm.func @chain(%condition: i1, %flag: i32) -> i32 {
  llvm.cond_br %condition, ^switch, ^unreachable
^switch:
  llvm.switch %flag : i32, ^unreachable [
    1: ^one
  ]
^one:
  %0 = llvm.mlir.constant(1 : i32) : i32
  llvm.return %0 : i32
^unreachable:
  llvm.unreachable
}

// -----

// Only blocks that hold nothing but `llvm.unreachable` are folded: a call
// before it may not return. A function that always reaches an unreachable
// block is left for the recovery to reject.

// CHECK-LABEL: llvm.func @calls(
// CHECK: llvm.cond_br
// CHECK: llvm.call @abort()
// CHECK-NEXT: llvm.unreachable
// CHECK-LABEL: llvm.func @always(
// CHECK-NEXT: llvm.br ^[[UNREACHABLE:.+]]
// CHECK: llvm.unreachable
llvm.func @abort()
llvm.func @calls(%condition: i1) -> i32 {
  llvm.cond_br %condition, ^abort, ^done
^done:
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
^abort:
  llvm.call @abort() : () -> ()
  llvm.unreachable
}
llvm.func @always() -> i32 {
  llvm.br ^unreachable
^unreachable:
  llvm.unreachable
}
