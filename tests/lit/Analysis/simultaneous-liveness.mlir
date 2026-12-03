// RUN: %vrc-opt --split-input-file --vrc-test-simultaneous-liveness %s -o %t | %FileCheck %s

// The values live at once (VRC/Analysis/HostStorageLiveness.h
// forEachSimultaneouslyLive): every pair of integer values, and every pair
// of float values, that LivenessBlockInfo::currentlyLiveValues reports
// together at some operation, and the live values it reports at each
// operation. The test pass checks both against currentlyLiveValues at every
// operation. A result is named by its location, a block argument as
// `bbN.argM`.

func.func private @make() -> i32
func.func private @makef() -> f32
func.func private @use(i32)
func.func private @usef(f32)

// A value is live from its definition to its last use: `a` dies at the
// operation that uses it, which still sees it beside `c`, defined there.
// Values of different partitions (i32 and f32) are never paired.
// CHECK-LABEL: simultaneous-liveness @straight
// CHECK-NEXT: pair a b
// CHECK-NEXT: pair a c
// CHECK-NEXT: pair b c
// CHECK-NEXT: pair f g
// CHECK-NEXT: matches currentlyLiveValues
func.func @straight() {
  %a = func.call @make() : () -> i32 loc("a")
  %b = func.call @make() : () -> i32 loc("b")
  %f = func.call @makef() : () -> f32 loc("f")
  %c = arith.addi %a, %b : i32 loc("c")
  %g = func.call @makef() : () -> f32 loc("g")
  func.call @usef(%f) : (f32) -> ()
  func.call @use(%c) : (i32) -> ()
  func.call @use(%b) : (i32) -> ()
  func.call @usef(%g) : (f32) -> ()
  return
}

// -----

func.func private @make() -> i32
func.func private @use(i32)

// A diamond: `a` and `b` are live into both arms and pair there; the block
// argument of the join pairs with the value live through it.
// CHECK-LABEL: simultaneous-liveness @diamond
// CHECK-NEXT: pair a b
// CHECK-NEXT: pair a bb3.arg0
// CHECK-NEXT: pair a c
// CHECK-NEXT: pair a d
// CHECK-NEXT: pair b c
// CHECK-NEXT: pair b d
// CHECK-NEXT: matches currentlyLiveValues
func.func @diamond(%condition: i1) {
  %a = func.call @make() : () -> i32 loc("a")
  %b = func.call @make() : () -> i32 loc("b")
  cf.cond_br %condition, ^bb1, ^bb2
^bb1:
  %c = arith.addi %a, %b : i32 loc("c")
  cf.br ^bb3(%c : i32)
^bb2:
  %d = arith.subi %a, %b : i32 loc("d")
  cf.br ^bb3(%d : i32)
^bb3(%joined: i32):
  func.call @use(%joined) : (i32) -> ()
  func.call @use(%a) : (i32) -> ()
  return
}

// -----

func.func private @make() -> i32
func.func private @use(i32)

// Blocks nothing reaches from the entry, as the resume blocks of a
// coroutine, each receive the values live across their suspension. The pairs
// of the values both receive are reported once; a value only the second one
// receives pairs with all of its live-in values.
// CHECK-LABEL: simultaneous-liveness @resumes
// CHECK-NEXT: pair a b
// CHECK-NEXT: pair a c
// CHECK-NEXT: pair a d
// CHECK-NEXT: pair b c
// CHECK-NEXT: pair b d
// CHECK-NEXT: pair c d
// CHECK-NEXT: matches currentlyLiveValues
func.func @resumes() {
  %a = func.call @make() : () -> i32 loc("a")
  %b = func.call @make() : () -> i32 loc("b")
  %c = func.call @make() : () -> i32 loc("c")
  return
^bb1:
  func.call @use(%a) : (i32) -> ()
  func.call @use(%b) : (i32) -> ()
  func.call @use(%c) : (i32) -> ()
  return
^bb2:
  %d = func.call @make() : () -> i32 loc("d")
  cf.br ^bb3
^bb3:
  func.call @use(%a) : (i32) -> ()
  func.call @use(%b) : (i32) -> ()
  func.call @use(%d) : (i32) -> ()
  return
^bb4:
  func.call @use(%a) : (i32) -> ()
  func.call @use(%b) : (i32) -> ()
  func.call @use(%c) : (i32) -> ()
  func.call @use(%d) : (i32) -> ()
  return
}

// -----

func.func private @make() -> i32
func.func private @use(i32)

// A value used inside a nested region is live into its blocks, where the
// values defined there pair with it.
// CHECK-LABEL: simultaneous-liveness @nested
// CHECK-NEXT: pair a b
// CHECK-NEXT: pair a c
// CHECK-NEXT: matches currentlyLiveValues
func.func @nested(%condition: i1) {
  %a = func.call @make() : () -> i32 loc("a")
  scf.if %condition {
    %b = func.call @make() : () -> i32 loc("b")
    func.call @use(%b) : (i32) -> ()
    func.call @use(%a) : (i32) -> ()
  } else {
    %c = func.call @make() : () -> i32 loc("c")
    func.call @use(%a) : (i32) -> ()
    func.call @use(%c) : (i32) -> ()
  }
  return
}
