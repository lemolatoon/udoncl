// RUN: %vrc-opt --verify-each %s > %t
// RUN: %vrc-opt --verify-each %t > %t.reparsed
// RUN: diff %t %t.reparsed

module {
  udonasm.nop
  udonasm.push "src"
  udonasm.push "dst"
  udonasm.copy
  udonasm.pop
  udonasm.jump_if_false 0
  udonasm.jump 4294967292
  udonasm.extern "UnityEngineDebug.__Log__SystemObject__SystemVoid"
  udonasm.annotation 4294967295
  udonasm.jump_indirect "return_address"
}
