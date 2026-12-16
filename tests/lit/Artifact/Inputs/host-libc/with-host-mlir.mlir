module attributes {udoncl.program = "host_libc_with_mlir"} {
  func.func @answer() -> i32 attributes {udoncl.export} {
    %value = arith.constant 42 : i32
    return %value : i32
  }
}
