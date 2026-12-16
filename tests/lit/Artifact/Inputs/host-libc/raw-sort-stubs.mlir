module {
  llvm.func @sortInt32Range(%array: !llvm.ptr<201>, %index: i32, %length: i32) {
    udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%array, %index, %length) : (!llvm.ptr<201>, i32, i32) -> ()
    llvm.return
  }
}
