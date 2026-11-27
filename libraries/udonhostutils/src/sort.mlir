// The System.Array.Sort extern stub of the typed sorts of UdonHostUtils
// (src/sort.c). libraries/udonhostutils builds this module into the Host
// link library udonhostutils-sort.mlirbc, next to udonhostutils.mlirbc, which
// defines udonSortInt32 and udonSortFloat; the two define disjoint symbols.
//
// The array is the raw heap (udonRawMemoryArray, a udon_int32_array_t, which
// the stub sees as !llvm.ptr<201>), so Array.Sort(Array, int, int) sorts the
// int32_t values in Host memory in place.
module {
  llvm.func @__udonhost_sort_int32_words(%words: !llvm.ptr<201>, %index: i32, %count: i32) {
    udonhl.extern_call "SystemArray.__Sort__SystemArray_SystemInt32_SystemInt32__SystemVoid"(%words, %index, %count) : (!llvm.ptr<201>, i32, i32) -> ()
    llvm.return
  }
}
