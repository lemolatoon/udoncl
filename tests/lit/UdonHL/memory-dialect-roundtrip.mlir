// RUN: %vrc-opt --verify-each %s > %t
// RUN: %vrc-opt --verify-each %t > %t.reparsed
// RUN: diff %t %t.reparsed

module {
  "udonhl.global"() <{sym_name = "bytes", storage_type = tensor<4xi32>, initial_value = dense<[1, 2, 3, 4]> : tensor<4xi32>, linkage = "internal", address_space = 0 : i32, alignment = 16 : i64}> : () -> ()
  func.func @memory(%array: tensor<4xf32>, %size: i32, %offset: i32, %value: i32, %byte: i8, %address: i32) -> i32 {
    %global = udonhl.address_of @bytes : !udonhl.ptr<0>
    %stack = "udonhl.alloca"(%size) <{alignment = 4 : i64}> : (i32) -> !udonhl.ptr<0>
    %heap, %ok = "udonhl.heap_alloc"(%size) <{alignment = 8 : i64, memory_kind = #udonhl<memory_kind unknown>}> : (i32) -> (!udonhl.ptr<0>, i1)
    %element = "udonhl.ptr_add"(%global, %offset) : (!udonhl.ptr<0>, i32) -> !udonhl.ptr<0>
    "udonhl.store"(%value, %element) <{alignment = 4 : i64}> : (i32, !udonhl.ptr<0>) -> ()
    %loaded = "udonhl.load"(%element) <{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> i32
    "udonhl.memcpy"(%stack, %global, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memmove"(%stack, %element, %size) : (!udonhl.ptr<0>, !udonhl.ptr<0>, i32) -> ()
    "udonhl.memset"(%stack, %byte, %size) : (!udonhl.ptr<0>, i8, i32) -> ()
    "udonhl.lifetime_start"(%stack, %size) : (!udonhl.ptr<0>, i32) -> ()
    "udonhl.lifetime_end"(%stack, %size) : (!udonhl.ptr<0>, i32) -> ()
    %view = "udonhl.array_view"(%array) <{element_byte_size = 4 : i32, memory_kind = #udonhl<memory_kind typed>}> : (tensor<4xf32>) -> !udonhl.ptr<0>
    %integer = "udonhl.ptrtoint"(%view) : (!udonhl.ptr<0>) -> i32
    %pointer = "udonhl.inttoptr"(%address) : (i32) -> !udonhl.ptr<0>
    "udonhl.heap_free"(%heap) : (!udonhl.ptr<0>) -> ()
    return %loaded : i32
  }
}
