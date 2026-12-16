// RUN: %vrc-opt --vrc-raise-llvm-memory --verify-diagnostics %s

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = "", vrc.frontend = "{\22data_layout\22:\22\22,\22functions\22:[{\22allocations\22:[],\22arguments\22:[{\22address_space\22:0,\22attributes\22:\22\22,\22index\22:0,\22name\22:\22\22,\22pointer_bits\22:64,\22type\22:\22ptr\22}],\22attributes\22:\22\22,\22calling_convention\22:0,\22calls\22:[],\22declaration\22:true,\22is_kernel\22:false,\22metadata\22:{},\22name\22:\22escape\22,\22return_type\22:\22void\22},{\22allocations\22:[{\22address_space\22:0,\22alignment\22:16,\22element_type\22:\22[4 x i32]\22,\22instruction_index\22:0,\22location\22:{}}],\22arguments\22:[{\22attributes\22:\22\22,\22index\22:0,\22name\22:\22index\22,\22type\22:\22i32\22}],\22attributes\22:\22\22,\22calling_convention\22:0,\22calls\22:[],\22declaration\22:false,\22is_kernel\22:false,\22metadata\22:{},\22name\22:\22bad\22,\22return_type\22:\22i32\22}],\22llvm_version\22:\2223.1.4\22,\22named_metadata\22:{},\22pointer_bits\22:64,\22schema_version\22:1,\22source_sha256\22:\22ddef0a2aea85563ccbd6d3c8ee95e3280588790d9e85470a173bac17277df1b1\22,\22target_triple\22:\22\22}", vrc.llvm_data_layout = ""} {
  llvm.func @escape(!llvm.ptr)
  llvm.func @bad(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(4 : i32) : i32
    %3 = llvm.alloca %0 x !llvm.array<4 x i32> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %4 = llvm.getelementptr %3[%1, %2] : (!llvm.ptr, i32, i32) -> !llvm.ptr, !llvm.array<4 x i32>
    // expected-error@+1 {{cannot recover memory for llvm.load in @bad: load/store bounds are not proven inside the allocation}}
    %5 = llvm.load %4 {alignment = 4 : i64} : !llvm.ptr -> i32
    llvm.return %1 : i32
  }
}
