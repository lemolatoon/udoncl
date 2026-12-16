// RUN: %vrc-opt --vrc-raise-llvm-memory --verify-diagnostics %s

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = "", vrc.frontend = "{\22data_layout\22:\22\22,\22functions\22:[{\22allocations\22:[{\22address_space\22:0,\22alignment\22:16,\22element_type\22:\22[8 x i32]\22,\22instruction_index\22:0,\22location\22:{}}],\22arguments\22:[{\22attributes\22:\22\22,\22index\22:0,\22name\22:\22seed\22,\22type\22:\22i32\22},{\22attributes\22:\22\22,\22index\22:1,\22name\22:\22delta\22,\22type\22:\22i32\22}],\22attributes\22:\22\22,\22calling_convention\22:0,\22calls\22:[],\22declaration\22:false,\22is_kernel\22:false,\22metadata\22:{},\22name\22:\22array_sum\22,\22return_type\22:\22i32\22}],\22llvm_version\22:\2223.1.4\22,\22named_metadata\22:{},\22pointer_bits\22:64,\22schema_version\22:1,\22source_sha256\22:\22510364d136bd7f91c371a4db89d4b0c90b9295fe7464d2d8420a47869a78d31b\22,\22target_triple\22:\22\22}", vrc.llvm_data_layout = ""} {
  llvm.func @array_sum(%arg0: i32, %arg1: i32) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(8 : i32) : i32
    %3 = llvm.mlir.constant(0 : i64) : i64
    %4 = llvm.alloca %0 x !llvm.array<8 x i32> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    llvm.br ^bb1(%1 : i32)
  ^bb1(%5: i32):  // 2 preds: ^bb0, ^bb3
    %6 = llvm.icmp "slt" %5, %2 : i32
    llvm.cond_br %6, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    llvm.br ^bb3
  ^bb3:  // 2 preds: ^bb1, ^bb2
    %7 = llvm.sext %5 : i32 to i64
    // expected-error@+1 {{cannot recover memory for llvm.getelementptr in @array_sum: GEP index bounds are not proven without signed overflow}}
    %8 = llvm.getelementptr inbounds %4[%3, %7] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<8 x i32>
    %9 = llvm.add %arg0, %5 : i32
    llvm.store %9, %8 {alignment = 4 : i64} : i32, !llvm.ptr
    %10 = llvm.add %5, %0 overflow<nsw> : i32
    llvm.br ^bb1(%10 : i32)
  }
}
