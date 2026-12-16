// RUN: %vrc-opt --vrc-raise-llvm-memory --verify-diagnostics %s
// RUN: %vrc-opt --vrc-recover-high-level --verify-diagnostics %s

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = "", vrc.frontend = "{\22data_layout\22:\22\22,\22functions\22:[{\22allocations\22:[{\22address_space\22:0,\22alignment\22:16,\22element_type\22:\22[8 x i32]\22,\22instruction_index\22:0,\22location\22:{}}],\22arguments\22:[{\22attributes\22:\22\22,\22index\22:0,\22name\22:\22seed\22,\22type\22:\22i32\22},{\22attributes\22:\22\22,\22index\22:1,\22name\22:\22delta\22,\22type\22:\22i32\22}],\22attributes\22:\22\22,\22calling_convention\22:0,\22calls\22:[],\22declaration\22:false,\22is_kernel\22:false,\22metadata\22:{},\22name\22:\22array_sum\22,\22return_type\22:\22i32\22}],\22llvm_version\22:\2223.1.4\22,\22named_metadata\22:{},\22pointer_bits\22:64,\22schema_version\22:1,\22source_sha256\22:\22ec1b5f5df9806fa328b73b2f6637fce7eee6220915b01aa72daf7ccd99feff8f\22,\22target_triple\22:\22\22}", vrc.llvm_data_layout = ""} {
  llvm.func @array_sum(%arg0: i32, %arg1: i32) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(8 : i32) : i32
    %3 = llvm.mlir.constant(0 : i64) : i64
    %4 = llvm.alloca %0 x !llvm.array<8 x i32> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    llvm.br ^bb1(%1 : i32)
  ^bb1(%5: i32):  // 2 preds: ^bb0, ^bb4
    %6 = llvm.icmp "slt" %5, %2 : i32
    llvm.cond_br %6, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %7 = llvm.icmp "eq" %5, %1 : i32
    llvm.cond_br %7, ^bb4, ^bb3
  ^bb3:  // pred: ^bb2
    %8 = llvm.sext %5 : i32 to i64
    %9 = llvm.getelementptr inbounds %4[%3, %8] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.array<8 x i32>
    %10 = llvm.add %arg0, %5 : i32
    llvm.store %10, %9 {alignment = 4 : i64} : i32, !llvm.ptr
    llvm.br ^bb4
  ^bb4:  // 2 preds: ^bb2, ^bb3
    %11 = llvm.add %5, %0 overflow<nsw> : i32
    llvm.br ^bb1(%11 : i32)
  ^bb5:  // pred: ^bb1
    %12 = llvm.getelementptr inbounds %4[%1, %1] : (!llvm.ptr, i32, i32) -> !llvm.ptr, !llvm.array<8 x i32>
    llvm.br ^bb6(%1, %1 : i32, i32)
  ^bb6(%13: i32, %14: i32):  // 2 preds: ^bb5, ^bb7
    %15 = llvm.icmp "ult" %13, %2 : i32
    llvm.cond_br %15, ^bb7, ^bb8
  ^bb7:  // pred: ^bb6
    %16 = llvm.zext %13 : i32 to i64
    %17 = llvm.getelementptr inbounds %12[%16] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    // expected-error@+1 {{cannot recover memory for llvm.load in @array_sum: definite initialization is not proven for every loaded element}}
    %18 = llvm.load %17 {alignment = 4 : i64} : !llvm.ptr -> i32
    %19 = llvm.add %18, %arg1 : i32
    llvm.store %19, %17 {alignment = 4 : i64} : i32, !llvm.ptr
    %20 = llvm.add %14, %19 : i32
    %21 = llvm.add %13, %0 overflow<nsw, nuw> : i32
    llvm.br ^bb6(%21, %20 : i32, i32)
  ^bb8:  // pred: ^bb6
    llvm.return %14 : i32
  }
}
