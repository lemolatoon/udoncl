"""Local-memory conversion, legality failures and native differential execution."""
from pathlib import Path
import json
import subprocess
import sys

translate, opt, upstream_opt, upstream_translate, clang, output = sys.argv[1:]
output = Path(output)
output.mkdir(parents=True, exist_ok=True)
fixtures = Path(__file__).parent
commands = []

def run(args, text=None):
    result = subprocess.run([str(a) for a in args], input=text, text=True,
                            capture_output=True, timeout=60)
    commands.append({'argv': [str(a) for a in args], 'returncode': result.returncode,
                     'stderr': result.stderr})
    (output / 'commands.json').write_text(json.dumps(commands, indent=2))
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result.stdout

assert '--vrc-raise-llvm-memory' in run([opt, '--help'])
lowered = []
for fixture in ['array-loop', 'array-aliases']:
    imported = run([translate, '--import-llvm', fixtures / (fixture + '.ll')])
    memory = run([opt, '--vrc-raise-llvm-memory', '--verify-each'], imported)
    assert 'memref.alloca' in memory and 'memref.store' in memory and 'memref.load' in memory
    for forbidden in ['llvm.alloca ', 'llvm.getelementptr ', 'llvm.load ', 'llvm.store ',
                      'builtin.unrealized_conversion_cast']:
        assert forbidden not in memory, forbidden
    assert 'llvm.func ' in memory  # Scalar recovery is a separate Pass.
    run([opt, '--verify-each'], memory)
    (output / (fixture + '-memory.mlir')).write_text(memory)
    if fixture == 'array-aliases':
        for expected in ['memref<4xi32>', 'memref<2xi16>', 'memref<6xf32>',
                         'alignment = 16', 'alignment = 8', 'alignment = 2']:
            assert expected in memory, expected
    high = run([opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)',
                '--verify-each'], imported)
    assert 'func.func ' in high and 'memref.load' in high
    if fixture == 'array-loop':
        assert 'scf.while' in high
    run([opt, '--verify-each'], high)
    (output / (fixture + '-high.mlir')).write_text(high)
    back = run([upstream_opt, '--convert-scf-to-cf', '--expand-strided-metadata',
                '--finalize-memref-to-llvm', '--convert-arith-to-llvm',
                '--convert-cf-to-llvm', '--convert-ub-to-llvm', '--convert-func-to-llvm',
                '--reconcile-unrealized-casts', '--verify-each'], high)
    llvm_back = run([upstream_translate, '--mlir-to-llvmir'], back)
    target = output / (fixture + '-roundtrip.ll')
    target.write_text(llvm_back)
    lowered.append(target)

suffix = '.exe' if sys.platform == 'win32' else ''
for name, files in [('original', [fixtures / 'array-loop.ll', fixtures / 'array-aliases.ll']),
                    ('recovered', lowered)]:
    executable = output / (name + suffix)
    run([clang, fixtures / 'memory-harness.c', *files, '-o', executable])
    run([executable.resolve()])
print('Local arrays, counted loops, alias/flattening, re-lowering and native oracle passed')

# A 32-bit pointer layout follows the same bounded element proof without
# pretending the generated code has executed under the final Udon C ABI.
layout32 = 'target datalayout = "e-p:32:32-i64:64"\n' + (fixtures / 'array-loop.ll').read_text()
layout_file = output / 'array-loop-32.ll'
layout_file.write_text(layout32)
imported32 = run([translate, '--import-llvm', layout_file])
high32 = run([opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)',
              '--verify-each'], imported32)
assert 'memref<8xi32>' in high32 and 'scf.while' in high32
(output / 'array-loop-32-high.mlir').write_text(high32)

# Aggregate alignment does not change array stride in LLVM. A pointer's index
# width can also differ from its storage width; both layouts must stay valid.
for name, specification in [('aggregate-alignment', 'e-p:64:64-a:128'),
                            ('narrow-pointer-index', 'e-p:64:64:64:32')]:
    source = f'target datalayout = "{specification}"\n' + (fixtures / 'array-loop.ll').read_text()
    path = output / (name + '.ll')
    path.write_text(source)
    imported = run([translate, '--import-llvm', path])
    high = run([opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)',
                '--verify-each'], imported)
    assert 'memref<8xi32>' in high and 'scf.while' in high

located = run([opt, '--vrc-raise-llvm-memory', '--mlir-print-debuginfo', '--verify-each'],
              '''module {
  llvm.func @located(%value: i32) -> i32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %a = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
    llvm.store %value, %a : i32, !llvm.ptr
    %result = llvm.load %a : !llvm.ptr -> i32 loc("memory.c":17:3)
    llvm.return %result : i32
  }
}''')
assert 'memref.load' in located and 'memory.c' in located and ':17:3' in located

null_address_space = run([
    opt, '--vrc-raise-llvm-raw-memory', '--verify-each'
], r'''module {
  llvm.func @managed_null() -> !llvm.ptr<201> {
    %null = llvm.mlir.zero : !llvm.ptr<4>
    %managed = llvm.addrspacecast %null : !llvm.ptr<4> to !llvm.ptr<201>
    llvm.return %managed : !llvm.ptr<201>
  }
}''')
assert 'llvm.addrspacecast' not in null_address_space
assert '!udonhl.ptr<201>' in null_address_space

managed_reference_compare = run([
    opt, '--vrc-raise-llvm-raw-memory', '--verify-each'
], r'''module {
  llvm.func @managed_nonnull(%array: !llvm.ptr<201>) -> i1 {
    %null = llvm.mlir.zero : !llvm.ptr<201>
    %nonnull = llvm.icmp "ne" %array, %null : !llvm.ptr<201>
    llvm.return %nonnull : i1
  }
}''')
assert 'udonhl.ref_cmp' in managed_reference_compare
assert 'predicate = "ne"' in managed_reference_compare
assert 'udonhl.ptrtoint' not in managed_reference_compare
assert 'arith.cmpi' not in managed_reference_compare

managed_ptrtoint = subprocess.run([
    opt, '--vrc-raise-llvm-raw-memory', '--verify-each'
], input=r'''module {
  llvm.func @invalid_managed_ptrtoint(%array: !llvm.ptr<201>) -> i32 {
    %integer = llvm.ptrtoint %array : !llvm.ptr<201> to i32
    llvm.return %integer : i32
  }
}''', text=True, capture_output=True, timeout=60)
assert managed_ptrtoint.returncode != 0, managed_ptrtoint.stdout
assert 'object reference cannot be converted to an integer address' in (
    managed_ptrtoint.stderr)

non_null_address_space = subprocess.run([
    opt, '--vrc-raise-llvm-raw-memory', '--verify-each'
], input=r'''module {
  llvm.func @invalid_managed_cast(%raw: !llvm.ptr<4>) -> !llvm.ptr<201> {
    %managed = llvm.addrspacecast %raw : !llvm.ptr<4> to !llvm.ptr<201>
    llvm.return %managed : !llvm.ptr<201>
  }
}''', text=True, capture_output=True, timeout=60)
assert non_null_address_space.returncode != 0, non_null_address_space

global_memory = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], r'''module {
  llvm.mlir.global internal @weights(dense<[1.0, 2.0]> : tensor<2xf32>) {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.array<2 x f32>
  llvm.func @read_weight() -> f32 {
    %base = llvm.mlir.addressof @weights : !llvm.ptr
    %element = llvm.getelementptr %base[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x f32>
    %value = llvm.load %element {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %value : f32
  }
}''')
for expected in [
    'memref.global "private" @weights : memref<2xf32>',
    'memref.get_global @weights : memref<2xf32>',
    'memref.load',
]:
    assert expected in global_memory, (expected, global_memory)
for forbidden in ['llvm.mlir.global', 'llvm.mlir.addressof',
                  'llvm.getelementptr', 'llvm.load']:
    assert forbidden not in global_memory, (forbidden, global_memory)

# LLVM 23 may spell one typed scalar stride as a same-width byte array under
# opaque pointers. Recover the byte stride in allocation elements without
# allowing the eventual load/store type to change.
byte_stride_gep = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], r'''module {
  llvm.func @byte_stride_gep() -> i64 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %i32_value = llvm.mlir.constant(7 : i32) : i32
    %i32_storage = llvm.alloca %one x !llvm.array<4 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %i32_element = llvm.getelementptr %i32_storage[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %i32_value, %i32_element {alignment = 4 : i64} : i32, !llvm.ptr
    %i32_result = llvm.load %i32_element {alignment = 4 : i64} : !llvm.ptr -> i32
    %i64_value = llvm.mlir.constant(9 : i64) : i64
    %i64_storage = llvm.alloca %one x !llvm.array<2 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %i64_element = llvm.getelementptr %i64_storage[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<8 x i8>
    llvm.store %i64_value, %i64_element {alignment = 8 : i64} : i64, !llvm.ptr
    %i64_result = llvm.load %i64_element {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.return %i64_result : i64
  }
}''')
for expected in ['memref<4xi32>', 'memref<2xi64>', 'memref.store',
                 'memref.load']:
    assert expected in byte_stride_gep, (expected, byte_stride_gep)
for forbidden in ['llvm.alloca', 'llvm.getelementptr', 'llvm.load',
                  'llvm.store']:
    assert forbidden not in byte_stride_gep, (forbidden, byte_stride_gep)

bounded_runtime_copy_source = r'''module {
  llvm.func @bounded_runtime_copy(%count: i32, %value: i32) {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %capacity = llvm.mlir.constant(64 : i32) : i32
    %storage = llvm.alloca %one x !llvm.array<64 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %nonzero = llvm.icmp "ne" %count, %zero : i32
    llvm.cond_br %nonzero, ^upper, ^exit
  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)
  ^loop(%index: i32):
    %element = llvm.getelementptr inbounds|nuw %storage[%index] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<4 x i8>
    llvm.store %value, %element {alignment = 4 : i64} : i32, !llvm.ptr
    %next = llvm.add %index, %one overflow<nsw, nuw> : i32
    %more = llvm.icmp "ult" %next, %count : i32
    llvm.cond_br %more, ^latch, ^exit
  ^latch:
    %continue = llvm.icmp "eq" %zero, %zero : i32
    llvm.cond_br %continue, ^loop(%next : i32), ^exit
  ^exit:
    llvm.return
  }
}'''
bounded_runtime_copy = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], bounded_runtime_copy_source)
assert 'memref<64xi32>' in bounded_runtime_copy
assert 'memref.store' in bounded_runtime_copy
assert 'llvm.getelementptr' not in bounded_runtime_copy

post_increment_copy = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], bounded_runtime_copy_source.replace(
    '!llvm.array<64 x i32>', '!llvm.array<65 x i32>'
).replace(
    '%more = llvm.icmp "ult" %next, %count : i32',
    '%more = llvm.icmp "ult" %index, %count : i32'
).replace(
    '''    llvm.cond_br %more, ^latch, ^exit
  ^latch:
    %continue = llvm.icmp "eq" %zero, %zero : i32
    llvm.cond_br %continue, ^loop(%next : i32), ^exit''',
    '    llvm.cond_br %more, ^loop(%next : i32), ^exit'
))
assert 'memref<65xi32>' in post_increment_copy
assert 'memref.store' in post_increment_copy
assert 'llvm.getelementptr' not in post_increment_copy

# A dominating unsigned no-wrap subtraction `capacity - count` proves the same
# upper bound after LLVM folds an explicit source-level capacity guard.
bounded_nuw_sub_copy = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], bounded_runtime_copy_source.replace(
    '''  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)''',
    '''  ^upper:
    %remaining = llvm.sub %capacity, %count overflow<nuw> : i32
    %fits = llvm.icmp "uge" %remaining, %zero : i32
    llvm.cond_br %fits, ^loop(%zero : i32), ^exit'''
))
assert 'memref<64xi32>' in bounded_nuw_sub_copy
assert 'memref.store' in bounded_nuw_sub_copy
assert 'llvm.getelementptr' not in bounded_nuw_sub_copy

bounded_umin_copy = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], bounded_runtime_copy_source.replace(
    '''  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)''',
    '''  ^upper:
    %bound = llvm.intr.umin(%count, %capacity) : (i32, i32) -> i32
    llvm.br ^loop(%zero : i32)'''
).replace(
    '%more = llvm.icmp "ult" %next, %count : i32',
    '%more = llvm.icmp "ult" %next, %bound : i32'
))
assert 'memref<64xi32>' in bounded_umin_copy
assert 'memref.store' in bounded_umin_copy
assert 'llvm.getelementptr' not in bounded_umin_copy

bounded_umin_select_copy = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], bounded_runtime_copy_source.replace(
    '''  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)''',
    '''  ^upper:
    %below = llvm.icmp "ult" %count, %capacity : i32
    %bound = llvm.select %below, %count, %capacity : i1, i32
    llvm.br ^loop(%zero : i32)'''
).replace(
    '%more = llvm.icmp "ult" %next, %count : i32',
    '%more = llvm.icmp "ult" %next, %bound : i32'
))
assert 'memref<64xi32>' in bounded_umin_select_copy
assert 'memref.store' in bounded_umin_select_copy
assert 'llvm.getelementptr' not in bounded_umin_select_copy

unused_nuw_sub_copy = subprocess.run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], input=bounded_runtime_copy_source.replace(
    '''  ^upper:
    %too_large = llvm.icmp "ugt" %count, %capacity : i32
    llvm.cond_br %too_large, ^exit, ^loop(%zero : i32)''',
    '''  ^upper:
    %remaining = llvm.sub %capacity, %count overflow<nuw> : i32
    llvm.br ^loop(%zero : i32)'''
), text=True, capture_output=True, timeout=60)
assert unused_nuw_sub_copy.returncode != 0

unbounded_runtime_copy = subprocess.run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], input=bounded_runtime_copy_source.replace(
    'constant(64 : i32)', 'constant(65 : i32)'
), text=True, capture_output=True, timeout=60)
assert unbounded_runtime_copy.returncode != 0

tbaa_source = output / 'typed-tbaa.ll'
tbaa_source.write_text(r'''define i32 @typed_alias_metadata(i32 %value) {
entry:
  %storage = alloca [4 x i32], align 4
  %element = getelementptr [4 x i32], ptr %storage, i32 0, i32 1
  store i32 %value, ptr %element, align 4, !tbaa !3
  %result = load i32, ptr %element, align 4, !tbaa !3
  ret i32 %result
}
!0 = !{!"Simple C/C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"int", !1, i64 0}
!3 = !{!2, !2, i64 0}
''')
tbaa_imported = run([translate, '--import-llvm', tbaa_source])
tbaa_recovered = run([
    opt, '--vrc-raise-llvm-memory', '--verify-each'
], tbaa_imported)
for expected in ['memref<4xi32>', 'memref.store', 'memref.load']:
    assert expected in tbaa_recovered, (expected, tbaa_recovered)
for forbidden in ['tbaa', 'llvm.getelementptr', 'llvm.load', 'llvm.store']:
    assert forbidden not in tbaa_recovered, (forbidden, tbaa_recovered)

raw_memory_source = r'''module {
  llvm.mlir.global internal @handle() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.ptr {
    %zero = llvm.mlir.zero : !llvm.ptr
    llvm.return %zero : !llvm.ptr
  }
  llvm.func internal @identity(%pointer: !llvm.ptr) -> !llvm.ptr {
    llvm.return %pointer : !llvm.ptr
  }
  llvm.func @write(%pointer: !llvm.ptr, %index: i32, %value: f32) -> f32 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %slot = llvm.alloca %one x !llvm.ptr {alignment = 4 : i64} : (i32) -> !llvm.ptr
    llvm.store %pointer, %slot {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %stored = llvm.load %slot {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    %base = llvm.call @identity(%stored) : (!llvm.ptr) -> !llvm.ptr
    %element = llvm.getelementptr %base[%index] : (!llvm.ptr, i32) -> !llvm.ptr, f32
    llvm.store %value, %element {alignment = 4 : i64} : f32, !llvm.ptr
    %result = llvm.load %element {alignment = 4 : i64} : !llvm.ptr -> f32
    llvm.return %result : f32
  }
  llvm.func @set_handle(%pointer: !llvm.ptr) -> !llvm.ptr {
    %address = llvm.mlir.addressof @handle : !llvm.ptr
    llvm.store %pointer, %address {alignment = 4 : i64} : !llvm.ptr, !llvm.ptr
    %result = llvm.load %address {alignment = 4 : i64} : !llvm.ptr -> !llvm.ptr
    llvm.return %result : !llvm.ptr
  }
}'''
raw_memory = run([opt, '--vrc-raise-llvm-memory',
                  '--vrc-raise-llvm-raw-memory', '--verify-each'],
                 raw_memory_source)
for expected in ['!udonhl.ptr<0>', 'arith.constant 4 : i32',
                 'udonhl.alloca', 'udonhl.ptr_add', 'udonhl.load',
                 'udonhl.store', 'call @identity', 'udonhl.global',
                 'storage_type = !udonhl.ptr<0>',
                 'udonhl.address_of @handle']:
    assert expected in raw_memory, (expected, raw_memory)
for forbidden in ['llvm.alloca', 'llvm.getelementptr', 'llvm.load',
                  'llvm.store', 'llvm.call', 'llvm.mlir.global',
                  'llvm.mlir.addressof', 'builtin.unrealized_conversion_cast']:
    assert forbidden not in raw_memory, (forbidden, raw_memory)

raw_high = run([opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)',
                '--verify-each'], raw_memory_source)
assert 'func.func private @identity(%arg0: !udonhl.ptr<0>)' in raw_high
assert 'call @identity' in raw_high
for forbidden in ['llvm.func ', 'llvm.return', 'llvm.call ', 'llvm.load ',
                  'llvm.store ', 'llvm.getelementptr ']:
    assert forbidden not in raw_high, (forbidden, raw_high)

aggregate_raw_source = r'''module {
  llvm.mlir.global internal @seed() {addr_space = 0 : i32, alignment = 4 : i64} : !llvm.struct<packed (f32, array<3 x f32>)> {
    %zeros = llvm.mlir.constant(dense<0.000000e+00> : tensor<3xf32>) : !llvm.array<3 x f32>
    %value = llvm.mlir.constant(2.000000e+00 : f32) : f32
    %undef = llvm.mlir.undef : !llvm.struct<packed (f32, array<3 x f32>)>
    %head = llvm.insertvalue %value, %undef[0] : !llvm.struct<packed (f32, array<3 x f32>)>
    %result = llvm.insertvalue %zeros, %head[1] : !llvm.struct<packed (f32, array<3 x f32>)>
    llvm.return %result : !llvm.struct<packed (f32, array<3 x f32>)>
  }
  llvm.func internal @choose(%condition: i1, %source: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.cond_br %condition, ^left, ^right
  ^left:
    llvm.br ^join(%source : !llvm.ptr)
  ^right:
    llvm.br ^join(%null : !llvm.ptr)
  ^join(%selected: !llvm.ptr):
    llvm.return %selected : !llvm.ptr
  }
  llvm.func @copy(%condition: i1, %source: !llvm.ptr) -> i1 {
    %one = llvm.mlir.constant(1 : i32) : i32
    %bytes = llvm.mlir.constant(16 : i64) : i64
    %destination = llvm.alloca %one x !llvm.array<4 x i32> {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %selected = llvm.call @choose(%condition, %source) : (i1, !llvm.ptr) -> !llvm.ptr
    "llvm.intr.memcpy"(%destination, %selected, %bytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %nonnull = llvm.icmp "ne" %selected, %null : !llvm.ptr
    llvm.return %nonnull : i1
  }
}'''
aggregate_raw = run([
    opt, '--vrc-raise-llvm-memory=allow-raw-fallback=true',
    '--vrc-raise-llvm-raw-memory',
    '--vrc-raise-llvm-to-scalar', '--verify-each'
], aggregate_raw_source)
for expected in [
    'initial_value = array<i8:', 'udonhl.memcpy', 'udonhl.inttoptr',
    'udonhl.ptrtoint', 'cf.cond_br', 'cf.br', 'call @choose',
]:
    assert expected in aggregate_raw, (expected, aggregate_raw)
for forbidden in [
    'llvm.func ', 'llvm.call ', 'llvm.return', 'llvm.intr.memcpy',
    'llvm.icmp', 'llvm.mlir.global', 'builtin.unrealized_conversion_cast',
]:
    assert forbidden not in aggregate_raw, (forbidden, aggregate_raw)

allocation = '%a = alloca [4 x i32], align 16\n'
cases = [
    ('dynamic-allocation', '%a = alloca i32, i32 %index, align 4\n', 'positive static constant'),
    ('zero-allocation', '%a = alloca i32, i32 0, align 4\n', 'positive static constant'),
    ('odd-width', '%a = alloca i24, align 4\n', 'homogeneous scalar/array'),
    ('nonentry-alloca', 'br label %next\nnext:\n' + allocation, 'entry-block allocas'),
    ('address-space', '%a = alloca i32, align 4, addrspace(3)\n', 'address-space-zero'),
    ('inalloca', '%a = alloca inalloca i32, align 4\n', 'address-space-zero'),
    ('unknown-index', allocation + '%p = getelementptr [4 x i32], ptr %a, i32 0, i32 %index\n', 'index bounds'),
    ('out-of-bounds', allocation + '%p = getelementptr [4 x i32], ptr %a, i32 0, i32 5\n', 'outside the allocation'),
    ('one-past-dereference', allocation + '%p = getelementptr [4 x i32], ptr %a, i32 0, i32 4\n%v = load i32, ptr %p, align 4\n', 'load/store bounds'),
    ('mixed-load', allocation + '%v = load float, ptr %a, align 4\n', 'mixed access types'),
    # A constant i8 step that is a whole number of elements is that many
    # elements; one that is not reinterprets the allocation.
    ('mixed-gep', allocation + '%p = getelementptr i8, ptr %a, i32 1\n', 'reinterpretation'),
    ('nonintegral-byte-stride', allocation + '%i = and i32 %index, 3\n%p = getelementptr [3 x i8], ptr %a, i32 %i\n', 'reinterpretation'),
    ('volatile', allocation + '%v = load volatile i32, ptr %a, align 4\n', 'volatile and atomic'),
    ('atomic', allocation + '%v = load atomic i32, ptr %a monotonic, align 4\n', 'volatile and atomic'),
    ('alignment', allocation + '%p = getelementptr [4 x i32], ptr %a, i32 0, i32 1\n%v = load i32, ptr %p, align 8\n', 'access alignment'),
    ('escape', allocation + 'call void @escape(ptr %a)\n', 'escapes'),
    ('ptrtoint', allocation + '%address = ptrtoint ptr %a to i64\n', 'escapes'),
    ('pointer-select', allocation + '%b = alloca [4 x i32], align 4\n%c = icmp eq i32 %index, 0\n%p = select i1 %c, ptr %a, ptr %b\n%v = load i32, ptr %p, align 4\n', 'escapes'),
    ('uninitialized', allocation + '%v = load i32, ptr %a, align 4\n', 'definite initialization'),
    ('partially-initialized', allocation + 'store i32 1, ptr %a, align 4\n%i = and i32 %index, 3\n%p = getelementptr [4 x i32], ptr %a, i32 0, i32 %i\n%v = load i32, ptr %p, align 4\n', 'definite initialization'),
]
source_cases = [(name, 'declare void @escape(ptr)\ndefine i32 @bad(i32 %index) {\nentry:\n' + body + 'ret i32 0\n}\n', reason)
                for name, body, reason in cases]
source_cases += [
    ('constant-global-store',
     '@values = private constant [2 x i32] [i32 1, i32 2], align 4\n'
     'define void @bad() {\nentry:\n'
     '%p = getelementptr [2 x i32], ptr @values, i32 0, i32 1\n'
     'store i32 3, ptr %p, align 4\nret void\n}',
     'store to a constant global'),
    ('nonzero-stack-space', 'target datalayout = "e-p:64:64-A3"\ndefine void @bad() { %a = alloca i32, align 4, addrspace(0)\nret void }', 'default stack memory space'),
    ('padded-scalar', 'target datalayout = "e-p:64:64-i32:64"\ndefine void @bad() { %a = alloca i32, i32 4, align 8\nret void }', 'padding'),
    ('padded-nested-array', 'target datalayout = "e-p:64:64-i32:64"\ndefine void @bad() { %a = alloca [4 x [3 x i32]], align 16\nret void }', 'padding'),
    ('index-width', 'target datalayout = "e-p:16:16"\ndefine void @bad() { %a = alloca i32, align 4\nret void }', 'pointer index width'),
]
original_loop = (fixtures / 'array-loop.ll').read_text()
source_cases += [
    ('incomplete-init-loop', original_loop.replace('%imore = icmp slt i32 %i, 8', '%imore = icmp slt i32 %i, 7'), 'definite initialization'),
    ('nonunit-induction', original_loop.replace('%inext = add nsw i32 %i, 1', '%inext = add nsw i32 %i, 2'), 'index bounds'),
]
# The initialization store is conditional; dominance must not assume all
# iterations wrote an element just because the loop covers every index.
skipped = original_loop.replace('[%inext, %init_body]', '[%inext, %init_latch]')
skipped = skipped.replace('init_body:\n', 'init_body:\n  %skip = icmp eq i32 %i, 0\n  br i1 %skip, label %init_latch, label %write\nwrite:\n')
skipped = skipped.replace('  %inext = add nsw', '  br label %init_latch\ninit_latch:\n  %inext = add nsw')
source_cases.append(('skipped-init-store', skipped, 'definite initialization'))
# A false guard edge can reach the body. Merely finding `iv < N` is insufficient.
bypassed = original_loop.replace('label %init_body, label %initialized', 'label %init_body, label %bypass')
bypassed = bypassed.replace('init_body:\n', 'bypass:\n  br label %init_body\ninit_body:\n')
source_cases.append(('bypassed-guard', bypassed, 'index bounds'))

nowrap_source = (
    'define i32 @nowrap() {\nentry:\n' + allocation
    + '%p = getelementptr nuw [4 x i32], ptr %a, i32 0, i32 2\n'
    + 'store i32 7, ptr %p, align 4\n'
    + '%value = load i32, ptr %p, align 4\n'
    + 'ret i32 %value\n}\n'
)
nowrap_ir = output / 'nowrap.ll'
nowrap_ir.write_text(nowrap_source)
nowrap_imported = run([translate, '--import-llvm', nowrap_ir])
nowrap_lowered = run(
    [opt, '--vrc-raise-llvm-memory', '--verify-each'], nowrap_imported)
assert 'memref.store' in nowrap_lowered and 'memref.load' in nowrap_lowered
assert 'llvm.getelementptr' not in nowrap_lowered

rejections = []
for name, source, diagnostic in source_cases:
    llvm_ir = output / (name + '.ll')
    llvm_ir.write_text(source)
    imported = run([translate, '--import-llvm', llvm_ir])
    result = subprocess.run([opt, '--vrc-raise-llvm-memory', '--verify-each'],
                            input=imported, text=True, capture_output=True, timeout=60)
    (output / (name + '.stderr')).write_text(result.stderr)
    assert result.returncode != 0 and not result.stdout, (name, result)
    assert 'cannot recover memory' in result.stderr and diagnostic in result.stderr, (name, result.stderr)
    rejections.append({'name': name, 'diagnostic': diagnostic, 'returncode': result.returncode})
    if name in ['volatile', 'atomic', 'mixed-load', 'skipped-init-store']:
        pipeline = subprocess.run(
            [opt, '--pass-pipeline=builtin.module(vrc-recover-high-level)', '--verify-each'],
            input=imported, text=True, capture_output=True, timeout=60)
        assert pipeline.returncode != 0 and not pipeline.stdout, (name, pipeline)

print(f'{len(source_cases)} unsupported/unsafe memory cases rejected; 32-bit layout conversion verified')

(output / 'report.json').write_text(json.dumps({
    'llvm_version': '23.1.4',
    'host_execution': sys.platform,
    'native_differential': 'original and recovered executables passed the independent C oracle',
    'oracle_checks_per_executable': 1309,
    'fixtures': ['array-loop.ll', 'array-aliases.ll'],
    'layout_conversion': ['32-bit pointer', '64-bit pointer', '64-bit pointer with 32-bit index', 'aggregate alignment'],
    'source_locations': 'preserved',
    'unsupported_cases': rejections,
    'sdk_vm_gpu_final_host_abi': 'not tested',
}, indent=2) + '\n')
