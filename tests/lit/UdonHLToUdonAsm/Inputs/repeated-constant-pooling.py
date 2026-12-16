"""Print a synthetic MLIR input for the repeated constant pooling regression."""

# Repeated identities share one resident constant slot.  The maximum Udon heap
# is large enough that this fixture does not need the rematerialization
# alternative, but constant pooling must still deduplicate both SSA values.
repeated_constant_lines = [
    'module attributes {vrc.external_raw_heap_initialization} {',
    '  func.func @many_constants() -> i32 attributes {vrc.export_id = 1 : i32} {',
    '    %acc0 = arith.constant 0 : i32',
]
for index in range(1, 521):
    repeated_constant_lines.extend([
        f'    %left{index} = arith.constant {index} : i32',
        f'    %right{index} = arith.constant {index} : i32',
        f'    %pair{index} = arith.addi %left{index}, %right{index} : i32',
        f'    %acc{index} = arith.addi %acc{index - 1}, %pair{index} : i32',
    ])
repeated_constant_lines.extend([
    '    return %acc520 : i32',
    '  }',
    '}',
])
print("\n".join(repeated_constant_lines))
