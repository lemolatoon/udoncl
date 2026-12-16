"""Print a Host function long enough to insert three cooperative checkpoints."""

checkpoint_operations = []
previous = '%arg0'
for index in range(320):
    result_name = f'%value{index}'
    checkpoint_operations.append(
        f'    {result_name} = arith.addi {previous}, %arg0 : i32'
    )
    previous = result_name
checkpoint_source = (
    'module {\n'
    '  func.func @long_host(%arg0: i32) -> i32 attributes {\n'
    '    vrc.async_effect = "may_suspend"\n'
    '  } {\n'
    + '\n'.join(checkpoint_operations)
    + f'\n    return {previous} : i32\n'
    '  }\n'
    '}\n'
)
print(checkpoint_source, end="")
