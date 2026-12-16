"""Print a long CFG that reclassifies a previously visited Device cell."""

# First visits to a long chain are progress. Classifying its shared cell as
# a Device resource at the end also legitimately revisits every earlier read.
block_count = 10_010
chain = "".join(
    f'  ^step{n}:\n    %read{n} = "udonhl.load"(%slot) '
    '<{alignment = 4 : i64}> : (!udonhl.ptr<0>) -> !udonhl.ptr<0>\n'
    f"    cf.br ^step{n + 1}\n"
    for n in range(block_count)
)
print(f"""\
module {{
  func.func private @clCreateBuffer() -> !udonhl.ptr<0>
  func.func private @clReleaseMemObject(!udonhl.ptr<0>) -> i32
  func.func @Runner() -> i32 attributes {{udoncl.export}} {{
    %zero = arith.constant 0 : i32
    %four = arith.constant 4 : i32
    %slot = "udonhl.alloca"(%four) <{{alignment = 4 : i64}}> : (i32) -> !udonhl.ptr<0>
    %null = "udonhl.inttoptr"(%zero) : (i32) -> !udonhl.ptr<0>
    "udonhl.store"(%null, %slot) <{{alignment = 4 : i64}}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %buffer = func.call @clCreateBuffer() : () -> !udonhl.ptr<0>
    cf.br ^step0
{chain}  ^step{block_count}:
    "udonhl.store"(%buffer, %slot) <{{alignment = 4 : i64}}> : (!udonhl.ptr<0>, !udonhl.ptr<0>) -> ()
    %status = func.call @clReleaseMemObject(%buffer) : (!udonhl.ptr<0>) -> i32
    return %status : i32
  }}
}}
""", end="")
