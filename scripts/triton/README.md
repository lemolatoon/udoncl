# Triton Python to TTIR

Use the upstream Triton 3.9.0 Python package to export a kernel as textual TTIR. The export uses the SM80 frontend configuration and runs the standard TTIR optimization stage. It can run without an active CUDA driver. The source file runs as a Python module, so use kernel files you trust.

The upstream [Triton 3.9.0 wheels](https://pypi.org/project/triton/3.9.0/#files)
support CPython 3.11 through 3.15 on Linux. On Windows, open a WSL shell at
the repository root. Run these commands with a supported Python interpreter
on Linux or in WSL.

```sh
python3 -m venv ~/.local/share/udoncl-triton
~/.local/share/udoncl-triton/bin/python -m pip install triton==3.9.0
~/.local/share/udoncl-triton/bin/python scripts/triton/export_ttir.py \
  tests/infrastructure/triton/vector_add.py --kernel-name add_kernel \
  --signature '*fp32,*fp32,*fp32,i32,256' --num-warps 4 \
  --grid 'arg3 / 256 + (arg3 % 256 != 0),1,1' \
  --output vector_add.ttir --launch-metadata vector_add.json
```

The signature uses Triton scalar and pointer spellings and numeric literals for specialized arguments. In this example the literal `256` specializes `BLOCK_SIZE`, while `i32` leaves `n_elements` as a launch argument. The three grid expressions can refer to scalar Python parameters by name or by zero-based position among the remaining launch arguments. The exporter writes positional references to the optional JSON sidecar. The TTIR file is independent of the sidecar.

Verify the export with `~/.local/share/udoncl-triton/bin/python tests/infrastructure/triton/export_ttir.py`.

## Use a Triton library from Host C

After installing LLVM/MLIR, install the pinned native Triton dialect SDK with
`python scripts/install_triton.py --jobs 2`. The installer fetches the locked
upstream revision and builds the static IR library in `.deps/triton`. Use
`python scripts/install_triton.py --check` to verify an existing SDK.

`cmake --preset udoncl` detects the installed SDK. Set
`-DUDONCL_ENABLE_TRITON=ON` to require Triton, or `-DUDONCL_ENABLE_TRITON=OFF`
to omit it. Use `-DUDONCL_TRITON_ROOT=<install-prefix>` for a separate install.
To switch an existing CMake cache from a source checkout to the installed
SDK, clear that setting with `-DUDONCL_TRITON_SOURCE_DIR:PATH=` or configure
with `cmake --fresh --preset udoncl`. The `UDONCL_TRITON_SOURCE_DIR` option
continues to accept a checkout at the pinned revision.

In the CMake consumer, set `UDONCL_TRITON_PYTHON_EXECUTABLE` to the
Python executable where you installed Triton. From a Windows CMake build using
WSL, also set `UDONCL_TRITON_WSL_DISTRIBUTION` to the distribution name and use
the absolute Linux path to that Python executable.

```cmake
udoncl_add_triton_library(vector_add
  SOURCE vector_add.py KERNEL_NAME add_kernel
  SIGNATURE "*fp32,*fp32,*fp32,i32,256" NUM_WARPS 4
  GRID "n_elements / 256 + (n_elements % 256 != 0),1,1"
  BUFFER_SIZES 259 259 259)
udoncl_add_unity_library(vector_add_demo
  HOST_LIBRARIES host UdonCL::OpenCLRuntime vector_add
  DEVICE_LIBRARIES vector_add)
```

`BUFFER_SIZES` lists capacities in elements, one per pointer argument in
kernel order. For a fixed grid, the compiler validates the number of Triton
programs against those bounds. For the bounded vector-add grid shown here, it
uses the output capacity to lower two programs and checks the runtime count
before launching. For a pre-generated input, replace `SOURCE`,
`KERNEL_NAME`, `SIGNATURE`, `NUM_WARPS` and `GRID` with `TTIR vector_add.ttir`
and `LAUNCH_METADATA vector_add.json`. Fixed grids follow the kernel's launch
contract. The supported runtime grid is the ceiling division of a bounded
count by the kernel's tile size. List local Python imports under `DEPENDS` to
rebuild when those files change.

An FP32 `tl.dot` with `input_precision="ieee"` can use a fixed one- or
two-dimensional grid. Each program stores one output tile, and the launch
must cover the dense row-major output exactly once. Static affine strides,
rectangular edge masks, zero-filled inner tails and a loaded or uniform
accumulator are supported. A static loop can carry the accumulator across K
tiles. Its earlier tiles cover the full block and its last tile can use a
zero-filled tail. The fragment shader accumulates in lane order and maps
neighboring fragments to neighboring output columns. It hoists the input row
and column address calculation before the inner loop.

The accumulator seeds the sum before its first K product, including when it
comes from a loaded matrix. `input_precision="ieee"` selects full-width FP32
inputs. Fragment arithmetic follows the target shader's numerical rules.
D3D11 arithmetic flushes FP32 subnormal operands and results to signed zero.
Fused operations and accumulation order can also differ from CUDA with normal
inputs. [Direct3D 11 floating-point rules](https://learn.microsoft.com/en-us/windows/win32/direct3d11/floating-point-rules)

A row-wise FP32 `tl.sum` can load a contiguous tile from each row, optionally
square the values, and store one output per row. Use the fixed grid
`(rows, 1, 1)` and give the input and output capacities in `BUFFER_SIZES`.
A dynamic column count can mask lanes with `column < count`. The explicit
uniform `other` value contributes to the sum for each masked lane.

Tiles longer than 8192 lanes use partial Device draws followed by a completion
draw. To also limit the cost of each draw, set the Unity library's
`DEVICE_WORK_BUDGET` with `device_cost` and optionally `fragment_weight`.
The compiler accounts for worst-case texel loads plus the configured cost per
output fragment. It evaluates the aggregate draw cost before admitting the
sequence as one Host enqueue, with partial sums in private textures. When
that aggregate exceeds the slice budget, the complete enqueue issues on an
empty slice and can exceed it. If the budget cannot fit the completion or the
required stages, compilation fails. Splitting changes the grouping of FP32
additions, so compare results with an appropriate floating-point tolerance.

`tl.trans` can exchange the axes of a single dense FP32 tile before a dense
store. With one Triton program, the compiler fuses the permutation and
subsequent pointwise FP32 arithmetic in Linalg and emits a single gather
shader. The same layout lowering accepts a standard `linalg.generic` graph
over static FP32 matrix tensors through `udoncl-opt --vrc-lower-linalg-gather`.

The physical layout planner can transpose a compiler-owned intermediate
texture when it proves the writer and every reader use the same mapping.
Eligibility requires a private resource with no transfers or captured
dispatch sites.

Declare the launcher in Host C and pass the same `cl_program`, command queue,
and buffer handles you use for other OpenCL calls.

```c
extern cl_int add_kernel_launch(cl_program program, cl_command_queue queue,
                                cl_mem x, cl_mem y, cl_mem output,
                                cl_int n_elements);
```

The launcher is linked from LLVM-dialect MLIR. It sets each kernel argument,
enqueues the proven Device grid, and releases the temporary `cl_kernel`. See
[`launch.c`](../../tests/infrastructure/triton/launch.c) for the full C example. A Host that
manages its own handle can call `clCreateKernel(program, "add_kernel", &status)`
and set the same arguments in order. In this example the OpenCL dispatch uses
one dimension, a global size of 259 and a local size of 1. The Triton grid
describes logical programs, and UdonCL's dispatch geometry describes the
output lanes. The `n_elements` argument still supplies the kernel's mask.

Use `CONFIGURE_DEVICE` when a configure-time consumer needs the lowered
device MLIR as an input. The `UDONCL_TRITON_DEVICE_MLIR` target property
gives its path. The configure step reuses the output while the source and
compiler inputs match, and CMake reconfigures when a tracked input changes.
