# Find a median with UdonLibC

This Host C example calls `qsort` from UdonLibC to find the median of three
signed 32-bit integers. The generated binding exposes
`MedianOfThree(int first, int second, int third)`. For example,
`MedianOfThree(9, -4, 2)` returns `2`.

The CMake project links `UdonLibC::libc`, which supplies `<stdlib.h>` and the
implementation of `qsort`. The comparator uses comparisons so it works even
when the inputs include both `INT32_MIN` and `INT32_MAX`.

## Build and import

From the repository root, install the SDK from your configured compiler build
and build the example. The commands below use the default compiler build
directory and pinned LLVM tools on Windows.

```powershell
cmake --install build/udoncl --prefix "$PWD/build/udoncl-sdk" --component UdonCLCompiler
cmake -S examples/udonlibc -B build/udonlibc -G Ninja `
  "-DCMAKE_PREFIX_PATH=$PWD/build/udoncl-sdk" `
  "-DUDONCL_CLANG_EXECUTABLE=$PWD/.deps/llvm23/bin/clang.exe" `
  "-DUDONCL_LLVM_LINK_EXECUTABLE=$PWD/.deps/llvm23/bin/llvm-link.exe"
cmake --build build/udonlibc --target udonlibc-example
```

In a Unity project with the UdonCL package installed, select
**Tools → udoncl → Import Artifacts...** and import
`build/udonlibc/udoncl/udonlibc-example/artifact`.
Use the generated `UdonLibCMedianBinding` from UdonSharp to call the
synchronous `MedianOfThree` method.
