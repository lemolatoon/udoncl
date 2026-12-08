# A freestanding Host C library

This example exports `SquarePlusOne` and `EchoString` from plain Host C.
It uses UdonCL's export and string declarations and compiles without
Device code or additional libraries.

Configure with the installed UdonCL SDK and its matching compiler tools.
See the [developer guide](../../docs/development.md) for SDK setup.

```powershell
cmake -S examples/hello-kernel -B build/hello-kernel-cmake -G Ninja `
  -DCMAKE_PREFIX_PATH="<udoncl-sdk>" `
  -DUDONCL_CLANG_EXECUTABLE="<llvm-sdk>/bin/clang.exe" `
  -DUDONCL_LLVM_LINK_EXECUTABLE="<llvm-sdk>/bin/llvm-link.exe"
cmake --build build/hello-kernel-cmake --target hello-unity-library
```

In a Unity project with the UdonCL package, open **Tools → udoncl → Import
Artifacts...** and select
`build/hello-kernel-cmake/udoncl/hello-unity-library/artifact`.
The importer generates `UdonclHelloKernelBinding`. Calling
`TrySquarePlusOne(3.0f, out result)` returns status zero and sets `result`
to `10.0f`.
