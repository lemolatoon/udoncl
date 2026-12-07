# Rust bitflags to Udon Assembly

This example uses the `bitflags` crate from a `no_std` Rust library.
`ToggleMode` accepts an `i32` containing READ (1), WRITE (2), and EXECUTE
(4), discards unknown flags, then toggles WRITE. For example, `0` becomes
`2`, `2` becomes `0`, and `0x85` becomes `7`.

## Build

From the repository root, build the UdonCL tools `vrccl`, `vrc-opt`, and
`vrc-translate` in a configured compiler build. Use Python 3.9 or newer
and a Rust toolchain with Cargo. The example was developed with Rust 1.94.1.

```sh
cmake -S examples/rust-bitflags -B build/rust-bitflags
cmake --build build/rust-bitflags --target rust-bitflags-unity-library
```

The example looks for the tools under `build/udoncl` by default. Pass
`-DUDONCL_BUILD_DIR=/path/to/compiler-build` at configure time to use a
different compiler build.

The build runs `cargo build --locked --release --lib` with LLVM IR emission
enabled for that process. It selects the example's `.ll` from Cargo's output
and saves it as `build/rust-bitflags/rust-bitflags.ll`. Cargo's library and
metadata files stay in the temporary Cargo build. The existing LLVM importer,
scalar recovery, and Artifact stages generate the Unity library under
`build/rust-bitflags/artifact/`, including `host.uasm` and `manifest.json`.

## Run the SDK VM test

With the repository's Unity validation settings configured, run the focused
test on the generated artifact. The command opens a separate test project.

```sh
python scripts/unity/check_rust_bitflags.py --artifact build/rust-bitflags/artifact --output build/rust-bitflags-vm
```
