# Dependencies and redistribution

- LLVM / MLIR / Clang: 23.1.4, Apache-2.0 WITH LLVM-exception.
  https://github.com/llvm/llvm-project/blob/llvmorg-23.1.4/LICENSE.TXT
  Source/commit are pinned in cmake/llvm-lock.json. The local `.deps` directory
  is ignored by Git. Retain upstream notices when redistributing binaries.
- LLVM FileCheck driver: `third_party/llvm-project` vendors
  `llvm/utils/FileCheck/FileCheck.cpp` and `LICENSE.TXT` from the commit in
  cmake/llvm-lock.json (file digests in its `SOURCE.json`). The official Linux
  release archive ships the FileCheck library but not the tool, so the test
  build compiles this driver when the SDK exports no `FileCheck` target.
- LFM2.5-1.2B-JP model fixture: `LiquidAI/LFM2.5-1.2B-JP-202606-ONNX` at
  revision `01b5a0a33d22253d5ee52b367d2375eeb113b7cd` (base model
  `LiquidAI/LFM2.5-1.2B-JP-202606`). `scripts/fetch_lfm2_onnx.py` and
  `scripts/fetch_lfm2_tokenizer.py` download the Q4 graph, its external-data
  file and the tokenizer files, verify the pinned sizes and SHA-256 digests,
  and cache them in the ignored `.deps/models`. The model is licensed under the
  LFM Open License v1.0 (Hub license id `lfm1.0`; text in `LICENSE` at that
  revision), which grants commercial use only below a revenue threshold. Model
  files are not committed or redistributed by this repository; review that
  license before shipping weights in a build.
- CLIP ViT-L/14 tokenizer fixture: `openai/clip-vit-large-patch14` at
  revision `32bd64288804d66eefd0ccbe215aa642df71cc41` (its Hub metadata
  declares no license) and the `tokenizer/` files of
  `stable-diffusion-v1-5/stable-diffusion-v1-5` at revision
  `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` (CreativeML OpenRAIL-M).
  `scripts/fetch_clip_tokenizer.py` downloads them, verifies the pinned sizes
  and SHA-256 digests and caches them in the ignored `.deps/models`. They are
  not committed; tokenizer tables generated from them in a build embed the
  vocabulary and merges.
- CMake, Ninja, Python and Git are build tools installed separately.
- Picolibc: 1.8.12 (tag `1.8.12`, commit
  `2ae376c6cdf4fef90ca2388ecf7a07457fa63cff`), https://github.com/picolibc/picolibc,
  from the release tarball `picolibc-1.8.12.tar.xz` (SHA-256
  `64e8c412e1c40fa6eb1a72d2b5cdbcbfe6ceca4cbea454edbad54557ffc747fa`).
  `third_party/picolibc` vendors, unmodified and in the upstream layout, only
  the `libc/` string, ctype, stdlib, errno, strto*, nano-malloc, `bsearch.c`
  (`libc/search`) and header files that UdonLibC uses, the tinystdio printf engine (`libc/stdio`
  `vfprintf.c` with its `vfprintf_*.c` fragments, `vfiprintf.c`,
  `ultoa_invert.c`, `dtoa.h`, `dtoa_engine.c` and `dtox_engine.c`) with the
  headers it includes (`libm/common/math_config.h`, `libc/stdlib/local.h`,
  `libc/include/math.h`, `fenv.h` and their `machine/` headers), plus
  `picolibc.h.in` and `COPYING.picolibc`; file digests are in its
  `SOURCE.json`. UdonLibC's `qsort` (`libraries/udonlibc/src/stdlib/qsort.c`
  and `qsort_body.h`) is derived from Picolibc's `libc/search/qsort.c`, not
  vendored, and keeps its University of California 3-clause notice.
  Licenses are per file: mostly BSD-style (3-clause and
  2-clause, including University of California and NetBSD Foundation
  notices; the printf files carry the 3-clause notices of Alexander Popov,
  Joerg Wunsch, Helmut Wallner, Dmitry Xmelkov and Keith Packard, and
  `math_config.h` that of Arm), the permissive notice of SiFive (`fenv.h`)
  and permissive Newlib notices (Cygnus Support, Red Hat, Arm and others). `COPYING.picolibc` lists every file's copyright and
  license; retain these notices when redistributing builds. The UdonCL
  install puts it into `share/licenses/UdonCL/Picolibc.COPYING` next to the
  UdonLibC headers and link library built from these files.
- Unity, VRChat Worlds SDK and UdonSharp are not vendored here.
  SDK/package versions and their license terms must be recorded when P0 imports
  actual dependencies. No verified SDK version is currently asserted.
- CI uses actions/checkout, actions/setup-python, actions/cache and
  ilammy/msvc-dev-cmd. Review their upstream licenses when maintaining CI.

The optional TTIR frontend builds the MIT-licensed [Triton v3.9.0](https://github.com/triton-lang/triton/tree/v3.9.0)
`tt` dialect against UdonCL's pinned LLVM/MLIR SDK, including native Windows.
Set CMake's `UDONCL_TRITON_SOURCE_DIR` to a v3.9.0 Git checkout to enable it.
The compiler install includes `share/licenses/UdonCL/Triton.LICENSE` when enabled.
To export TTIR from Python on Linux or WSL, see [Triton Python to TTIR](../scripts/triton/README.md).

The repository's own distribution license has not been selected. This file does
not relicense PLAN.md or claim rights to redistribute the Unity/VRChat SDK.
