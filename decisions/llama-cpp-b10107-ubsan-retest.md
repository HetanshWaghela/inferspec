# llama.cpp b10107 UBSan retest

- **Status:** `PAUSE`; the known graph-size undefined behavior remains reproducible in the
  requested upstream release
- **Task:** `W0`
- **Source under test:** unmodified llama.cpp `b10107` at
  `c0bc8591e8815c63cb01dd3f051a8b0df02501c9`, tree
  `3eb217bb7164e734efc247c14744976e468cce9b`
- **Decision owner:** InferSpec architect
- **Retest date:** 2026-07-26

## Decision

Do not treat b10107 as an upstream UBSan closure. The original b9986 pause remains in force, and
W4 is not authorized on the assumption that this release fixed the sanitizer finding. No source
patch, sanitizer suppression, source re-pin, adapter-identity change, or W4 implementation is
authorized by this record.

The existing adapter's Cargo build is deliberately locked to the separately identified
`b9986+inferspec.ggml-graph-size-defined-arithmetic.v1` source policy. Replacing its source in
place would misstate that identity. This retest therefore used an isolated upstream checkout and
the same CPU-only native UBSan build controls. It directly exercised the public
`ggml_graph_overhead_custom` entry point that the original model-initialization reproduction reaches
through `ggml_graph_nbytes`. The first unsuppressed diagnostic is sufficient to decide whether the
known pause has lifted; it is not a claim that every later adapter lifecycle path or UB family was
executed on this host.

## Source and build identity

The source was cloned into an isolated temporary directory from the official upstream URL, checked
out detached at the commit above, and confirmed by `git describe --tags --exact-match HEAD` as
`b10107`. The checkout was clean before the build.

The native build used CMake 4.4.0 and Ninja 1.13.2 on macOS 26.5.2 / Darwin arm64, with Apple
Clang 21.0.0.21000101. It matched the repository's CPU-only CMake controls: static libraries,
`Release`, `GGML_NATIVE=OFF`, `GGML_CPU=ON`, `GGML_CPU_ALL_VARIANTS=OFF`,
`GGML_CPU_REPACK=OFF`, `GGML_ACCELERATE=OFF`, and every optional accelerator, RPC, BLAS, OpenMP,
and GPU backend disabled. Every one of the 192 entries in `compile_commands.json` contained:

```text
-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g
```

The full configured native build completed successfully. This retest did not run the Rust adapter:
official Rust does not provide UBSan instrumentation, and the checked-in adapter is identity-locked
to the b9986 candidate rather than stock b10107.

## Exact commands and validation evidence

The following commands used only paths under `/private/tmp` for the upstream checkout, CMake build,
and one-file harness; no generated source, build directory, binary, model, or engine output was
created inside the InferSpec worktree.

```sh
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git \
  /private/tmp/inferspec-w0-llama-cpp-b10107
git -C /private/tmp/inferspec-w0-llama-cpp-b10107 checkout --detach c0bc8591
git -C /private/tmp/inferspec-w0-llama-cpp-b10107 rev-parse HEAD
git -C /private/tmp/inferspec-w0-llama-cpp-b10107 rev-parse 'HEAD^{tree}'
git -C /private/tmp/inferspec-w0-llama-cpp-b10107 describe --tags --exact-match HEAD
```

Those identity commands printed, respectively:

```text
c0bc8591e8815c63cb01dd3f051a8b0df02501c9
3eb217bb7164e734efc247c14744976e468cce9b
b10107
```

The direct CMake invocation mirrored the repository's relevant CPU-only sanitizer definitions;
the omitted x86-specific `GGML_*` switches are inapplicable to this arm64 host:

```sh
cmake -S /private/tmp/inferspec-w0-llama-cpp-b10107 \
  -B /private/tmp/inferspec-w0-llama-cpp-b10107-build -G Ninja \
  -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_LLGUIDANCE=OFF -DLLAMA_TOOLS_INSTALL=OFF -DLLAMA_TESTS_INSTALL=OFF \
  -DLLAMA_ALL_WARNINGS=ON -DLLAMA_FATAL_WARNINGS=ON -DLLAMA_BUILD_NUMBER=10107 \
  -DLLAMA_BUILD_COMMIT=c0bc8591e8815c63cb01dd3f051a8b0df02501c9 \
  -DLLAMA_BUILD_MTMD=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
  -DGGML_STATIC=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_LTO=OFF \
  -DGGML_CCACHE=OFF -DGGML_CPU=ON -DGGML_CPU_HBM=OFF -DGGML_CPU_REPACK=OFF \
  -DGGML_CPU_KLEIDIAI=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_CANN=OFF \
  -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENMP=OFF \
  -DGGML_RPC=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_MUSA=OFF -DGGML_METAL=OFF \
  -DGGML_VULKAN=OFF -DGGML_WEBGPU=OFF -DGGML_ZDNN=OFF -DGGML_VIRTGPU=OFF \
  -DGGML_VIRTGPU_BACKEND=OFF -DGGML_SYCL=OFF -DGGML_OPENVINO=OFF \
  -DGGML_ET=OFF -DGGML_OPENCL=OFF -DGGML_HEXAGON=OFF -DGGML_ZENDNN=OFF \
  -DGGML_ALL_WARNINGS=ON -DGGML_FATAL_WARNINGS=ON \
  '-DCMAKE_C_FLAGS=-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g' \
  '-DCMAKE_CXX_FLAGS=-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g'
ninja -C /private/tmp/inferspec-w0-llama-cpp-b10107-build
```

The configured build completed with exit status zero. `compile_commands.json` contained 192 units;
the following audit reported zero units missing each required sanitizer flag:

```sh
jq -r 'length' /private/tmp/inferspec-w0-llama-cpp-b10107-build/compile_commands.json
jq -r '[.[] | select(((.arguments // (.command | split(" "))) \
  | index("-fsanitize=undefined")) | not)] | length' \
  /private/tmp/inferspec-w0-llama-cpp-b10107-build/compile_commands.json
jq -r '[.[] | select(((.arguments // (.command | split(" "))) \
  | index("-fno-sanitize-recover=all")) | not)] | length' \
  /private/tmp/inferspec-w0-llama-cpp-b10107-build/compile_commands.json
```

The output was `192`, `0`, and `0`; the same audit returned `0` missing
`-fno-omit-frame-pointer` and `-g`.

## Executed reproduction

The harness was compiled and linked with the same unsuppressed UBSan flags and the freshly built
`libggml-base.a`:

```cpp
#include <cstdio>

#include "ggml.h"

int main() {
    const size_t graph_overhead = ggml_graph_overhead_custom(32, false);
    std::printf("graph-overhead=%zu\\n", graph_overhead);
    return graph_overhead == 0 ? 1 : 0;
}
```

It ran with:

```text
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
```

The exact compile and execution commands were:

```sh
clang++ -std=c++17 -fsanitize=undefined -fno-sanitize-recover=all \
  -fno-omit-frame-pointer -g \
  -I/private/tmp/inferspec-w0-llama-cpp-b10107/ggml/include \
  /private/tmp/inferspec-w0-llama-cpp-b10107-graph-overhead.cpp \
  /private/tmp/inferspec-w0-llama-cpp-b10107-build/ggml/src/libggml-base.a \
  -o /private/tmp/inferspec-w0-llama-cpp-b10107-graph-overhead
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  /private/tmp/inferspec-w0-llama-cpp-b10107-graph-overhead
```

The process aborted with exit status 134 before normal output. Its complete relevant UBSan output
was:

```text
ggml/src/ggml.c:7305:33: runtime error: applying non-zero offset 96 to null pointer
==90948==WARNING: external symbolizer didn't start up correctly!
==90948==WARNING: Can't write to symbolizer at fd 4
==90948==WARNING: external symbolizer didn't start up correctly!
==90948==WARNING: Can't write to symbolizer at fd 5
==90948==WARNING: external symbolizer didn't start up correctly!
==90948==WARNING: Can't write to symbolizer at fd 6
==90948==WARNING: external symbolizer didn't start up correctly!
==90948==WARNING: Can't write to symbolizer at fd 7
==90948==WARNING: external symbolizer didn't start up correctly!
==90948==WARNING: Failed to use and restart external symbolizer!
    #0 ggml_graph_nbytes
    #1 ggml_graph_overhead_custom
    #2 main
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior ggml/src/ggml.c:7305:33
```

The report is the same undefined-behavior class and graph-size path that paused b9986. The exact
`incr_ptr_aligned` helper has SHA-256
`3bb75888e772e08cf9c4aadce40a870e5a45d44c240e3a7a64f39b6d0b991992` in both b9986 and b10107:

```c
static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {
    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}
```

Apple's external symbolizer emitted restart warnings after the source-location diagnostic. That did
not suppress or alter the UBSan finding, which includes the source location and in-process stack
above.

## Evidence boundary and next decision

This is positive evidence that b10107 does **not** fix the known graph-size UB; it is not evidence
that the entire earlier trait-function-cast family has been retested or fixed. Because execution
halts at the first unsuppressed error, no later absence claim is possible.

The next decision remains human-owned: wait for and review an upstream defined-arithmetic correction
under a new source identity, or explicitly choose a different, reviewed execution scope. Do not
suppress this check or advance W4 merely because b10107 is newer.
