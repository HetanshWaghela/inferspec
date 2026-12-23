# llama.cpp b9986 candidate spike evidence

- **Disposition:** `PAUSE` at the remote sanitizer checkpoint; local proof evidence remains valid,
  but `A3-LLAMA-10` and queue promotion are incomplete
- **Task:** `A3-LLAMA-01` through `A3-LLAMA-10`
- **Evidence date:** 2026-07-16
- **Source policy:** `b9986+inferspec.ggml-graph-size-defined-arithmetic.v1`
- **Base commit:** `91c631b21d6e5d09e9c6659efdf6baeef5a44ddb`
- **Base tree:** `17e857349a47a0010e494c4fb8cca692a68bd1e1`
- **Correction SHA-256:**
  `10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017`
- **Corrected `ggml/src/ggml.c` SHA-256:**
  `f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d`

## Scope and source identity

The tracked llama.cpp submodule remains clean at the exact base commit and tree. The build verifies
the base URL, commit, tree, tracked-source manifest, and license, then creates a disposable detached
worktree at a short deterministic system-temporary path keyed by Cargo's complete output identity.
Native build output and generated evidence remain under Cargo's output directory. The build
rematerializes the complete tracked index with automatic
line-ending conversion disabled, verifies the exact correction bytes, applies the correction, proves
that only `ggml/src/ggml.c` changed, verifies the canonical diff and corrected-file digests, and
builds from that effective source. The disposable worktree is removed after native evidence is
captured, and the base source is verified again.
The patch and both verification paths use complete object IDs through `git diff --full-index`, so
the patch digest does not depend on adaptive Git abbreviations in full versus shallow clones. Fixed
prefix, algorithm, indentation, color, text-conversion, external-diff, and rename settings also
exclude developer-global diff presentation policy from correction identity.
License identity comes from the canonical `HEAD:LICENSE` blob while clean source status remains
mandatory, so clean Windows CRLF checkout bytes do not alter the reviewed upstream identity.

The candidate never uses a stock source identity. Its exact execution identities are:

```text
uninstrumented adapter = inferspec.llama-cpp-b9986-graph-size-fix-uninstrumented-cpu.v1
uninstrumented evaluator = llama.cpp-b9986-plus-graph-size-fix-f32.v1
instrumented adapter = inferspec.llama-cpp-b9986-graph-size-fix-instrumented-cpu.v1
instrumented evaluator = llama.cpp-b9986-plus-graph-size-fix-cb-eval-f32.v1
```

The command-line executable ending in `stock` remains only a compatibility name for no-callback
execution. Protocol and dispatch evidence identify that mode as uninstrumented candidate execution.
Dispatch identity schema v2 adds `explicit_system_link_libraries`, a deterministic,
newline-terminated manifest of system libraries requested directly by the build script. It records
`advapi32` for `windows-msvc`; `c++` for Apple, FreeBSD, and OpenBSD; and `stdc++` for other
supported targets. This field records the explicit build-script link boundary, not the final
executable's complete transitive imported-library closure.

## Mathematical and layout validation

The correction replaces only the size-only null-pointer accumulator in `ggml_graph_nbytes` with
checked `size_t` arithmetic. It preserves field order and alignment, checks every multiplication,
alignment addition, field addition, `size * 2`, bitset ceiling division, final graph alignment, and
object-header addition. The real allocated-buffer cursor remains unchanged.

An independent bridge probe allocates exactly `ggml_graph_overhead_custom(size, grads)`, calls
`ggml_new_graph_custom`, and compares the reported overhead with `ggml_used_mem`. The retained
upstream pointer-layout assertion independently checks the final real-pointer offset. Both
`grads=false` and `grads=true` pass for these 37 sizes, for 74 cases total:

```text
0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024,
2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193
```

This matrix crosses pointer-alignment, 32-bit bitset-word, hash-size, and default graph-size
boundaries. The exact proof model remains far below checked-arithmetic limits. No model parameter,
operator, graph node, graph ordering, graph signature, observation, normalization, token-selection,
protocol, capability, comparison, or tolerance rule changed.

## Behavioral and scientific evidence

The complete adapter suite passes 36 tests: 18 library tests, one native-build contract test, seven
proof-checkpoint tests, and ten subprocess protocol tests. Doc-tests also pass. The suite covers:

- deterministic GGUF generation and independent parser validation;
- writer and parser mutation rejection before native model construction;
- exact capability rejection, FFI ownership, exception, cleanup, and loader-count boundaries;
- prefill, cached token-at-a-time decode, GQA, RoPE, tied and untied output, and exact ties;
- pinned prefill and decode graph signatures and canonical Q/K/V/final-norm coordinates;
- three fresh uninstrumented processes and three fresh instrumented processes with bitwise
  repeatability;
- bitwise-identical uninstrumented and instrumented final logits;
- static portable CPU-only archives, one thread, no fast math, no host-ISA tuning, no accelerator,
  BLAS, OpenMP, RPC, server, arbitrary GGUF, or network dependency.

The proof GGUFs are byte-identical across repeated export:

```text
untied = 2,192 bytes, 12 tensors,
         sha256:a143b0773b1b2799a6b54ad78238b70675d2eae4d9062f391b9ba8f51278b769
tied   = 2,064 bytes, 11 tensors,
         sha256:b7554ca5d644e4ea4ca3b68934f0195c20f2b6714c512fe3db5db9943ca5511c
```

## Sanitizer and containment evidence

The final isolated Linux aarch64 environment used Rust 1.94.0
`4a4ef493e3a1488c6e321570238084b38948f6db`, LLVM 21.1.8, Debian Clang 14.0.6,
CMake 3.25.1, and Ninja 1.11.1.

- Native UBSan used `-fsanitize=undefined -fno-sanitize-recover=all
  -fno-omit-frame-pointer -g`, explicit `libubsan`, and
  `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. The then-current 31-test suite and doc-tests
  passed with no suppression or recovery in that isolated aarch64 environment.
- Full ASan used nightly Rust 1.99.0 `daf2e5e18`, `-Zbuild-std`, Rust
  `-Zsanitizer=address`, native address instrumentation, leak detection, stack-use-after-return
  detection, strict string checks, abort, and halt-on-first-error. The complete suite and doc-tests
  passed with no suppression.
- With the container disconnected from every Docker network, Cargo `--offline` passed the complete
  suite and doc-tests. Source and candidate verification and the repeatability checkpoint also
  passed offline.
- The final repeatability run measured peak RSS of 39,528 KiB. This is 15.1 percent of the 256 MiB
  review ceiling and 7.5 percent of the 512 MiB hard profile.

Official Rust does not support UBSan instrumentation. The UBSan statement therefore covers every C
and C++ compile unit. The separate ASan statement covers the rebuilt Rust standard library, Rust
code, and native closure together. This evidence does not claim more.

## Local quality and portability evidence

The final macOS arm64 host used Rust 1.94.0, Apple Clang 21.0.0, CMake 4.4.0, Ninja 1.13.2,
`cargo-deny` 0.20.2, and `actionlint` 1.7.12. The following final-state checks pass:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked

cargo fmt --manifest-path adapters/candle/Cargo.toml --all --check
cargo clippy --manifest-path adapters/candle/Cargo.toml --all-targets --all-features --locked -- -D warnings
cargo test --manifest-path adapters/candle/Cargo.toml --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --manifest-path adapters/candle/Cargo.toml --all-features --no-deps --locked

cargo fmt --manifest-path adapters/llama-cpp/Cargo.toml --all --check
cargo clippy --manifest-path adapters/llama-cpp/Cargo.toml --all-targets --all-features --locked -- -D warnings
cargo test --manifest-path adapters/llama-cpp/Cargo.toml --all-features --locked
cargo test --manifest-path adapters/llama-cpp/Cargo.toml --release --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --manifest-path adapters/llama-cpp/Cargo.toml --all-features --no-deps --locked

cargo run --locked -p xtask -- verify-llama-candidate
cargo deny check
cargo deny --manifest-path adapters/candle/Cargo.toml check
cargo deny --manifest-path adapters/llama-cpp/Cargo.toml check
actionlint .github/workflows/ci.yml
```

A recursive disposable checkout of the final commit initializes the exact submodule and reproduces
source and candidate verification, formatting, workflow lint, the locked root suite, and the locked
llama.cpp suite without untracked state. The checkout is removed after validation.

Local macOS arm64 and isolated Linux aarch64 therefore pass. Remote portability was exercised
through a fail-closed sequence. Run `29416386832` rejected clone-dependent source identity. Run
`29419188905` corrected that identity and exposed Windows legacy-path overflow plus the Linux x86_64
UBSan trait-call failure. Run `29421734857` validated short source staging but selected GNU-style
`.a` archives on Windows. Run `29423845985` selected MSVC `.lib` archives, but `cl.exe` failed on
upstream conversion warnings promoted by `/WX`. Run `29425075874` selected clang-cl and reached the
project bridge, where C++ exceptions were disabled. Run `29475731573` compiled the bridge with
audited `/EHs` and correct `.lib` archives, then failed the final Rust link because the manually
linked static closure omitted `advapi32.lib`.

Run `29477859607` at commit `312eaff4d3f5d4770881f015be8b61252a678b3e` completed with seven green
jobs and only the known UBSan job red. Windows job `87554683301` used clang-cl 20.1.8 targeting
`x86_64-pc-windows-msvc`, passed the exact `.lib` archive contract and Advapi32 boundary test,
linked without unresolved symbols or other `LNK` diagnostics, and passed all 36 tests in both debug
and release. The unsuppressed Linux x86_64 UBSan job reported exactly one known runtime error at
`ggml-cpu.c:1243:21`, through `ggml_vec_dot_f32`; it exposed no new sanitizer class.

## Final audit and remaining risks

The final review covered the diff, arithmetic equivalence, overflow behavior, source and dispatch
identity, worktree cleanup, line-ending determinism, generated-artifact boundaries, sanitizer
settings, numerical invariants, scope, security, and regression surface. It found and corrected a
missing final overhead overflow guard, platform-dependent effective-source line endings, a
directory-level patch rerun trigger, tracked unified-diff whitespace, Windows worktree nesting,
archive-suffix selection, MSVC warning portability, clang-cl exception enablement, ambient CXX flag
admission, and Advapi32 import linkage. Remote UBSan still exposes only the unresolved upstream
trait-function cast family described below.

Residual risks are:

- InferSpec must maintain the exact graph-size correction until an equivalent reviewed upstream
  change exists;
- upstream issue `ggml-org/llama.cpp#6202` recorded incompatible indirect trait-function calls in
  2024 and was closed only by stale automation, with no linked correction. As observed at
  2026-07-16T07:21:55Z, official master `5839ba352471b2a7b45e7ba401619a6896f10f8b` and latest release
  b10038 at `a320cbfcb7056b7b81fb854d97fe01d0ea77c4b5` had byte-identical relevant source and retained
  all 58 explicit casts: three `ggml_vec_dot_t`, 28 `ggml_from_float_t`, and 27 `ggml_to_float_t`.
  No reviewed forward fix or viable pin closes the unsuppressed Linux x86_64 UBSan gate;
- Windows proof uses clang-cl with the MSVC ABI rather than the `cl.exe` frontend. Hosted-runner
  tool versions may drift, but the exact compiler identity is recorded for each run;
- `explicit_system_link_libraries` records direct build-script requests, not the final executable's
  complete transitive imported-DLL closure;
- ASan and native UBSan do not prove absence of every memory or undefined-behavior defect;
- dormant upstream dynamic-loader code and same-user host filesystem authority remain trusted-build
  risks;
- no numerical tolerance, cross-engine comparison, accusation policy, broader capability, engine
  integration, later Gate A work, campaign, or Phase B-E work is approved by this evidence.
