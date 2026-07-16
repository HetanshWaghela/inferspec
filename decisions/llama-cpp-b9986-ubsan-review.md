# llama.cpp b9986 UBSan review

- **Status:** `PAUSE`; the approved graph-size candidate removes the first finding, but remote
  Linux x86_64 exposed a second upstream undefined-behavior family
- **Task:** `A3-LLAMA-10`
- **Source under test:** unmodified llama.cpp `b9986` at
  `91c631b21d6e5d09e9c6659efdf6baeef5a44ddb`
- **Finding location:** `ggml/src/ggml.c:7160`, function `incr_ptr_aligned`
- **Decision owner:** InferSpec architect
- **Decision date:** 2026-07-15

## Subsequent approved candidate

After reviewing the options below, the architect later approved option 3 for private validation on
2026-07-15. The exact correction, distinct source identity, frozen arithmetic semantics, acceptance
matrix, and validation result are recorded in
[`llama-cpp-b9986-defined-arithmetic-candidate.md`](llama-cpp-b9986-defined-arithmetic-candidate.md).
This historical review remains authoritative for the behavior of untouched stock b9986 and for why
a suppression was rejected. The later approval does not relabel corrected code as stock, alter the
recorded finding, or authorize publication, an upstream issue, a pull request, or a remote push.
Separate later authorization permitted pushing the proof branch and running CI; it did not authorize
publication of the upstream finding or any broader integration.

## Remote candidate follow-up

GitHub Actions run `29419188905` executed the exact defined-arithmetic candidate under Clang 18
with unsuppressed halt-on-first-error UBSan. Model execution stopped in `ggml-cpu.c:1243` when
`ggml_vec_dot_f32`, whose parameters use typed `const float *` pointers, was invoked through
`ggml_vec_dot_t`, whose corresponding parameters are `const void *`. C permits conversion between
function pointer types but calling through an incompatible type is undefined behavior.

Run `29477859607` at commit `2a57aed1770938eeab7c17ff678c5e511bcd903b` confirmed the same result
after Windows portability closure: seven jobs were green and only the unsuppressed UBSan job was
red. UBSan reported exactly one known runtime error at `ggml-cpu.c:1243:21` through
`ggml_vec_dot_f32`, with no new sanitizer class.

This is part of a wider upstream trait-function cast family, not one isolated F32 call. The b9986
ggml source contains 58 explicit casts across `ggml_vec_dot_t`, `ggml_from_float_t`, and
`ggml_to_float_t`. Upstream issue `#6202` reported both vector-dot and row-conversion instances in
2024 and was closed only by stale automation, without a linked correction. As observed at
2026-07-16T07:21:55Z, official master `5839ba352471b2a7b45e7ba401619a6896f10f8b` and latest release
b10038 at `a320cbfcb7056b7b81fb854d97fe01d0ea77c4b5` had byte-identical relevant source and retained
all 58 casts: three `ggml_vec_dot_t`, 28 `ggml_from_float_t`, and 27 `ggml_to_float_t`. A backward
pin before their introduction would discard roughly 9,195 commits and change thousands of files,
so it is not a viable reviewed proof baseline.

The approved graph-size patch does not authorize a second, broader trait-dispatch source patch.
Patching only the first F32 call is not a valid closure because halt-on-first-error may reveal the
next incompatible indirect call. UBSan remains unsuppressed, and this checkpoint returns to the
architect-approved pause-for-upstream-fix policy.

## Outcome

The ordinary Linux proof suite, network-disconnected offline suite, and complete ASan suite pass.
The halt-on-first-error UBSan suite correctly links the sanitizer runtime and then stops in pinned
upstream code while `llama_init_from_model` reserves its graph:

```text
runtime error: applying non-zero offset 96 to null pointer
incr_ptr_aligned, ggml/src/ggml.c:7160
ggml_graph_nbytes, ggml/src/ggml.c:7167
ggml_graph_overhead_custom, ggml/src/ggml.c:7183
llm_graph_result::reset, src/llama-graph.cpp:1211
```

This is not an InferSpec writer, parser, bridge, callback, or cleanup failure. The upstream helper
starts with a null `void *`, aligns its integer representation, converts it back to a pointer, and
adds the requested byte count through pointer arithmetic:

```c
void * p = 0;
incr_ptr_aligned(&p, sizeof(struct ggml_cgraph), 1);

// Inside incr_ptr_aligned(void ** p, ...):
*p = (void *) ((char *) ptr + size);
```

The code is using a pointer as a byte-count accumulator. The resulting pointer is not dereferenced,
but nonzero pointer arithmetic is defined only within an actual object or one past it. A null
pointer does not designate such an object, so Clang UBSan's `pointer-overflow` report is applicable.

The same implementation remained at the then-live upstream HEAD
`f955e394bf94e01e5e36186d13c985727e5ef5b5`, verified directly from the official repository on
2026-07-15. The two commits after the prior audit concerned DeepSeek V4 graph splitting and f16
`out_prod` support; neither changed `ggml/src/ggml.c`. At that HEAD, `ggml_graph_nbytes` still
initialized `void * p = 0`, and
`incr_ptr_aligned` still evaluated `(char *) ptr + size`. There was therefore no upstream correction
at that historical HEAD to review or adopt. Searches of the official pull-request index for the
helper, function, UBSan diagnostic, and null-offset failure found no correction candidate. That
absence is not evidence that the operation is defined.

## Reproduction identity

The failing proof used:

```text
host                    = Linux aarch64, Debian bookworm container under Colima
Rust                    = 1.94.0 (4a4ef493e 2026-03-02), LLVM 21.1.8
C/C++                   = Debian Clang 14.0.6
native mode             = INFERSPEC_LLAMA_SANITIZER=undefined
native flags            = -fsanitize=undefined -fno-sanitize-recover=all
                          -fno-omit-frame-pointer -g
final runtime           = GCC libubsan.so.1, linked explicitly after Rust's -nodefaultlibs closure
UBSAN_OPTIONS           = halt_on_error=1:print_stacktrace=1
target                  = aarch64-unknown-linux-gnu
```

Official Rust sanitizer support does not include UndefinedBehaviorSanitizer. Consequently, the
UBSan job instruments every C and C++ compile unit and executes the Rust lifecycle with the
repository's checked arithmetic and debug/test overflow checks, while the separate ASan job
instruments Rust, its rebuilt standard library, and the native closure together. The current
contract's phrase requiring UBSan instrumentation "as well as Rust" cannot be satisfied literally
with the official Rust compiler. The approved pause does not relax or reinterpret that requirement;
`A3-LLAMA-10` remains incomplete instead of overstating UBSan coverage. See the
[official Rust sanitizer support matrix](https://doc.rust-lang.org/stable/unstable-book/compiler-flags/sanitizer.html).

Before the runtime finding, an initial link without an explicit standalone runtime failed on
unresolved `__ubsan_*` symbols. That was an environment/link-boundary failure, not a product test
result. Linking `libubsan` made the complete instrumented closure executable and exposed the report
above.

## Independent positive evidence

- Rust plus the complete llama/ggml and project C++ bridge closure passed ASan using
  `nightly-2026-07-14`, Rust `1.99.0-nightly (daf2e5e18 2026-07-13)`, `-Zsanitizer=address`, and
  `-Zbuild-std`.
- ASan exercised 17 library tests, 13 integration tests, both executable test targets, all fresh
  subprocess protocol paths, and doc-tests. Leak detection and halt-on-first-error were enabled.
- The ordinary Linux all-feature locked suite passed all 30 behavioral and build-contract tests.
- The same complete ordinary suite passed with the container disconnected from every Docker
  network and Cargo forced offline.
- The current candidate suite passes 36 tests: 18 library tests, one native-build contract test,
  seven proof-checkpoint tests, and ten subprocess protocol tests. These current counts do not
  replace the historical stock-review counts above.
- The three-stock plus three-instrumented repeatability checkpoint measured a maximum resident set
  size of 39,016 KiB on Linux. This is 14.9 percent of the 262,144 KiB review ceiling and 7.4
  percent of the 512 MiB hard-limit profile.
- ASan, ordinary Linux, and network-disconnected Linux preserved exact stock/instrumented final
  logit parity and each mode's three-process repeatability.
- On macOS arm64, all current root, isolated Candle, and isolated llama.cpp formatting, strict
  clippy, locked test, warnings-denied documentation, and dependency-policy gates pass. Both llama
  execution modes also pass the complete release suite.
- The workflow covers ordinary Linux, ASan, unsuppressed UBSan, RSS, disconnected-network, nested
  dependency, and macOS/Windows debug plus release gates and passes `actionlint` 1.7.12 with
  ShellCheck integration. Remote runs failed closed in sequence on source identity (`29416386832`),
  Windows path length plus the UBSan trait call (`29419188905`), Windows archive suffix
  (`29421734857`), `cl.exe` warnings under `/WX` (`29423845985`), disabled clang-cl bridge exceptions
  (`29425075874`), and missing Advapi32 linkage after audited `/EHs` compilation (`29475731573`). Run
  `29477859607` then completed with seven green jobs and only the known UBSan job red. Windows job
  `87554683301` used clang-cl 20.1.8 for `x86_64-pc-windows-msvc`, passed the exact `.lib` archive and
  Advapi32 boundary checks, linked with no unresolved or other `LNK` diagnostics, and passed all 36
  tests in both debug and release.
- Windows proof uses clang-cl with the MSVC ABI rather than the `cl.exe` frontend. Hosted-runner tool
  versions may drift, but exact compiler identity is recorded. Dispatch identity schema v2 records
  direct build-script link requests in `explicit_system_link_libraries`; it is not a complete
  transitive imported-DLL audit.
- A disposable A10 proof commit was recursively cloned into a second fresh directory. Its parent
  and submodule worktrees were clean, source verification and all three formatting gates passed,
  the workflow passed `actionlint`, and the complete root and llama debug suites passed. Both
  temporary repositories were removed; the proof commit is not part of the real branch history.

These checks materially reduce memory-safety and containment uncertainty, but they do not cancel a
known UBSan finding in the production source closure.

## Decision options

### 1. Pause for an upstream correction or a newly reviewed pin

Keep the approved stock identity and sanitizer oracle unchanged. Report `PAUSE` at A10, raise the
finding upstream only with explicit publication permission, and resume after a corrected commit is
available and reviewed.

Tradeoff: strongest scientific and security posture, but A10 cannot be marked complete now. A new
pin would require source, graph-signature, build-identity, repeatability, and instrumentation-parity
revalidation.

### 2. Approve one exact documented UBSan suppression

Suppress only `pointer-overflow` at `incr_ptr_aligned`, retain halt-on-first-error for every other
UBSan check, keep ASan unsuppressed, and record the excluded site in CI and execution identity.

Tradeoff: smallest implementation change and keeps production source stock, but knowingly weakens
the UBSan oracle and accepts compiler-optimization risk at this upstream byte-count idiom. This is
a security-posture change and cannot be inferred from the current contract.

### 3. Approve an audited source correction under a new identity

Replace the pointer accumulator with checked integer offset arithmetic, carry the patch and digest
as a distinct non-stock source identity, and rerun every source, graph, native, repeatability,
portability, and sanitizer gate.

Tradeoff: removes the undefined operation instead of hiding it, but invalidates the contract's
unmodified-stock identity and broadens A10 into an architect-approved source-maintenance policy.
The resulting sanitizer success would cover the patched closure, not b9986 stock.

### Rejected direction

Do not globally disable `pointer-overflow`, use recover-and-continue mode, patch the submodule while
retaining the stock identity, skip model construction under UBSan, or claim GCC/another compiler's
silence disproves the Clang report. Each would weaken or misstate the evidence.

## Historical approved disposition

The architect initially approved option 1 on 2026-07-15. At that checkpoint, the bounded spike was
paused at `A3-LLAMA-10` under these constraints:

- Keep llama.cpp `b9986` stock and the source identity unchanged.
- Keep UBSan halt-on-first-error and unsuppressed. The pushed UBSan CI job remains red at the
  recorded upstream operation until a corrected pin is reviewed.
- Do not carry a local patch, relabel patched code as stock, or repin merely to obtain a green gate.
- Do not weaken numerical or scientific semantics, tolerance policy, capability claims, or any
  observation and comparison boundary.
- Treat options 2 and 3 as rejected unless a new explicit security and source-identity decision is
  recorded.

The required later decision was recorded for option 3. It applies only to the distinct private
candidate and leaves this stock result at `PAUSE`.

## Conditions to resume

The stock path may resume only after all of the following are true:

1. Upstream replaces the null-pointer byte-count accumulator with defined arithmetic, or an exact
   candidate commit containing an equivalent correction is independently reviewed.
2. The replacement commit, tree, source inventory, license evidence, and source manifest are
   locked under a new reviewed identity. The current pin must not move implicitly.
3. The source/build checks from `A3-LLAMA-03` onward, graph signatures, stock and instrumented
   identities, deterministic GGUF derivation, repeatability, parity, ASan, unsuppressed UBSan,
   clean-checkout, and portability gates are rerun against that identity.
4. The rerun introduces no tolerance, normative-semantic, observation, comparison, or capability
   change.

The project will not publish the finding or open an upstream issue without explicit permission.
