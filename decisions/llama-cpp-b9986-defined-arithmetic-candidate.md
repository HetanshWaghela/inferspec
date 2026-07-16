# llama.cpp b9986 defined-arithmetic candidate

- **Status:** `PAUSE`; remote source identity is corrected, but Linux x86_64 UBSan exposed a second
  upstream undefined-behavior family outside the approved graph-size correction
- **Task:** `A3-LLAMA-10`
- **Base source:** unmodified llama.cpp `b9986` at
  `91c631b21d6e5d09e9c6659efdf6baeef5a44ddb`, tree
  `17e857349a47a0010e494c4fb8cca692a68bd1e1`
- **Candidate policy:** `b9986+inferspec.ggml-graph-size-defined-arithmetic.v1`
- **Correction:** `adapters/llama-cpp/patches/ggml-graph-size-defined-arithmetic.patch`
- **Correction SHA-256:** `10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017`
- **Corrected `ggml/src/ggml.c` SHA-256:**
  `f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d`
- **Decision owner:** InferSpec architect
- **Approval date:** 2026-07-15

## Decision

The architect approved a private evaluation of option 3 from the
[`b9986 UBSan review`](llama-cpp-b9986-ubsan-review.md): correct the known graph-size undefined
operation and identify the result as a distinct, non-stock candidate. This supersedes the earlier
option-1 pause only for this separately identified candidate. The untouched b9986 submodule and
its evidence remain the upstream baseline. Nothing in this decision authorizes publication,
an upstream issue or pull request, a remote push, external-engine integration, a tolerance change,
or movement beyond the current queue review.

The candidate is not llama.cpp stock b9986 and must never be described as such. Its source identity
is the tuple of base commit, base tree, base manifest, correction-policy identifier, exact correction
bytes, and corrected-file digest. Both uninstrumented and callback execution use that same candidate
source and retain separate adapter and evaluator identities.

## Exact correction semantics

Only `ggml/src/ggml.c` changes. The real allocated-buffer cursor in `incr_ptr_aligned` remains
unchanged. The size-only `ggml_graph_nbytes` calculation no longer creates a null pointer and applies
nonzero pointer arithmetic to it. Instead, it accumulates a `size_t` byte offset using this recurrence
for every field, in the existing field order:

```text
aligned_offset = align_up(offset, field_alignment)
next_offset    = aligned_offset + field_byte_count
```

Every alignment is asserted nonzero and a power of two. Alignment addition, field addition,
`size * 2`, and each element-count multiplication are checked against `SIZE_MAX` before arithmetic.
The bitset element count uses quotient and remainder ceiling division rather than the potentially
overflowing `(n + 31) / 32` form. A final bound reserves the maximum `GGML_MEM_ALIGN` padding and
`GGML_OBJECT_SIZE`, so `ggml_graph_overhead_custom` cannot overflow after the field recurrence.
Unsupported sizes that cannot be represented abort through the existing `GGML_ASSERT` policy
instead of wrapping or invoking undefined behavior.

For every representable input, the integer recurrence must equal the independent real-pointer layout
used by `ggml_new_graph_custom`. Upstream's existing assertion
`obj_size == (char *) p - (char *) cgraph` is retained and exercised across the validation matrix.
The base allocation is aligned to `GGML_MEM_ALIGN`, and every field alignment is no greater than that
base alignment, so equal relative offsets imply equal allocated addresses. Relevant platform values
remain the upstream values: 4-byte alignment for 32-bit pointers, 8 bytes for wasm64, and 16 bytes
otherwise. Pointer, `int32_t`, and 32-bit bitset alignments are not changed.

This changes size accounting and failure behavior only. It does not change tensor values, operators,
graph nodes, graph order, graph signatures, model parameters, GGUF mapping, callback selection,
normalization, observations, token selection, committed-position semantics, protocol framing,
capabilities, numerical comparisons, or tolerances. The exact tiny InferSpec envelope is far below
all checked-arithmetic limits, so no admitted request gains or loses capability.

## Source construction and identity boundary

The tracked submodule stays at the exact clean base commit. The build creates a disposable detached
worktree from that commit at a short deterministic system-temporary path keyed by Cargo's complete
output identity, verifies the correction digest, applies it,
proves that only `ggml/src/ggml.c` changed, verifies the corrected-file digest, and builds CMake from
that effective source. After worktree creation, the complete tracked index is rematerialized with
automatic line-ending conversion disabled, so source bytes and digests are identical on Linux,
macOS, and Windows even when the baseline repository records `core.autocrlf=true`. It removes the
disposable worktree after the native archives and evidence are captured. Build failure must leave
neither a mislabeled binary nor a modified submodule.

The correction patch records complete 40-hex object IDs in its index header. Both independent
verification paths generate the effective diff with `git diff --full-index`, so exact correction
identity is independent of the clone's object count and Git's adaptive abbreviation length. This
canonical diff also fixes prefixes, algorithm, indentation, color, text-conversion, external-diff,
and rename behavior rather than inheriting developer-global presentation settings. The
canonicalization changes only patch metadata and its digest. The mathematical hunks and corrected
`ggml/src/ggml.c` digest remain unchanged.

The pinned license identity is the canonical `HEAD:LICENSE` Git blob, not platform-converted
working-tree bytes. Clean status is still required, while a clean Windows checkout may represent
that text blob with CRLF bytes. This keeps license policy tied to reviewed upstream content without
making it depend on checkout line-ending configuration.

The build and dispatch records must include all of the following:

- the base commit, tree, tracked-source manifest, and license digest;
- the exact candidate-policy identifier and correction digest;
- the corrected `ggml/src/ggml.c` digest;
- compiled-source, compiler, flags, cache, command, archive, bridge, Rust, binary, and graph-signature
  identities already required by the spike;
- dispatch identity schema v2's deterministic, newline-terminated
  `explicit_system_link_libraries` manifest. It records `advapi32` for `windows-msvc`; `c++` for
  Apple, FreeBSD, and OpenBSD; and `stdc++` for other supported targets. It records only direct
  build-script requests, not the final executable's complete transitive imported-library closure;
- adapter and evaluator identifiers that say `b9986` plus the graph-size correction and do not say
  `stock` or imply unmodified upstream source.

The command-line name `stock` continues to mean the no-callback execution mode only. Documentation
and wire identity must call that mode uninstrumented candidate execution.

## Acceptance matrix before promotion

Acceptance coverage is activated before build orchestration changes. Promotion requires every item:

1. **Source negative tests:** wrong base commit, tree, URL, manifest, license, correction bytes,
   correction target, changed-file set, or corrected-file digest fails closed.
2. **Clean baseline:** source verification passes before and after every build; the parent and
   submodule worktrees remain clean except for the tracked InferSpec candidate files.
3. **Layout matrix:** exact-size graph allocation succeeds with both `grads=false` and `grads=true`
   for sizes `0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
   255, 256, 257, 511, 512, 513, 1023, 1024, 2047, 2048, 2049, 4095, 4096, 4097, 8191,
   8192, 8193`. This crosses pointer alignment, bitset-word, hash-prime, and default-graph-size
   boundaries. The retained upstream pointer-layout assertion is the independent oracle.
4. **Behavior:** every existing writer, parser, loader, prefill, decode, callback, protocol,
   containment, identity, and negative-path test passes without changes to expected numerical data.
5. **Scientific invariants:** prefill and decode graph-signature digests are unchanged; three fresh
   processes per mode remain bitwise repeatable; uninstrumented and instrumented final logits remain
   bitwise identical; no tolerance or ULP policy is introduced.
6. **Sanitizers:** the complete native closure passes unsuppressed halt-on-first-error UBSan and the
   complete Rust plus native closure passes ASan with leak detection. No ignore list, annotation,
   recovery mode, or check suppression is allowed.
7. **Build closure:** compile-command and cache audits retain portable CPU-only, static, no-fast-math,
   no host-ISA tuning, no accelerator, no RPC, no server, and no network assumptions.
8. **Portability:** local macOS and isolated Linux equivalents pass. Configured Linux x86_64,
   macOS, and Windows CI jobs remain required remote evidence. The complete fail-closed remote
   sequence and final Windows result are recorded below.
9. **Fresh checkout:** a recursive disposable checkout reproduces source verification, candidate
   construction, formatting, tests, documentation, and policy checks without using untracked state.
10. **Audit:** a final diff, source-identity, overflow, cleanup, determinism, security, scope, and
    regression review finds no unresolved defect.

Any mismatch returns the spike to `PAUSE`. Do not repair a mismatch by changing expected graph
signatures, fixture outputs, comparison policy, capability claims, or the mathematical profile.

The local acceptance result is recorded in
[`llama-cpp-b9986-spike-evidence.md`](llama-cpp-b9986-spike-evidence.md). All locally executable
items pass. Remote portability then proceeded through a fail-closed sequence. Run `29416386832`
rejected clone-dependent source identity. Run `29419188905` corrected that identity and exposed
Windows legacy-path overflow plus the Linux x86_64 UBSan trait-call failure. Run `29421734857`
validated short source staging but selected GNU-style `.a` archives on Windows. Run `29423845985`
selected MSVC `.lib` archives, but `cl.exe` failed on upstream conversion warnings promoted by
`/WX`. Run `29425075874` selected clang-cl but reached the bridge with C++ exceptions disabled. Run
`29475731573` compiled the bridge with audited `/EHs` and correct `.lib` archives, then failed the
final Rust link because `advapi32.lib` was absent from the manually linked static closure.

Run `29477859607` at commit `2a57aed1770938eeab7c17ff678c5e511bcd903b` completed with seven green
jobs and only the known UBSan job red. Windows job `87554683301` used clang-cl 20.1.8 targeting
`x86_64-pc-windows-msvc`, passed the exact `.lib` archive contract and Advapi32 boundary test,
linked without unresolved symbols or other `LNK` diagnostics, and passed the complete 36-test suite
in both debug and release. Dispatch identity schema v2 records the direct `advapi32` request in
`explicit_system_link_libraries`. The unsuppressed Linux x86_64 UBSan job reported exactly the known
runtime error at `ggml-cpu.c:1243:21` through `ggml_vec_dot_f32`, with no new sanitizer class. The
candidate therefore remains `PAUSE` under the unchanged sanitizer acceptance condition.

## Residual risks

The correction is an InferSpec-maintained source delta until an equivalent reviewed upstream commit
is available. ASan cannot prove absence of every memory defect, and native UBSan does not instrument
Rust because official Rust UBSan support is unavailable. Windows execution remains remote-only on
the current macOS host and uses clang-cl with the MSVC ABI rather than the `cl.exe` frontend. Hosted
Windows tool versions may drift, but the exact identity is recorded. Dispatch identity schema v2's
explicit system-link manifest is not a complete transitive imported-DLL audit. Upstream issue
`ggml-org/llama.cpp#6202` covers the wider trait-function cast family and has no linked correction.
As observed at 2026-07-16T07:21:55Z, official master
`5839ba352471b2a7b45e7ba401619a6896f10f8b` and latest release b10038 at
`a320cbfcb7056b7b81fb854d97fe01d0ea77c4b5` had byte-identical relevant source and retained all 58
casts: three `ggml_vec_dot_t`, 28 `ggml_from_float_t`, and 27 `ggml_to_float_t`. Changing that family
would create a broader source candidate than the exact correction approved here. Dormant
dynamic-loader code and same-user filesystem authority remain the separately documented b9986
residuals. These limits must appear in the queue review and cannot be converted into stronger claims
by a green portability run.
