# A3 Candle stock proof spike — AArch64 FP16 build amendment

- **Status:** Accepted scoped amendment to A3 Candle stock proof spike
- **Amends:** [`candle-stock-spike.md`](candle-stock-spike.md), only its prior “no target flags”
  and “empty Rust flags” build-identity statements
- **Task:** `W1.1a`
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 7
- **Decision owner:** InferSpec architect
- **Date:** 2026-07-26
- **Scope:** Compile enablement for the fixed W1.1a Candle evidence request on local
  `aarch64-apple-darwin` only. This record does not change v0 mathematics, runtime model dtype,
  comparison policy, replay admission, or Gate A acceptance.

The accepted A3 Candle record remains immutable and otherwise in force. This amendment also
qualifies Revision 6's W1.1a universal no-`target-feature` witness rule only as stated below. It
is an amendment, not a companion: the earlier accepted no-target-flags statement is no longer true
for this single, bounded evidence build.

## Decision

**Current default:** The checked-in default remains exactly `-C target-cpu=generic`, with no
`target-cpu=native`.
Every root-workspace compilation and every non-exception Candle compilation must carry exactly one
`-C target-cpu=generic` and no `target-feature` control.

The sole exception is a compilation belonging to the launcher's fixed, `--locked` Candle request:

```text
cargo test --manifest-path adapters/candle/Cargo.toml --all-features --locked \
  --target aarch64-apple-darwin
```

The launcher may select it only when both the fixed Cargo target and local Rust host are exactly
`aarch64-apple-darwin`, the checked-in `adapters/candle/Cargo.lock` bytes have SHA-256
`f52d86732831be6466c12fb8eecc8f9445fc6c9e80c1522a43ad03f459d5e9df`, and the local Apple
hardware capability query reports `hw.optional.arm.FEAT_FP16=1`. This digest binds only the
reviewed lockfile bytes, not source, cache, or native closure. The launcher must own this selection
after rejecting all caller override channels, including `CARGO_BUILD_TARGET`. The exception's
complete target-compilation Rust ISA set is exactly:

```text
-C target-cpu=generic
-C target-feature=+fp16
```

`+fp16` is the Rust target feature needed to permit the AArch64 assembler's required `fullfp16`
instructions. It does not select an fp16 model, fp16 weights, fp16 KV storage, an fp16 execution
mode, or a runtime dispatch policy.

The effective-argv witness must classify every compiler invocation by fixed request and effective
target. A target compilation for the exception must contain exactly one `target-cpu=generic` and
exactly one `target-feature=+fp16`. Cargo's `--target` request compiles host support crates without
target rustflags, so the launcher must add and witness exactly generic/no-feature effective argv to
those recorded host-support compilations. Every other target CPU or target feature, a missing or
duplicate value, a response file, or an exception selected for root or any other target/request
fails closed. Compiler probes remain recorded but are not compilation invocations for this predicate.

The launcher must not fall back to a host CPU, another target CPU, another target feature, an
unlocked resolution, a dependency patch, a source fork, or a skipped Candle request. If the host,
target, checked-in lockfile bytes, or FP16 capability condition is unavailable, it must issue no
Candle ISA evidence. Direct `cargo` remains a developer build and is not evidence.

## Rationale and evidence basis

Revision 6's generic-only evidence attempt established the following facts on the pinned local
toolchain:

- the fresh locked root request passed with 131 witnessed compilation invocations, each carrying
  exactly the generic baseline;
- the fresh locked Candle request reached 175 witnessed generic-only compilation invocations, with
  zero witness rejections, then failed in `gemm-f16 v0.19.0`;
- the compiler reported 11 AArch64 inline-assembly diagnostics requiring `fullfp16` for the stock
  `fmla`, `fadd`, and `fmul` half-precision instructions.

This is a compile-buildability constraint in Candle's reviewed locked resolution. It is not evidence
that generic alone is sufficient for Candle on AArch64, that the runtime executes an fp16 path, or
that any implementation agrees with another implementation.

The transient report is deliberately not committed; the retained review summary is the evidence
above. Generated reports and build products are not committed.

## Required W1.1a evidence

Before this amendment can support a W1.1a completion claim, record transient evidence that:

1. the launcher owns the two fixed `--locked` requests, Candle's explicit Apple AArch64 target,
   fresh target directories, exact checked-in Candle lockfile-byte digest, local host/target probes,
   and Apple FP16 capability probe;
2. the root request passes with every compilation argv exactly generic and feature-free;
3. the generic-only Candle attempt reaches and fails at the recorded `gemm-f16`/`fullfp16` build
   constraint, establishing the exception's necessity;
4. the exception-only Candle target compilations pass with exactly generic plus `+fp16`, its
   recorded host-support compilations pass with exactly generic/no feature, and the existing full
   Candle suite preserves three fresh contained same-engine subprocesses with one execution
   context, one `RunId`, and stable repeatability;
5. hostile caller Rust flag, compiler, wrapper, and target-selection controls remain rejected by
   presence before Cargo, including an empty value for every named channel, a valid target-rustflags
   name, and `CARGO_BUILD_TARGET` (including empty);
6. hostile Cargo configuration values for `target-cpu=native`, `target-cpu=host`, extra target
   features, absent or duplicate `+fp16`, and an attempt to use the exception outside the fixed
   Candle Apple request reach the witness and fail closed; and
7. the report captures every raw and effective compiler argv, policy branch, fixed request,
   lockfile-byte digest, host/target and hardware-capability query results, compilation count, and
   failure stage without recording caller override values.

These reports are W1.1a mechanism evidence only. They are transient and must not be committed.

## Boundaries and nonclaims

This amendment preserves the accepted CPU/f32 stock Candle adapter, one-thread controls, fixture
validation, stock-path requirement, F-08 trusted-containment boundary, and F-10 ordering. It does
not add a tolerance, a comparison verdict, a cross-engine exactness claim, or any exception to
`PolicyUnavailable(NearTie)`.

It makes no claim about portability; C/C++/assembler/linker/native-library ISA closure; runtime
dispatch; FMA or fast-math policy; model or KV dtype; binary provenance; hermetic cache, source, or
network state; replay eligibility; security isolation; or whole-binary determinism. W1.1b remains
a separate replay/provenance gate responsible for binding compiler, source, flags, binary and native
closure, requested/effective ISA, runtime dispatch, FMA policy, thread/affinity, feature graph, and
fixture/executable trust. It cannot authorize a verdict: F-10 remains terminal at
`PolicyUnavailable(NearTie)` until W1.P's accepted successor.

## Revisit trigger and migration boundary

Revisit this amendment if the checked-in Candle lockfile bytes change, the required FP16 capability
is absent, the fixed exception loses repeatability, a non-Apple target needs an ISA exception, or
W1.1b shows that the narrow request-scoped rule cannot be bound to replay provenance. Any broader
target, runtime, native-code, or comparison-policy change requires a later architect-reviewed
decision.

The implementation boundary is W1.1a only: extend the pre-Cargo launcher and its focused tests.
Do not change `candle-stock-spike.md`, fixture provenance, replay, runner trust, comparison policy,
or adapter semantics in this workstream.
