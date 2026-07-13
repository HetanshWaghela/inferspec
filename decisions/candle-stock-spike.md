# A3 Candle stock proof spike

- **Status:** Committed after the first queue review
- **Task ID:** `A3-CANDLE-01`
- **Decision:** Prove the existing neutral seams with Candle 0.11.0 CPU stock final logits
- **Current default:** One thread, f32 weights and operational KV, no acceleration features
- **Owner:** InferSpec architect
- **Date:** 2026-07-13

## Task contract

Purpose: Prove one real external engine can traverse the canonical fixture, subprocess, protocol,
normalization, and repeatability boundaries without changing v0 mathematics or enabling numerical
comparison.

Dependencies: F-01 through F-10; the accepted v0 mathematical profile; and the architect-approved
`CONTINUE` disposition in `first-queue-engine-options.md`.

Inputs: `spec/VERSION` v0, canonical fixture bundles, protocol v1, the F-08 runner, the F-09
normalizer, the F-10 repeatability probe, and Candle 0.11.0 at upstream commit
`31f35b147389700ed2a178ee66a91c3cc25cc80d`.

Single output: A CPU-only `inferspec-candle-adapter` subprocess using the unmodified public
`candle_transformers::models::llama::Llama` path. It loads canonical safetensors directly,
supports prefill and cached token-at-a-time decode for the approved subset, and emits only final
evaluated logits losslessly widened from f32 to canonical f64 plus the visible token IDs.
The `stock_candle_v0` capability predicate and adapter enforce the plan's initial
`context_length <= 32768` bound before Candle allocates its RoPE cache. They also enforce the
architect-approved prefill guard
`query_head_count * prompt_length^2 <= 4_194_304` with checked integer arithmetic before stock
Candle loads. At a conservative sixteen bytes per attention element across score, mask, and
softmax intermediates, this bounds the estimated quadratic prefill working set to 64 MiB. The
guard is an engine resource capability, not a numerical tolerance or v0 mathematical change.

The adapter is an explicitly excluded nested Cargo workspace with its own generated lockfile. This
is a scientific isolation boundary: Candle's optimized CPU dependencies enable `libm/arch`, while
R11 requires the normative reference workspace to enable only `libm/force-soft-floats`. Cargo
feature unification must never combine those graphs.

Acceptance commands:

```sh
cargo test --workspace --all-features --locked
cargo test --manifest-path adapters/candle/Cargo.toml --all-features --locked
```

Expected evidence:

- the handshake truthfully declares CPU, f32 weights, f32 operational KV, final-position logits,
  and no semantic-state observation;
- a multi-token prefill and a `P=1, N=2` decode preserve R7 committed/pending semantics;
- three fresh contained Candle subprocesses normalize to one execution context and one exact
  `RunId`, producing stable same-engine repeatability;
- hidden observations and semantic state remain explicitly unavailable;
- non-f32-representable epsilon or theta returns `UnsupportedCapability` without rounding;
- a case above the context, quadratic-prefill, or known stock-cache guard returns
  `UnsupportedCapability` before Candle allocation;
- malformed, wrong-dtype, wrong-inventory, or wrong-shape safetensors fails before stock
  `Llama::load` can panic;
- runner-owned `RAYON_NUM_THREADS=1` and `CANDLE_NUM_THREADS=1` reach the child while parent
  credentials remain absent;
- the resolved feature graph contains no CUDA, Metal, MKL, Accelerate, CUDNN, flash attention, or
  other optional accelerator feature;
- the normative reference workspace's resolved graph contains `libm/force-soft-floats` and does
  not contain `libm/arch`;
- Linux, macOS, and Windows complete focused repeatability and the repository quality gates.

Do not:

- begin llama.cpp, Transformers/PyTorch, another adapter, campaigns, reduction, or broader Gate A;
- enable GPU, Metal, CUDA, MKL, Accelerate, CUDNN, flash attention, quantization, or batching;
- fork, copy, instrument, or reconstruct Candle's Llama implementation;
- expose hidden tensors or claim a semantic KV-state digest;
- compare Candle logits with reference logits or add a tolerance, ULP rule, or near-tie policy;
- round canonical f64 parameters, transpose weights, use a tokenizer runtime, stop on EOS, or
  evaluate the final pending token;
- inherit the parent environment, weaken fixture validation, publish a finding, or change v0.

Rollback path: Revert the task commits, including the tool-generated nested lockfile and workspace
exclusion. If stock Candle cannot load the canonical fixture, is not exactly repeatable under the
fixed execution context, or cannot remain within these boundaries, retain the evidence and return
`PAUSE` or `PIVOT` to the architect. Do not repair the result with a tolerance or engine switch.

## Exact semantic mapping

`ModelSpec` dimensions map directly to Candle `Config`: hidden and intermediate sizes, vocabulary,
layer count, query and KV head counts, context length, and tied embeddings. `use_flash_attn` is
false, RoPE scaling is absent, and BOS/EOS IDs are absent. Canonical tensor names and
`[out_features, in_features]` orientation match Candle's stock lookups and `x @ W^T` linear
operation, so no export, rename, transpose, or permutation is permitted.

Both `rope_theta` and `rms_norm_epsilon` must satisfy exact `f64 -> f32 -> f64` round-trip equality.
Candle stores theta as f32 and casts RMSNorm epsilon to f32 in its CPU kernel. Rejection is a typed
capability limit, not a change to v0.

One fresh `Cache::new(true, F32, ...)` is created per execution. The prompt is passed once at
position zero. Decode selects the lowest token ID among exact f32 maxima, appends exactly `N`
visible tokens, and feeds back only the first `N-1`. Therefore committed positions remain
`P + N - 1`, and the final emitted token remains pending.

The adapter emits one `logits` observation at `committed_positions - 1`. Each finite f32 value is
converted with `f64::from`, preserving its value exactly without claiming f64 engine computation.

The machine-checkable `ContextConstraint::StockCandleV0` is the single source of truth for the
32,768-position context ceiling, 4,194,304-element quadratic-prefill ceiling, and the known stock
cache restriction. The handshake advertises that predicate, and execution asks the same predicate
whether the validated `CaseSpec` is supported before loading model artifacts.

## Capability clarification

The scalar reference originally made the protocol helper require `kv_dtypes=[F64]`. That is not a
v0 engine requirement: R8 defines semantic cache meaning without a normative engine storage dtype,
R10 defines the scalar f64 reference rather than an fp32 engine contract, and D2 selects fp32 CPU.

The accepted execution domain therefore permits exactly one operational KV dtype per run: f32 for
Candle or f64 for the scalar reference. Multi-dtype declarations remain invalid because the
execute request does not select a dtype. Candle advertises no semantic-state observation. Its f32
KV dtype and fixed thread controls are included in the caller-owned dispatch/environment identity
digests; existing identity domains are not reinterpreted.

## Controlled execution and build identity

The runner supplies only two additional fixed variables after clearing the parent environment:
`RAYON_NUM_THREADS=1` and `CANDLE_NUM_THREADS=1`. The adapter verifies both before evaluation.

Candle 0.11.0 cannot compile a complete test binary on Rust 1.93.0 Apple Silicon. Its optional FP16
NEON path uses the then-unstable `stdarch_neon_f16` API. Globally disabling `fp16` avoids that path
during `cargo check`, but `gemm-f16` then fails code generation because its inline assembly requires
`fullfp16`; therefore the earlier target-flag candidate was a false-positive workaround.

Rust 1.94.0 is the first stable release with the required AArch64 NEON fp16 intrinsics. The
workspace minimum and pinned toolchain move together to exactly 1.94.0, with no target flags or
dependency patches. The spike remains CPU/f32-only, and neither Candle's fp16 nor gemm's fp16 path
is invoked at runtime. Compiler version, target, and empty Rust flags remain part of build and
dispatch identity.

The evidence record must include Candle versions and source commit, `Cargo.lock` and feature-graph
digests, adapter source and binary digests, compiler and target, release profile and Rust flags,
OS and CPU identity, stock model path, backend, weights/KV dtype, and both thread controls.

## Known upstream restriction

Candle 0.11.0's stock cache truncation path reads the head dimension as sequence length and narrows
the wrong axis. The approved tiny fixture does not reach that path. The adapter fails closed with
`UnsupportedCapability` for cached decode when `kv_head_count > context_length`; it does not patch
or fork the stock model. `Llama::load` also unwraps per-layer loading, so the adapter prevalidates
the complete tensor inventory, dtype, shapes, and source bytes before construction.

## Evidence basis

- [Candle 0.11.0 Llama implementation](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-transformers/src/models/llama.rs)
- [Candle half-split RoPE](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/rotary_emb.rs)
- [Candle RMSNorm](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/layer_norm.rs)
- [Candle safe buffered VarBuilder](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/var_builder.rs)
- [Rust `stdarch_neon_f16` tracking issue](https://github.com/rust-lang/rust/issues/136306)
- [Rust 1.94.0 release notes](https://doc.rust-lang.org/1.94.0/releases.html#version-1940-2026-03-05)

Revisit trigger: Stock Candle cannot satisfy this contract, same-engine repeatability fails, the
cache restriction blocks the approved tiny fixture, or dependency/security evidence violates the
quality floor.

Migration boundary: Review the measured spike before committing llama.cpp or any instrumentation.
Changing engine order, v0 semantics, comparison policy, identity domains, or trust boundary remains
architect-owned.
