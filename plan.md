# InferSpec execution plan — Gate A completion

- **Status:** Draft for review. Authorizes no product claim.
- **Research snapshot:** 2026-07-25
- **Revision:** 3 — **latest execution plan.** See §10 for revision history.
- **Owner:** InferSpec architect
- **Governing source:** [`inferspec_final_flexible_plan.md`](inferspec_final_flexible_plan.md).
  That document remains normative. This one sequences work inside it.
- **Companions:** [`decisions/thin-layer-adoption-plan.md`](decisions/thin-layer-adoption-plan.md),
  [`decisions/product-validation-plan.md`](decisions/product-validation-plan.md),
  [`decisions/f08-runner-containment.md`](decisions/f08-runner-containment.md),
  [`decisions/f10-scientific-controls.md`](decisions/f10-scientific-controls.md)
- **Scope:** Complete Gate A acceptance items **5, 6, and 9**. Sequence but do not complete item 8.
  Confirm the status of item 1 before work begins (§3).

This plan changes no normative semantics. It does not touch the immutable v0 mathematical profile,
D1-D16, Gate A acceptance criteria, comparison policy, security policy, or the ordering of
Phases A-E. It reorders work across **A4** (scientific controls) and **A5** (actionability), and
specifies what the oracle stack asserts.

---

## 1. Why this plan exists now

Quantization and inference changes are usually checked at two levels. End-to-end eval metrics
(perplexity, MMLU) answer "is the model still good." Stricter checks (exact token match, and SQNR
on intermediate results) answer "did this implementation regress against the previous one."
InferSpec targets the second class, and it identifies which *existing* Gate A item is the headline
capability rather than plumbing. It adds no scope.

### The gap, stated precisely

Exact token match is the check practitioners want and cannot keep green. vLLM's own model tests
(`tests/models/utils.py`, `check_logprobs_close`) deliberately tolerate greedy-token mismatches and
fall back to comparing top-k logprob *set overlap*, because strict equality is too brittle against
batch-size and kernel-selection nondeterminism. The unmet need is therefore not "compute a numeric
comparison" — torchao's `compute_error` has done that for years. It is:

> Hold the execution environment still enough that token-exactness becomes a signal instead of
> noise, and when it still diverges, say precisely where.

A4's first-divergence ladder and A5's deterministic replay command already exist in the governing
plan for this purpose. This document promotes them ahead of the reducer.

### The exact-match boundary — where token exactness is legitimate

Reading TorchAO's `kernel_preference` tests confirms a sharp, principled line. `KernelPreference`
(`torchao/quantization/quantize_/common/kernel_preference.py`, introduced in PR #2463) is an enum —
`AUTO`, `TORCH`, `MSLK`, `EMULATED`, `TRITON` — that selects the scale-computation function, the
quantize function, and the downstream matmul op together. Pinning it constrains the whole compute
path to one implementation. What their tests then assert splits cleanly:

| Comparison | Assertion used | Why |
|---|---|---|
| Primitive op vs. an independently written reference formula, **same** kernel preference | `torch.testing.assert_close(..., atol=0, rtol=0)` — bit-exact (`test/quantization/test_quant_primitives.py::test_float8_blockwise_scaling`) | Same code path, same rounding. Exactness is the correct bar |
| Static vs. dynamic quantization flow, **same** pinned kernel | `assert torch.equal(y_dynamic, y_static)` (`test/prototype/mx_formats/test_inference_workflow.py`) | Same kernel, identical inputs |
| **Across** kernel preferences (TORCH vs MSLK vs AUTO) | `compute_error(res, res_ref) > 28` — SQNR, not exact (`test_kernel_preference_numerical_equivalence`, PR #2651) | Different kernels compute the scale differently: one does `max_abs/MAX_FP8` and divides, the other does `MAX_FP8/max_abs` and inverts. Different rounding, different mm op. Bit-exactness is not expected and would be wrong to demand |

**The rule this gives InferSpec, and it is now a design constraint rather than an aspiration:**

> Token exactness is the correct verdict when the two runs share a compute path — same engine, same
> pinned context, different build or different environment axis. Across genuinely different
> implementations, exactness is the wrong bar and a tolerance-based verdict is the honest one.

This is a correction to how an earlier revision framed the work. Cross-engine comparison (Candle vs
llama.cpp) is the *different-kernel* case: it is structurally like TORCH vs MSLK, and demanding
bit-exactness there would be a category error. Where InferSpec can legitimately assert exactness is
the same-engine case — build-to-build drift, thread-count sensitivity, flag sensitivity.

Both W4 targets happen to be exactly that case: #16942 is one binary at `-t 25` versus `-t 26`, and
#14848 is llama.cpp b4712 versus b4713. Neither is cross-engine. That is not luck; it is the reason
they are the persuasive demonstrations.

### The cross-release harness that does exist, and what it costs to keep

An earlier revision of this plan claimed torchao had no cross-release regression harness. **That was
wrong**, and the correction is more useful than the error was.

`test/integration/test_load_and_run_checkpoint.py` does exactly this. It downloads three artifacts
from a version-tagged HuggingFace repo (for example
`torchao-testing/single-linear-Int4WeightOnlyConfig-v2-0.13.dev`): `model.pt`, a checkpoint
quantized by that older torchao version; `model_inputs.pt`; and `model_output.pt`, the output
computed at save time. It loads the checkpoint with *current* code, runs a forward pass, and
asserts:

```python
self.assertTrue(torch.equal(output, ref_output))
```

Bit-exact, across releases, same config path. Its docstring says the purpose plainly: "to make sure
there is no BC breaking changes when we make changes to tensor subclass implementations." Added in
PR #2792 (2025-08-20), still maintained in 2026 (PR #4111), and it runs in CI via
`.github/workflows/1xH100_tests.yml`.

**This strongly confirms the plan's central premise rather than undermining it.** A well-resourced
project independently concluded that same-compute-path-across-versions is exactly where bit-exact
comparison is the right bar, and built the harness to enforce it. The disagreement-with-InferSpec
reading would be that the problem is solved. Read the gating instead:

```python
@unittest.skipIf(not torch.cuda.is_available(), "Need CUDA available")
@unittest.skipIf(not is_sm_at_least_90(), "Checkpoints are produced in SM90+")
@unittest.skipIf(is_fbcode(), ...)
@unittest.skipIf(torch_version_at_least("2.11.0.dev"),
                 "Checkpoints need to be regenerated for torch >= 2.11.0")
```

Four observations, all read directly from the source:

1. **It requires an H100.** No CPU coverage at all.
2. **It self-disables on a torch version bump** until someone manually regenerates and re-uploads
   checkpoints. The harness is off, by construction, during exactly the window when the underlying
   framework changed most.
3. **The baselines live outside the repository**, on the Hub, and must be produced by hand. There is
   no mechanism that generates them.
4. **The model is `nn.Sequential(nn.Linear(32, 256))`** — one linear layer, five configs. It is a
   tensor-subclass serialization check, not a model-behavior check.

So the design constraint for InferSpec is sharper than "nobody does this." It is: *the discipline is
correct and a serious project maintains it by hand, at a cost high enough that coverage lapses on
version bumps and never reaches CPU.* Baseline generation, replay on commodity hardware, and
surviving a dependency bump without going dark are the parts that make it affordable. That is the
same list as W1 and W2.4.

---

## 2. What the codebase actually has

Verified 2026-07-25 on `feat/llama-cpp-proof-spike` at `0ef1402`. This inventory is complete; an
earlier revision omitted four crates and the adapter tree, which is why §3 now questions the scope
premise rather than asserting it.

| Component | Lines | State |
|---|---:|---|
| `crates/reference` | 2245 | Real |
| `crates/schema` | 1738 | Real. Typed validation, canonical JSON, content identities |
| `crates/normalize` | 1069 | Real. Canonical normalizer, `identity.rs`, logical points |
| `crates/oracles` | 1058 | Real. `ComparisonProfile`, `RepeatabilityProbe`, `SelfNoise`, `StableRepeatability`, tie classification, `Comparator` |
| `crates/runner` | 982 | Real. Containment per `decisions/f08-runner-containment.md` |
| `crates/fixture` | 800 | **Real, and load-bearing for W1.** Content-addressed bundle store: `manifest.canonical.json`, `model.safetensors`, `scenario.canonical.json`, `provenance.canonical.json`, BLAKE3 hashing |
| `crates/protocol` | — | Real. Frames, blobs, sessions, observation ABI |
| `adapters/reference`, `adapters/candle`, `adapters/llama-cpp` | ~3.6k | Real crates, workspace-excluded |
| `crates/gen` | 54 B | **Stub** |
| `crates/reduce` | 46 B | **Stub** |
| `crates/cli` | 137 B | **Stub** |
| `.cargo/config.toml` | — | **Absent** — no ISA baseline is pinned |

Two existing design decisions constrain everything below.

**The repeatability gate is better than what the incumbents do — preserve it.**
`StableRepeatability` has no public constructor, and `Comparator::prepare` requires one. A
nondeterministic engine therefore *cannot reach token comparison*: it is a type error, not a runtime
warning. vLLM loosened its oracle when it hit nondeterminism; InferSpec's type system refuses to
judge until the context is stable.

**The bundle format already exists.** `crates/fixture` is exactly the container pattern a replay
bundle needs. W1.2 extends it. Designing a second, parallel bundle format would be the single
worst outcome of this plan.

---

## 3. Scope premise — confirm before starting

This plan assumes Gate A items 5, 6, 8, and 9 are what remain. That assumption is **not fully
verified** and one item looks open:

**Gate A item 1** requires "1,000 generated in-profile fixtures are structurally valid."
`crates/gen` is a 54-byte stub, so nothing has generated fixtures at scale. If item 1 is open, it
rides on the same generator build as W2.4 and must be in that workstream's exit criteria.

**Items 2, 3, 4, 7** (adapter load rate, reference-vs-validator agreement, two-clean-reference
divergences, repeatability measured before judgment) are assumed satisfied by the existing
`reference`, `schema`, `oracles`, and `adapters` work, but this plan did not audit that claim.

**Action before W1 starts:** one pass over Gate A items 1-4 and 7 against the repo, recorded in
`decisions/`. It is cheap and the entire scope line depends on it. Do not skip it because the
answer seems obvious.

---

## 4. Workstreams

Five workstreams. W0 is a day-one parallel probe. W1 is the critical path. W2 depends on W1's
context pinning. W3 is independent. W4 depends on W0 and W1.

Sizes are rough and deliberately coarse: **S** = days, **M** = 1-3 weeks, **L** = over a month.

---

### W0 — UBSan retest (S) — start immediately, in parallel

The llama.cpp adapter is paused at build **b9986** (commit `91c631b2`, 2026-07-13) per
`decisions/llama-cpp-b9986-ubsan-review.md` and commit `b6136f5`. Research finding, 2026-07-25:

- Latest upstream release is **b10107** (commit `c0bc8591`, 2026-07-24).
- Across the 121 commits from b9986 to b10107, **no commit, PR, or issue mentions UBSan or
  undefined behavior sanitizer**, and no file under `.github/workflows/*sanitiz*` changed.
- `build-sanitize.yml` runs a sanitizer matrix, but for `UNDEFINED` the **test step is explicitly
  skipped** (`if: matrix.sanitizer != 'UNDEFINED'`, commented "skip run in Debug - very slow"). It
  compiles under `-fsanitize=undefined` and executes nothing.

Upstream CI provides no signal either way, and there is no evidence the UB class was fixed. Re-run
InferSpec's own UBSan repro against b10107 and record the result.

**This runs first because it is the cheapest action in the plan and it can invalidate all of W4.**
If the UB persists, the pause stands, the reviewed-pin option from the existing decision record
applies, and W4's demonstration needs rethinking. Learning that on day one is worth far more than
learning it after W1 and W2 have landed.

---

### W1 — Deterministic replay and first-divergence report (M-L)

**Delivers:** Gate A acceptance **#9**, and the *mechanism* for **#6**. Item 6 requires correct
localization "for seeded faults", so it is fully satisfied only once W2.4 lands. W1 alone cannot
close it, and this plan does not claim otherwise.

**Why ahead of the reducer (#8):** the reducer shrinks a reproducer that must already be replayable
on a clean checkout. Building `reduce` first optimizes an artifact nobody can re-run. Reduction also
needs a *stable* interestingness oracle; without W1 every reduction step inherits environment noise
and the reducer chases phantoms.

#### W1.0 — Blocking dependency: containment (S, decision work)

`decisions/f08-runner-containment.md` restricts the proof-phase runner to "trusted adapters and
trusted fixture generators; arbitrary external engines or model artifacts require a separate
stronger-sandbox decision before integration."

W1.2 runs engine binaries from a checkout that has never seen the original machine, and W4 targets
llama.cpp directly. Both are the case F-08 flagged. Resolve this **before** W1.2, by one of:

- scope replay to explicitly trusted, locally built adapters only (cheapest, probably sufficient
  for Gate A), or
- write the stronger-sandbox decision record F-08 anticipated.

Do not let this surface as a surprise at exit-criteria time.

#### W1.1 — Pin the execution context (M)

`crates/normalize/identity.rs` already captures run and environment identity. Extend it to a
load-bearing pin set, and make `replay` **hard-fail** when the context cannot be reconstituted.

The pin set, ordered by measured impact:

| Axis | Why it moves output | Control |
|---|---|---|
| Batch / ubatch size | Reduction split strategy is chosen from total batch size, not per-sample properties. Dominant source | llama.cpp `-b`/`-ub` (`common/arg.cpp:1543,1550`). Pin, and prefer batch size 1 for fixtures |
| Thread count | Float addition is not associative; a different work partition reorders the sum | llama.cpp `-t`/`-tb` (`common/arg.cpp:1399,1409`), `--cpu-mask` (`common/common.cpp:349`); Candle `CANDLE_NUM_THREADS`, falling back to `RAYON_NUM_THREADS` |
| CPU ISA baseline | AVX2 vs AVX512 vs NEON reassociate reductions differently | **Build-time only.** llama.cpp `GGML_NATIVE=OFF` plus explicit `GGML_AVX2`/`GGML_FMA`; Candle `rustc target-cpu`, compile-time `cfg!(target_feature)`, no runtime dispatch |
| Runtime ISA dispatch | `GGML_CPU_ALL_VARIANTS=ON` builds several variants and picks by CPUID at load — the same binary uses different kernels on different machines | Must be `OFF`. Silent reproducibility hazard |
| FMA contraction | Fusing multiply-add is one rounding instead of two | Pin `-ffp-contract`; keep `GGML_FMA` explicit rather than inherited |
| Attention kernel | `--flash-attn` on and off are different kernels with different reduction strategies, and are not bit-comparable | Pin the flag; record it in the manifest |
| Sampling seed | Sampling RNG only. **Does not address kernel reduction order** — a common misconception worth stating in the docs | llama.cpp `-s` (`common/arg.cpp:1868`); Candle `Device::set_seed` |

This decomposes into two pieces of very different size, which an earlier revision conflated:

- **(S) Pin our own build.** Add `.cargo/config.toml` with an explicit `target-cpu` baseline rather
  than `native`. Candle's own repo defaults to `target-cpu=native`, making its builds non-portable
  and non-reproducible across machines; if our adapter inherits that, every result is machine-local.
  Small change, outsized effect, land it first and standalone.
- **(M) Verify the pin at replay time.** Proving a *given binary* was built with a given ISA
  baseline, FMA setting, and flash-attention flag requires either build-time provenance embedded by
  the adapter build, or binary introspection. This is real engineering, not a corollary of the
  config file. `crates/fixture` already has a `provenance.canonical.json` slot; the natural design
  is for adapter builds to emit provenance the store records, rather than replay sniffing binaries.

**Design stance, borrowed from `rr` and Nix rather than MLflow/DVC/W&B:** capture a *small,
load-bearing, verified* pin set and hard-fail on mismatch. Do not capture a broad descriptive
manifest and hope. `rr` narrows nondeterminism to the process boundary and refuses to replay across
incompatible CPU families; Nix fixed-output derivations fail on hash mismatch. MLflow and W&B record
environment metadata descriptively and never verify it — a manifest that looks reassuring and
guarantees nothing. Fields that cannot be verified belong in a clearly separated advisory section.

**Do not claim more than is true.** Neither llama.cpp nor Candle ships batch-invariant kernels.
vLLM (`VLLM_BATCH_INVARIANT=1`, beta, tracked in issue #27433, requires compute capability ≥ 8.0)
and SGLang (`--enable-deterministic-inference`, restricted attention backends) have partial support
on the GPU-serving side. The CPU/edge stack InferSpec targets has none. InferSpec's determinism
comes from *process-level pinning*, not kernel guarantees, and the docs must say so plainly.

#### W1.2 — `inferspec replay <bundle>` (M)

Single command, clean checkout, no ambient environment assumptions.

- **Extend `crates/fixture`.** It already provides content-addressed storage,
  `manifest.canonical.json`, `model.safetensors`, and `provenance.canonical.json`. A replay bundle
  is a fixture bundle plus a pin set and an expected-result record. Do not invent a second format.
- **Weights by reference, not by value, in the common case.** The demonstration model is several
  hundred MB. Local bundles should reference weights by BLAKE3 hash into the existing store;
  full embedding is reserved for an explicitly exported portable capsule intended for a stranger.
  Without this, every fixture variant duplicates hundreds of megabytes.
- **On context mismatch: refuse to produce a verdict.** Report which pin could not be
  reconstituted. A best-effort replay that silently changes ISA is worse than no replay.

#### W1.3 — First-divergence report (S-M)

**Canonical JSON first, human rendering derived from it.** `crates/schema` already provides
canonical JSON, typed validation, and content identities, and
`decisions/thin-layer-adoption-plan.md` commits to a machine-readable result for CI consumption.
A5's wording says "human-readable divergence report"; satisfy that with a renderer over a schema'd
artifact rather than by emitting prose as the primary output. Low cost, and it makes the report
diffable, versionable, and consumable by the CI check the adoption plan describes.

Contents, in this order:

1. **Repeatability result first**, including run count and distinct-output count. If the engine is
   not self-stable, the report says so and issues no differential verdict. Already enforced by the
   `StableRepeatability` type; the report must surface it rather than bury it.
2. **First divergent token index** — the primary verdict.
3. **First logical point where the numeric margin crosses threshold** — localization.

**Exit criteria (W1):** on a clean checkout, one command reproduces a known divergence and names the
first divergent token and the first diverging logical point, emitting a schema-valid artifact.
Gate A #9, plus the mechanism for #6.

---

### W2 — Oracle metrics and the generator

**Delivers:** Gate A acceptance **#5**, the seeded-fault half of **#6**, and — if §3 confirms it is
open — **#1**.

#### W2.1 — SQNR, definition-compatible (S)

Implement SQNR in `crates/oracles` with the same definition torchao uses (`compute_error` in
`torchao/quantization/utils.py`): `20 * log10(||x|| / ||x - y||)`. Cite the source in the module
documentation. Numbers that cannot be compared to numbers practitioners already quote are worth
much less, and this costs nothing.

#### W2.2 — Threshold derivation, stated carefully (S)

Do not port torchao's threshold table. Its values are hand-tuned per configuration: `inf` where
exactness is expected, 39-45 dB for int8 paths, **5.0 for MXFP4** with an inline comment reading
"MXFP4 has lower precision so use lower threshold." That is a table of empirical settlements, not a
specification; copying it imports someone else's calibration as if it were physics.

Derive from the repeatability probe instead. Two cases, and the distinction matters:

- **Self-stable context** (expected for a pinned CPU fixture): `SelfNoise` reports zero distinct
  outputs. The noise floor is exactly zero, so *any* numeric difference is real and the threshold
  question does not arise. SQNR is then purely a localization aid, not a verdict.
- **Context that cannot be stabilized:** the measured self-noise distribution sets the floor below
  which a cross-engine difference is not evidence. Note that today's `SelfNoise` records *distinct
  output count*, not error magnitude. Extending it to carry a magnitude summary touches
  normative-adjacent comparison semantics and needs its own decision record. Do not slip it in as
  an implementation detail.

#### W2.3 — Verdict selection, ordering, and covering SQNR's blind spot (S)

**The oracle must first decide which verdict is legitimate**, per the exact-match boundary in §1:

- **Shared compute path** (same engine, same pinned context, differing only in build or in one
  controlled axis): token exactness is the verdict. Any difference is real.
- **Different implementations** (Candle vs llama.cpp, or any genuine kernel change): a
  tolerance-based verdict. Demanding bit-exactness here is a category error, and torchao's own test
  suite makes the same split for the same reason.

Encoding this as a type-level distinction rather than a runtime flag would fit the existing design,
where `StableRepeatability` already makes an illegitimate comparison unrepresentable. A comparison
that has not declared which regime it is in should not compile.

Within either regime: token exactness or tolerance is the primary verdict; SQNR localizes *where*.
A good aggregate SQNR must never suppress a token divergence: an L2 norm over a tensor is dominated
by the bulk of well-approximated values and is structurally insensitive to one low-magnitude logit
flipping an argmax. That is exactly why both checks are needed rather than either one.

Naming that blind spot is not the same as covering it. Add a third, cheap localization signal that
addresses it directly: **margin-to-flip** on the argmax (how close the top token was to being
displaced), and/or **top-k rank agreement**. Both are a few dozen lines, both are meaningful where
SQNR is blind, and top-k agreement is the axis vLLM already fell back to — so it is directly
comparable to what the ecosystem does today.

#### W2.4 — `crates/gen` and seeded faults (L — the largest item in this plan)

Gate A #5 requires detection of seeded faults in RoPE position, masking, transposition, KV position
advance, and tensor omission. That list is normative and this plan does not alter it. If §3
confirms Gate A #1 is open, this workstream also owes 1,000 structurally valid generated fixtures.

**Cap the first cut deliberately.** Gate A requires that seeded faults are detected — not a
research-grade fuzzing engine. v0 of `crates/gen` is: validity-by-construction generation over a
seeded choice sequence, sufficient coverage to hit the five named fault classes, one fault per
fixture. Swarm testing (Groce et al., ISSTA'12) and NNSmith's two-stage saturation avoidance are
genuinely good ideas and belong in W3's prior-art record as future directions. Building them now
turns a Gate A prerequisite into a multi-month subsystem.

Two design points that are *not* optional, because getting them wrong is expensive later:

- **Validity by construction**, composing constrained strategies over a seeded choice sequence
  rather than generate-and-reject. This also makes a future `crates/reduce` far simpler: a shrinker
  over the choice sequence reuses the generator and every candidate is valid by construction.
- **RNG choice is load-bearing.** Use `rand_chacha` or `rand_pcg`, **pinned to exact versions**.
  Never `StdRng` or `SmallRng` — the Rand project guarantees them no cross-release stream
  stability, and even the portable RNGs permit value-breaking changes across *minor* versions.
  Never sample `usize`. A fixture corpus whose seeds stop reproducing after a routine dependency
  bump is worthless.

**Detection-rate claims** must be stated the way the mutation-testing literature demands, because
this number is the first thing a skeptical maintainer will attack: name the fault operator set and
argue it resembles real historical engine bugs; filter equivalent mutants and say so; report
per-fault-class rates rather than one aggregate, since catching gross divergence while missing
subtle drift is a materially different product; version and seed the fault corpus so a third party
can reproduce the rate.

**Exit criteria (W2):** Gate A #5, full #6, item #1 if open, and the low-unresolved-negative-control
half of the Gate A stop condition (`inferspec_final_flexible_plan.md:709-716`).

---

### W3 — Prior-art record (S)

**Delivers:** the answer to "why not just use X," the question that kills unfunded tools. Cheap;
order-independent.

Add `decisions/prior-art-numerics-tooling.md`:

| Prior art | What it is | Why it does not close this gap |
|---|---|---|
| torchao `quant_logger` | ~10KB, two files, PR #3987 by vkuzo, merged 2026-03-05 | Instrumentation, not comparison. Logs `max_abs`/`avg`/`std` per linear weight and activation. No reference-vs-candidate notion, no diffing, no thresholds, no pass/fail. Documented purpose is choosing which layers to quantize. Tests are CUDA-gated, so no CPU CI |
| torchao `compute_error` | The SQNR helper | A metric, not a harness. Thresholds hand-tuned per config |
| `torch.ao.ns` numeric suite | Per-module float-vs-quantized comparison | Prototype status, PyTorch model graphs only. Not cross-engine, not GGUF |
| vLLM `check_logprobs_close` | The de facto comparison in vLLM model tests | Deliberately loosened to top-k overlap because strict token equality was unusable. Evidence of the gap, not a solution |
| Ekka (arXiv:2606.04594) | Amazon Science, differential diagnosis of silent inference errors | Closest published prior art to the thesis. Research artifact; no released tool found. **Read in full before finalizing external positioning** |
| lm-evaluation-harness in vLLM CI | Task-accuracy gates per backend | Answers "is the model still good," not "did this implementation change." Too expensive per PR; localizes nothing |
| torchao `kernel_preference` tests | Bit-exact assertions for quantize/dequantize primitives within one pinned kernel; SQNR across kernels | The right boundary, and evidence the discipline is real. Establishes where exactness is legitimate |
| torchao `test_load_and_run_checkpoint.py` | **Cross-release bit-exact harness.** `torch.equal` against an output saved by an older torchao version. PR #2792, maintained, runs in CI | **The closest prior art that exists, and it validates the premise.** Its limits are the product gap: H100-only, self-disables on a torch version bump pending manual checkpoint regeneration, baselines hand-produced and hosted off-repo, and the subject is a single `nn.Linear`, not a model |

Record swarm testing, NNSmith, Tzer, and halfempty-style speculative reduction here as future
directions, so that descoping them from W2.4 does not lose the reasoning.

State InferSpec's distinct claim in one sentence and no more: cross-engine, per-change, replayable,
with the execution context pinned rather than tolerated.

---

### W4 — llama.cpp demonstration (M)

Depends on W0 (does the pause lift) and W1 (is there anything to demonstrate).

#### W4.1 — Primary target: issue #16942, fixed by PR #16956

"Garbled output with repack above a certain thread count" (opened 2025-11-02, closed 2025-11-04,
fix commit `1f5accb8`).

- Model: **Llama 3.2 1B Instruct Q4_K_M**, a few hundred MB, freely available. File size varies by
  quantizer repo (roughly 650-810 MB) — pin the exact file and hash in the fixture, do not quote a
  size from memory.
- Reproduction: pure CPU, one flag. `llama-cli -m <model> --seed 1234 -p "Tell a pun" -n 32
  -no-cnv -t 26` garbles; `-t 25` is clean; `--no-repack` also fixes it.
- Root cause: a race in the CPU REPACK matmul. At high thread counts chunk count was forced equal
  to thread count, producing chunks small enough that NB_COLS alignment made adjacent chunks
  overlap.
- Why it is the right target: no git bisect, no GPU, no exotic ISA, no large model. A stranger
  reproduces it on a laptop in under ten minutes. **And it is thread-count-dependent output
  corruption — precisely the axis W1.1 pins.** The demonstration and the mechanism are one story.
- It is also a **shared-compute-path comparison** (one binary, one flag differing), so token
  exactness is the legitimate verdict here, per §1. The demonstration asserts the strong bar in the
  one place the strong bar is defensible.
- Caveat: the threshold is machine-dependent (26 threads on the reporter's EPYC). Sweep thread
  counts to find the local threshold before building anything around it, and treat the number as
  environment-specific.

#### W4.2 — Secondary target: issue #14848, fixed by PR #14927

"Embedding output differs significantly between b4712 and b4713" (closed 2025-07-30, fix commit
`a118d802`). Root cause was PR #14217 ("ubatch: new splitting logic"), which made
`llm_graph_input_cls::set_input` combine the CLS and RANK pooling cases when it should have combined
CLS and LAST. Backend-agnostic pooling-index math, so it reproduces on CPU by dropping `-ngl`.
Requires building two commits rather than flipping one flag. Keep as the build-to-build
demonstration.

**Correction to an earlier assessment:** issue #24764 was attributed to the `rope_back` operator
(PR #24725). It was not. The cause was PR #24724, which added an unguarded `kernel_concat_bf16`
without a BF16 capability check; #24725 merely forced recompilation of the rope pipelines and
exposed it. Fixed by PR #24747. It is a Metal shader-compilation defect on M3 Max, **not
reproducible on CPU at all**, and unsuitable as a target. Do not cite it as one.

#### W4.3 — Adoption approach

External, opt-in, manually run. Not a CI pull request, not on day one.

llama.cpp's `.github/workflows/` contains roughly fifty files and **none of them diff model outputs,
logits, perplexity, or embeddings against a baseline**. `bench.yml` was disabled in PR #9010 (merged
2024-08-15, citing issue #7893) and has stayed disabled for nearly two years — and even when it ran
it measured tokens per second, not fidelity. `hip-quality-check.yml` is a build sanity job despite
its name. The project accepts narrow, path-triggered CI and removes anything flaky.

The ask must therefore be zero maintainer cost: ship a tool a contributor chooses to run. Each of
#14848, #16942, and #24764 was caught by an end user, never by CI. The value proposition writes
itself and requires nobody to adopt anything.

---

## 5. Sequencing

```
W0 UBSan retest @ b10107  ──────────────┐   (day one, parallel, may kill W4)
                                        │
W1.1a .cargo/config.toml ISA pin        │   (small, standalone, first)
   │                                    │
W1.0 containment decision (F-08)        │
   │                                    │
W1.1b pin set + build provenance        │
   │                                    │
   ├── W1.2 replay, extending fixture ──┤
   │                                    │
   └── W1.3 schema'd divergence report ─┼──> Gate A #9
                                        │
W2.1-2.3 SQNR + margin-to-flip ─────────┤
                                        │
W2.4 crates/gen + seeded faults ────────┼──> Gate A #5, #6, (#1 if open)
                                        │
                                        └──> W4 demonstration (#16942)

W3 prior-art record ....................... any time

[then] crates/reduce ...................... Gate A #8 — not in this plan
[then] first queue review
```

---

## 6. Deferred, with reasons

| Deferred | Reason |
|---|---|
| `crates/reduce` (Gate A #8) | Needs a stable oracle (W1) and a generator (W2.4). Building it first means reducing against a noisy interestingness test, which produces confident nonsense. **Sequenced here, not delivered here** |
| Swarm testing, NNSmith saturation avoidance | Good ideas, not Gate A requirements. Recorded in W3 as future directions |
| Speculative parallel reduction (halfempty) | Belongs with `reduce`. Note for when that starts: caching verdicts by canonical candidate hash is close to mandatory when each oracle call runs two engines |
| Batch-invariant kernels | Neither target engine has them. Not InferSpec's problem, and attempting it is a different project |
| GPU paths | Every W4 target is CPU-reproducible. A GPU adds nondeterminism axes with no demonstration benefit |
| Quantization support | Gate A precedes it (`inferspec_final_flexible_plan.md:1223`). The practitioner conversation is about quantization; the demonstration need not be |
| Any public product claim | Product value remains `UNVALIDATED` per `decisions/product-validation-plan.md`. DV-01 is not started |

---

## 7. Risks

| Risk | Signal | Response |
|---|---|---|
| Scope premise is wrong (§3) | The Gate A 1-4, 7 audit finds open items | Revise this plan before starting, not during |
| F-08 containment blocks W1.2 | Replay needs to run an engine the containment decision does not cover | W1.0 exists to catch this early. Prefer narrowing replay's trust scope over writing a sandbox decision under time pressure |
| Pinning is insufficient and fixtures still flap | Repeatability probe reports nondeterministic in a pinned context | Information, not failure. It bounds the claim. Report the axis and narrow scope rather than loosening the oracle |
| W2.4 expands without limit | Generator work exceeds its cap | The cap in W2.4 is the control. Swarm testing and saturation avoidance are already descoped; hold that line |
| Reduction slippage (when `reduce` starts) | Reduced fixture still diverges, but for a different reason | Fold a dispatch fingerprint into the interestingness predicate, not just "outputs differ." Standard C-Reduce failure, well documented |
| #16942 threshold does not reproduce locally | `-t 26` is clean on the test machine | Expected. Sweep thread counts; the mechanism is machine-dependent by nature |
| UBSan issue persists at b10107 | W0 fails | The pause stands; the reviewed-pin option applies. Do not unpause on hope |
| Over-reading one data point | Plan drifts toward quantization-specific work | This plan adds no scope. Items 5, 6, 9 were already committed |

---

## 8. Non-goals

Does not start DV-01, does not authorize outreach beyond what is already drafted, does not open a
llama.cpp pull request, does not add an engine, does not touch Phases B-E, does not deliver Gate A
#8, and makes no public claim about product value.

---

## 9. Open questions for the owner

1. **Scope premise (§3).** Confirm Gate A items 1-4 and 7 against the repo before authorizing work.
   Everything here depends on that answer.
2. `plan.md` at the repository root, or `decisions/gate-a-completion-plan.md` following the existing
   convention? Root placement risks confusion with `inferspec_final_flexible_plan.md`.
3. Does extending `SelfNoise` to carry an error-magnitude summary (W2.2) require its own decision
   record? It is adjacent to normative comparison semantics.
4. Is `x86-64-v3` the right ISA baseline, or should the pin be a per-target table?
5. **Would a hand-scoped minimization for the #16942 case only — not the general reducer — make the
   demonstration materially more persuasive?** Showing localization precision beats showing replay
   alone, and "we reproduce a bug that was already fixed" is a weak framing on its own. This is a
   scope trade-off, so it is the owner's call rather than a unilateral addition.

---

## 10. Revision history

**Revision 4 (2026-07-25)** — **correction.** Revision 3 claimed, on a targeted negative search,
that torchao had no cross-release regression harness. That was wrong.
`test/integration/test_load_and_run_checkpoint.py` asserts `torch.equal` against outputs saved by
older torchao versions, runs in CI, and has been maintained since PR #2792 (2025-08-20). §1 now
records the harness and what its four skip-guards reveal about the cost of maintaining one:
H100-only, self-disabling on torch version bumps pending manual checkpoint regeneration, hand-built
baselines hosted off-repo, and a single-`nn.Linear` subject. The finding strengthens the plan's
premise rather than weakening it — a serious project reached the same conclusion about where
bit-exactness belongs — and it relocates the gap from "nobody does this" to "doing it is expensive
enough that coverage lapses." Prior-art table updated. **Lesson recorded: a negative finding from
one search pass is not a fact.**

**Revision 3 (2026-07-25)** — after reviewing torchao's
`kernel_preference` tests. Changes: added §1's exact-match boundary, which is now a design constraint —
token exactness is legitimate only where two runs share a compute path, and cross-engine comparison
is the different-kernel case where a tolerance verdict is the honest one. This corrects an earlier
framing that treated token exactness as universally the strong bar. Rewrote W2.3 so the oracle
first selects which verdict regime applies, and proposed encoding that at type level. Noted that
both W4 targets are same-engine comparisons, which is why the strong bar is defensible there. Added
torchao's `kernel_preference` tests to the prior-art record, including the targeted negative
finding that no cross-release or golden-file regression harness exists in that repo.

**Revision 2 (2026-07-25)** — after two audit passes. Changes: completed the §2 inventory, which
had omitted `crates/fixture`, `crates/schema`, `crates/reference`, and the adapter tree; added §3
questioning the scope premise, since Gate A #1 looks open; corrected the scope line to items 5, 6,
9 (item 8 is sequenced, not delivered); attributed the first-divergence ladder to A4 rather than
A5; narrowed W1's claim from "delivers #6" to "delivers the mechanism for #6"; promoted the UBSan
retest to a day-one parallel workstream (W0); added W1.0 for the F-08 containment dependency; made
W1.2 extend `crates/fixture` instead of designing a new bundle format, and reference weights by
hash; made W1.3 a schema'd artifact with a derived human rendering; added margin-to-flip and top-k
rank agreement to cover the SQNR blind spot the plan had named but not addressed; capped W2.4 and
descoped swarm testing and NNSmith saturation avoidance to W3; split W1.1 into the small config pin
and the genuinely larger build-provenance verification; added effort sizes; removed a
mischaracterized llama.cpp precedent (#21126 was stale-bot-closed, not maintainer-rejected, and was
about tool sandboxing, not testing); corrected a workflow file count and an SGLang issue status;
replaced a specific model file size with an instruction to pin the exact file and hash.
