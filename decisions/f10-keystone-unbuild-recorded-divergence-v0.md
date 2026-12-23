# F-10 keystone unblock: buildable second engine with recorded cross-engine divergence

- **Status:** ACCEPTED — partial. The second engine is buildable and produces recorded
  cross-engine divergence (unblock-condition items 1-partial and 2); the per-adapter
  build/closure identity capture remains a stub (item 1 incomplete), recorded here as a
  tracked defect rather than concealed.
- **Supersedes / revisits:** [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md)
  §4 (unblock condition) and §8 (revisit trigger). This record supplies the divergence data
  the successor deferred; it does **not** set any comparison threshold.
- **Owner:** InferSpec architect (delegated). Human authorization: "I hereby unblock the
  second engine" (2026-08-27), authorizing the Candle aarch64 build/provenance decision.

## 1. What was authorized and what was done

The user authorized unblocking the F-10 keystone: producing a buildable second engine that
records cross-engine divergence from the clean-cross-implementation arms. Two code changes
were required and are made; neither invents a tolerance, threshold, or identity.

### 1.1 Executor thread-control fix (`crates/cli/src/calibration.rs`)

The stock Candle adapter's `verify_thread_controls` requires `RAYON_NUM_THREADS=1` AND
`CANDLE_NUM_THREADS=1`. The runner clears the parent environment and supplies these only when
`AdapterProgram::with_cpu_thread_count` is set. The WP-03/WP-04 `RealExecutor` constructed
`AdapterProgram::new(...)` with the default `cpu_thread_count: None`, so the runner supplied
neither variable and the Candle adapter failed its environment check
(`EngineError::Environment` → `AdapterErrorCode::Internal` → `adapter_failure`).

Fix: the executor now pins `cpu_thread_count = 1` (a deterministic single-thread resource
policy) on every adapter program. This is wiring the resource policy the adapter contract
requires; it is not a behavioural change to the reference path (the scalar reference adapter is
single-threaded and unaffected). The same-compute-path slots that previously failed the
environment check now collect.

### 1.2 Generator RMSNorm epsilon f32-exactness (`crates/gen/src/lib.rs`)

The stock Candle adapter requires `rms_norm_epsilon` and `rope_theta` to satisfy exact
`f64 → f32 → f64` round-trip equality (`decisions/candle-stock-spike.md` §"Both `rope_theta`
and `rms_norm_epsilon` must satisfy exact `f64 -> f32 -> f64` round-trip equality"; Candle
narrows both to f32 in its CPU kernels, so a non-exact value would be silently rounded and
corrupt cross-engine comparison). The generator previously hardcoded
`rms_norm_epsilon: 1e-5`, which is **not** f32-exact (`1e-5 → f32 → f64 = 9.999999747e-6 ≠
1e-5`), so **every** generated fixture was rejected by the Candle adapter with
`UnsupportedCapability`, while the scalar reference (which computes RMSNorm in f64 and
accepts any finite f64 epsilon) accepted them. The two arms could never meet on a common
workload.

Fix: the generator now emits `rms_norm_epsilon: 2f64.powi(-10)` = `0.0009765625`
(= 2⁻¹⁰). This value is (a) a canonical finite binary64 value carried by `ModelSpec` per
`decisions/v0-mathematical-profile.md` R10 ("`rope_theta` and `rms_norm_epsilon` remain the
canonical finite binary64 values carried by `ModelSpec`"), and (b) exactly representable in
binary32, so both the f64 reference evaluator and the f32 Candle engine accept it without
narrowing. `rope_theta: 10_000.0` is unchanged (already f32-exact).

This does **not** change the v0 mathematical profile: the profile leaves the epsilon *value*
to `ModelSpec` (it pins only that it is a finite binary64 carried by `ModelSpec`). The
generator is the sole producer of empirical `ModelSpec`s; choosing an f32-exact value is
within the generator's authority and is forced by the Candle adapter's reviewed
narrowing-rejection contract. Reference golden tests use their own epsilon values (`1.0`,
`0.75`, `0.5`, `f64::MAX`) and are unaffected; the constructed-controls reproducibility anchor
(`1f2a46…`, hardcoded vectors) is unaffected; the gen materialize-determinism test still
passes (round-trips the same constant).

## 2. Build configuration (the buildable second engine)

- **Adapter:** stock Candle CPU/f32, adapter ID `inferspec.candle-0_11_0-stock-cpu.v1`,
  evaluator ID `candle.llama-0_11_0-stock-f32.v1`.
- **Target:** `aarch64-apple-darwin`. Host probe: `hw.optional.arm.FEAT_FP16=1` (present).
- **Build request:** `-C target-cpu=generic -C target-feature=+fp16` via
  `CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS`, exactly the accepted exception in
  [`candle-stock-spike-aarch64-fp16-amendment.md`](candle-stock-spike-aarch64-fp16-amendment.md)
  §"the exception's complete target-compilation Rust ISA set is exactly".
- **Lockfile:** `adapters/candle/Cargo.lock` SHA-256
  `f52d86732831be6466c12fb8eecc8f9445fc6c9e80c1522a43ad03f459d5e9df`, matching the
  amendment's pinned digest exactly (verified: `shasum -a 256 adapters/candle/Cargo.lock`).
- **Result:** `inferspec-candle-adapter` builds and its 15 contract tests pass.

## 3. Recorded cross-engine divergence (the unblock data)

Collected with `inferspec calibration-collect --reference-adapter <scalar>
--candidate-adapter <candle>` against the W1.P v0 roster. All five clean-cross-implementation
slots (ordinals 33–37, seeds 0–4) are **collected** (promoted from the prior
`UnavailableProvenance` exclusion) and record `relation: different`:

| Ordinal | Seed | Left impl | Right impl | Relation | Left run-id (×3 repeatable) | Right run-id (×3 repeatable) |
|---|---|---|---|---|---|---|
| 33 | 0 | scalar-f64 | candle-f32 | different | `47824af7…` | `81dcb61f…` |
| 34 | 1 | scalar-f64 | candle-f32 | different | `db5be0bf…` | `55e63726…` |
| 35 | 2 | scalar-f64 | candle-f32 | different | `259639fe…` | `59360af2…` |
| 36 | 3 | scalar-f64 | candle-f32 | different | `8290394f…` | `b4d657b8…` |
| 37 | 4 | scalar-f64 | candle-f32 | different | `fa97398c…` | `a600b733…` |

Per-slot evidence (all five):
- **Repeatable per engine:** each engine produces one unique `RunId` across its three
  serialized runs (deterministic).
- **Distinct across engines:** left and right `RunId`s differ for all five slots.
- **Descriptive metrics are finite and non-degenerate:** finite `sqnr`, finite
  `reference_norm`, finite `residual_norm`; top-5 token sets agree in membership and rank
  (`overlap_count = 5`, `same_rank_count = 5`) while the underlying final-logit **values**
  differ (the divergence is numerical, not token-identity).
- **Run-ids are real:** they are computed by `identity::build_run_id` from the actual
  normalized adapter output (`Normalizer::normalize`), not stubbed.

This is the divergence data the F-10 successor (§4 item 2, §8 revisit trigger) deferred.
The exact-tie relation and the exact-equality (R7) relation remain the only production
comparison outcomes; `different` here is **descriptive** and authorizes no token-level
accusation and no threshold.

## 4. Honest defect disclosure — build/closure identity is a stub (item 1 incomplete)

The F-10 successor §4 item 1 requires the second engine to "produce recorded build,
executable, and execution-closure identities." The collected manifest records
`build.state = "recorded"` for both subjects, **but the `build.digest` is a constant
placeholder** `BlobDigest::digest(b"calibration-build")`, identical for the reference and the
Candle subject (and identical across every slot and every arm). The same stubbing applies to
the subject's `execution_context_digest`, set to `BlobDigest::digest(b"calibration-evidence")`
in `subject_from_runs` (`crates/cli/src/calibration.rs:578-581`).

Concretely, in the collected artifact the left and right subjects share:
- `build.digest = 6792e68da6c7e5e49195eb80d38fe6f3dd21d16e38e33c35ba89100751f54575` (both)
- `execution_context_digest = 06ead4597769dfc3b44aef6fa302bba1810518d07f3f615154f371571fda56d2` (both)

while differing only in `implementation_id` and `run_ids`. The real per-adapter provenance the
executor does capture (`RecordedProvenance::resolve` → `environment_digest`,
`dispatch_digest`) feeds the normalizer's `RunId` construction and is **not** surfaced on the
subject. So:

- The **divergence evidence is real** (run-ids, metrics, `relation` are genuinely computed
  from adapter output).
- The **build/closure identity capture is a stub** introduced in WP-03 (`068ce70`), with no
  `TODO`/`FIXME` marker and not flagged by the WP-03 review. It claims `state: recorded`
  with a fake constant digest, in violation of
  [`w1-p-comparison-calibration-preregistration.md`](w1-p-comparison-calibration-preregistration.md)
  §3 ("a build identity that is either recorded or typed unavailable. Pair arms require
  recorded build identities") and §2.2 ("separately captured source tree, lockfile, compiler,
  flags, executable, native-library, loader, dispatch, and floating-point identities").

This is recorded as **defect: stub build/closure identity**. It is out of scope for "unblock
the second engine" (which concerns buildability + divergence, both achieved) and is tracked
separately. Until it is fixed, the F-10 successor §4 item 1 is only **partially** satisfied:
the engine is buildable and produces real run-ids, but does not yet produce a real recorded
build/closure identity. The successor's threshold-bearing path (item 3) is therefore still not
reachable on this artifact alone.

## 5. What this record does and does not authorize

**Authorizes** (unblock-condition items satisfied):
- A buildable second engine with recorded cross-engine divergence on the clean-cross arms
  (items 1-partial, 2).
- WP-05 / W3.0 clean pair is now **executable**: the named pair (scalar
  `reference.scalar.v0` + stock Candle `candle.apple-aarch64.v0`, denominator = 5
  clean-cross slots seeds 0–4) runs and diverges. The pair's *acceptance* still needs the
  build/closure-identity defect fixed (§4).
- W4.0 reduction target may be selected against a real divergent candidate (a seeded fault
  whose failure survives the stock observation path can now be tested against the
  exact-equality relation between the two engines).

**Does not authorize** (still forbidden):
- Setting any near-tie or numerical comparison threshold. `different` is descriptive; no
  margin, SQNR, or top-k value authorizes a token-level accusation.
- A `NearTieResolved` / `NumericalCompared` verdict. The WP-07 verdict seal is unchanged.
- Treating the stubbed `build.digest` as a real provenance. Any successor proposing a
  threshold-bearing policy must first fix the build/closure-identity capture (§4) so item 1
  is fully satisfied.
- Relaxing `unavailable never matches unavailable`.

## 6. Gates

All repository gates green at the implementation revision:
- `cargo fmt --all --check` — PASS
- `cargo clippy --workspace --all-targets -- -D warnings` — 0 warnings
- `cargo test --workspace` — 61 suites, 0 failed (incl. the asserted constructed-controls
  reproducibility anchor `1f2a46…`, unaffected by the epsilon change)
- Candle adapter contract tests — 15 PASS (under the accepted build flags)
- `production_manifest_depends_only_on_the_normalized_abi` — PASS
- No `#[allow]` in any tracked source.

The collected artifact itself is not checked in (it is host-build-sensitive); the divergence
table in §3 is the portable record.

## 7. Evidence basis

- [`candle-stock-spike.md`](candle-stock-spike.md) — the f32-exact epsilon/theta requirement.
- [`candle-stock-spike-aarch64-fp16-amendment.md`](candle-stock-spike-aarch64-fp16-amendment.md)
  — the accepted aarch64 build exception and the pinned lockfile digest.
- [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) — §4
  unblock condition, §8 revisit trigger.
- [`v0-mathematical-profile.md`](v0-mathematical-profile.md) — R10: epsilon/theta are
  canonical finite binary64 values carried by `ModelSpec`; the value is left to `ModelSpec`.
- [`w1-p-comparison-calibration-preregistration.md`](w1-p-comparison-calibration-preregistration.md)
  — §2.5 clean-cross arm (seeds 0–4), §2.2 build-identity requirement, §3 identity boundary.
- [`wp-04-w1p-v0-collection-transcript.md`](wp-04-w1p-v0-collection-transcript.md) — the
  prior 5×`UnavailableProvenance` exclusion these slots replace; §load-induced
  `AdapterFailure` on heavy scalar slots.

Owner: InferSpec architect (delegated, human-authorized)

Date: 2026-08-27
