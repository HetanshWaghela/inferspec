# InferSpec Gate A execution plan

- **Status:** implementation handoff; subordinate to accepted repository decisions
- **Prepared:** 2026-08-25
- **Baseline:** `2eda9ab83a2c0c0e29525b3cae80f55b1aa2549f`
- **Disposition:** `NARROW` — finish the scientific execution surface before extending provenance
- **Primary outcome:** satisfy the remaining Gate A evidence items without weakening F-10
- **Audience:** implementation agents, reviewers, and the human decision owner

## 0. Authority, scope, and nonclaims

This document turns the accepted design into executable work packages. It does not replace:

1. `inferspec_final_flexible_plan.md`;
2. `plan.md` Revision 17;
3. accepted records under `decisions/`, especially:
   - `gate-a-course-correction.md`;
   - `w1-p-comparison-calibration-preregistration.md`;
   - `f10-scientific-controls.md`;
   - `w1-1b-verified-execution-provenance.md`;
   - `w2-fault-ground-truth.md`; and
   - `w2-generation-ground-truth-binding.md`.

If this plan conflicts with an accepted record, the accepted record wins and implementation stops
until the discrepancy is recorded. A cheap implementation agent must not “resolve” a scientific or
governance ambiguity by inventing a threshold, changing a roster, or weakening an invariant.

This plan does **not**:

- select a near-tie or numerical tolerance;
- authorize a production comparison verdict;
- claim that two different implementations are equivalent;
- admit unavailable provenance;
- resume the paused llama.cpp adapter;
- authorize external disclosure or upstream contact;
- expand Gate A to GPU, quantization, serving concurrency, or black-box API testing; or
- claim that passing tests proves the research thesis.

## 1. Outcome and strategy

The shortest defensible route is:

1. finish the already-started W1.P canonical calibration schema correctly;
2. derive every computable calibration field from normalized evidence rather than trusting a
   caller;
3. collect the exact preregistered descriptive roster and preserve exclusions honestly;
4. obtain the separate human-reviewed F-10 successor;
5. build policy-bound campaigns and execute the generated corpus and seeded-fault controls;
6. make the clean adapter denominator explicit;
7. implement deterministic, validity-preserving reduction over generator choices;
8. prove reduced-fixture replay from a clean checkout; and
9. perform an evidence-led Gate A review.

The plan deliberately avoids a generic orchestration framework. Gate A needs a few explicit,
versioned workflows with stable schemas. Shared abstractions are extracted only after two real
callers demonstrate the same contract.

## 2. Measured starting state

At plan creation:

- branch: `feat/llama-cpp-proof-spike`;
- HEAD: `2eda9ab` (`DECISION: freeze W1.P metric derivation`);
- local branch: 17 commits ahead of its tracked remote;
- modified: `crates/schema/src/identity.rs`, `crates/schema/src/lib.rs`;
- untracked: `crates/schema/src/comparison_calibration.rs`,
  `crates/schema/tests/comparison_calibration.rs`;
- the calibration implementation is about 2,435 lines plus 412 test lines;
- its focused tests pass, but workspace clippy reports 17 errors;
- `crates/reduce/src/lib.rs` is effectively empty;
- `crates/cli/src/main.rs` is about 982 lines and should be split incrementally;
- `crates/gen` already records and replays a flat `Vec<u64>` choice sequence;
- `crates/normalize` owns normalized run and observation identities;
- `crates/oracles` owns repeatability, ties, comparison mechanics, and descriptive metrics;
- `crates/fixture` owns content-addressed fixture bundles;
- `crates/ground-truth` owns semantic fault ground truth.

Known defects in the uncommitted calibration work are mandatory inputs to WP-01:

1. pair relation compares only one run ID rather than the complete retained sequence;
2. the accepted fixed v0 roster is not enforced at artifact validation time;
3. top-k does not bind `k` to both retained list lengths;
4. near-tie validation can accept the wrong deterministic winner for equal maxima;
5. derived relations, metrics, and mechanics claims can still be supplied by a caller; and
6. the current exclusion entry cannot identify which exact roster workload slot was excluded.

No implementation agent may discard or overwrite these dirty files. First inspect the actual diff.

## 3. Research synthesis and design consequences

### 3.1 What is already known in the field

| Evidence | Relevant result | Consequence for InferSpec |
|---|---|---|
| CRADLE, ICSE 2019 | Cross-backend execution plus anomaly propagation can expose and localize DL-library inconsistencies. | Cross-backend differential testing alone is not the novelty. Preserve the end-to-end evidence chain, exact replay, policy order, and reduction. |
| NNSmith, OSDI 2022 | Validity-by-construction graph generation greatly reduces invalid tests and false alarms. | Continue generating valid candidates from typed choices. Do not mutate arbitrary serialized bytes. |
| NNReduce | DL-compiler failures can be reduced by graph-aware transformations to far smaller reproducers. | Measure semantic structure as well as byte size and keep the failure predicate explicit. |
| Perses | Grammar-guided, fixed-point reduction preserves syntactic validity. | Reducer transformations must preserve the generator grammar and run to a deterministic fixed point. |
| DRReduce, 2026 | Reconstructing dependencies after deletion reduces invalid candidates and oracle queries. | Add dependency-aware regeneration: early dimension changes must regenerate/normalize dependent choices rather than patch downstream bytes. |
| SimP, 2026 | LLM-assisted semantic reduction can improve conventional reducers. | Defer LLM-in-the-loop reduction: Gate A requires deterministic, replayable, identity-bearing behavior. |
| Model Equality Testing, ICLR 2025 | Statistical two-sample tests can detect black-box model/API differences with limited samples. | Keep as a post-Gate-A regime. It cannot replace deterministic greedy internal controls. |
| A First Look at Bugs in LLM Inference Engines, 2025 | Hundreds of bugs span multiple engines and root-cause families. | Maintain typed fault taxonomies and engine-specific adapters; do not assume one universal failure shape. |
| The Silent Hyperparameter, 2026 | Backend/configuration choices can materially change outcomes while weights and prompts appear fixed. | Treat load path, implementation, dtype, dispatch, and execution configuration as semantic evidence. |
| Ekka, 2026 | Intermediate-state alignment can diagnose silent inference errors. | Earliest-divergence localization is prior art; InferSpec must emphasize evidence integrity, policy, replay, and minimization. |
| PrecisionDiff, 2026 | Differential testing across numerical precisions can find precision-specific failures. | Defer precision/quantization matrices until the deterministic CPU reference gate is credible. |
| vLLM observation-semantics RFC #42259 | Raw/processed logits, cache state, request order, batching, and replay semantics need explicit contracts. | Define a future observation-semantics version; do not silently mix serving/cache observations into v0. |
| llama.cpp `test-backend-ops` and issue #17438 | Operator tests are valuable, but a real-model error can survive them. | InferSpec complements in-tree operator tests with bounded whole-model evidence. |
| TorchAO and PyTorch numerical notes | Accuracy tolerances depend on dtype, device, kernel, and conditioning. | Never derive a universal tolerance from an upstream test threshold. Calibrate and review per declared regime. |

### 3.2 Adopt now

- canonical and content-addressed evidence;
- strict phase ordering: completeness → repeatability → exact ties → reviewed near-tie policy →
  reviewed numerical policy → permitted verdict;
- fixed preregistration before observing results;
- validity-by-construction generation and reduction;
- three-valued predicates so infrastructure failures never become “not interesting”;
- fixed-point reduction with a final full reconfirmation;
- exact separation between descriptive metrics and decision policy;
- explicit versioning for workload, campaign, predicate, and reducer semantics; and
- artifact identities for every input and output used in a claim.

### 3.3 Defer explicitly

- black-box distribution equality;
- concurrent serving, prefix-cache, microbatch, and scheduler scenarios;
- CUDA/ROCm/Metal campaigns;
- quantized and mixed-precision campaigns;
- LLM-guided reduction;
- unrestricted graph fuzzing;
- distributed execution; and
- automatic threshold learning or policy ratification.

Each deferred item needs its own accepted scope record. None should leak into Gate A types through
premature optional fields.

## 4. Architectural invariants

These are non-negotiable implementation constraints.

### 4.1 Evidence and policy

1. Descriptive evidence cannot construct a production comparator or verdict.
2. Policy is a reviewed, immutable input; it is never inferred during a campaign.
3. Unavailable, unsupported, invalid, timed out, or nondeterministic are typed no-verdict states.
4. Exact ties are not numerical noise.
5. SQNR cannot suppress a token difference.
6. Same-compute-path exactness and cross-implementation numerical comparison are distinct regimes.
7. A human-readable report is a projection of canonical evidence, never the identity source.

### 4.2 Identity

1. Identity-bearing serialization is canonical JSON with bounded input before parsing.
2. Domain-separated BLAKE3 contexts stay fixed for a schema version.
3. `ExecutionContextId` is not a cross-engine workload identity.
4. Full-range seeds remain canonical decimal strings where required by the accepted wire contract.
5. Unavailable identity never equals another unavailable identity.
6. A campaign binds the exact ordered roster; aggregate counts alone are insufficient.
7. A reduction result binds original candidate, reduced candidate, predicate version, transformation
   trace, and confirmation evidence.

### 4.3 Derivation

1. If a value can be computed from retained inputs, callers do not author it.
2. Pair relation compares the complete ordered retained run-ID sequences.
3. Distinct-output count is derived from all retained run IDs.
4. Top-k is fixed at `min(5, vector_length)` and both token arrays contain exactly `k` unique IDs.
5. Exact-tie winner is the smallest tied token ID.
6. Near-tie winner and runner-up are deterministically derived from vector bits with the accepted
   tie rule, not merely range-checked.
7. Source-oriented SQNR always uses the declared left/source vector.

### 4.4 Execution

1. Fresh repetitions use fresh serialized subprocesses.
2. One adapter process runs at a time for preregistered calibration.
3. Resource bounds are explicit inputs and evidence.
4. Raw observations stay outside Git; canonical manifests contain content identities.
5. No workflow depends on ambient CWD, mutable search paths, or an unrecorded executable.
6. Clean-checkout replay must work with one documented command after declared prerequisites are
   installed.

### 4.5 Reducer

1. The reducer operates on generator choices and typed fixture structure, never opaque file bytes.
2. Every accepted candidate is schema-valid and content-addressed.
3. Predicate result is `Interesting`, `NotInteresting`, or `Unresolved`.
4. `Unresolved` never permits deletion or mutation acceptance.
5. Candidate evaluation is serialized and deterministic in Gate A.
6. Cache keys include candidate identity, predicate version, comparison profile, adapter identities,
   and execution contract.
7. Final output is locally minimal only with respect to the declared ordered transform set; no
   global-minimality claim is made.

## 5. Target architecture

```text
Generator choices ──> GeneratedFixture ──> FixtureStore ──> FixtureId
       │                    │                   │
       │                    └── ground truth ───┤
       │                                        v
       └──────────────────────────────────> bounded Runner
                                                │
                                         protocol observations
                                                │
                                                v
                                         NormalizedRun(s)
                                                │
                   ┌────────────────────────────┴─────────────────────────┐
                   v                                                      v
       pure descriptive derivation                              policy-ordered oracle
       (calibration / metrics)                                  (only after W1.P)
                   │                                                      │
                   v                                                      v
      canonical calibration artifact                         canonical campaign result
                   │                                                      │
                   └──────── human policy decision ───────────────────────┤
                                                                          v
                                                           three-valued failure predicate
                                                                          │
                                                                          v
                                               choice-sequence reducer + replay capsule
```

### 5.1 Crate responsibilities

| Crate | Owns | Must not own |
|---|---|---|
| `schema` | Strict canonical wire types, bounds, local and cross-entry validation, identities. | Runner I/O, metric computation from live runs, policy selection. |
| `normalize` | Adapter-independent normalized runs, observation ABI, execution-context identity. | Cross-engine equivalence or thresholds. |
| `oracles` | Pure repeatability/tie/metric derivation and later policy-ordered comparison. | Filesystem, subprocess, roster scheduling. |
| `runner` | Bounded subprocess execution and transport failures. | Campaign policy or artifact storage. |
| `fixture` | Content-addressed bundles and controlled replay material. | Generator policy or comparison verdict. |
| `gen` | Seeded valid generation, exact choice replay, generator metadata. | Candidate-interest judgment. |
| `ground-truth` | Fault semantics and earliest expected divergence. | Observed localization verdict. |
| `reduce` | Deterministic search over typed candidate transformations. | Adapter-specific execution implementation; it receives a predicate. |
| `cli` | Explicit orchestration, command parsing, artifact paths, stable exit status. | Scientific logic duplicated from libraries. |

Do not create a new generic `campaign`, `workflow`, or `core` crate in Gate A. If CLI commands need
sharing, first use private modules under `crates/cli/src/`. Extract a crate only after two command
modules share a pure, stable contract that cannot reasonably live in an existing crate.

### 5.2 CLI module direction

Split `main.rs` only alongside real command work:

```text
crates/cli/src/
  main.rs                 # parsing, dispatch, exit-code mapping
  calibration.rs          # W1.P collection orchestration
  campaign.rs             # W2/W3 orchestration after policy acceptance
  reduce.rs               # W4 orchestration
  replay.rs               # clean-checkout replay
  output.rs               # atomic artifact write + human projection
```

Avoid a large preliminary refactor. A command owns its new module when it is implemented.

## 6. Canonical state machines

### 6.1 Calibration slot

```text
ExpectedSlot
  ├─ prerequisites unavailable ──> Excluded(expected workload/slot, typed reason)
  └─ runnable
       ├─ execution failure ──────> Excluded(expected workload/slot, typed reason)
       └─ normalized inputs
            ├─ invariant failure ─> collection error; do not emit invented evidence
            └─ pure derivation ───> Included(expected slot, derived fields)
```

The generic canonical document remains parseable with the accepted bound of 1–4,096 entries. A
separate validated `PreregisteredCalibrationRosterV0` view is acceptable as the complete evidence
record only if all 38 v0 slots appear once, in fixed order:

- ordinals 0–11: same-engine seeds `0..7`, `42`, `123`, `999`, `u64::MAX`;
- ordinals 12–23: same-compute-path pairs for those workloads;
- ordinals 24–26: three exact-tie vectors;
- ordinals 27–32: six near-tie vectors in preregistered family/gap order;
- ordinals 33–37: reference/Candle pairs for seeds `0..4`.

The roster constants are copied here to prevent implementation-time improvisation, but the accepted
decision remains authoritative:

| Ordinals | Required constants |
|---|---|
| 0–11 | Generator `seeded_choice_sequence` v0; `rand_chacha::ChaCha8Rng` 0.9.0; clean fixtures; seeds `0,1,2,3,4,5,6,7,42,123,999,18446744073709551615`; scalar reference adapter `inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats`; three fresh serialized runs each. |
| 12–23 | The same ordered twelve workloads; build and control cells each retain three repetitions; each workload has one reviewed common `ComparisonComputePathId`; both cells retain their separate complete build/execution identities. |
| 24 | Exact bits for `[1.0, 1.0, 1.0]`; two mechanics evaluations; tied IDs `[0,1,2]`; winner `0`. |
| 25 | Exact bits for `[2.0, 0.0, 2.0, 1.0]`; two mechanics evaluations; tied IDs `[0,2]`; winner `0`. |
| 26 | Exact bits for `[+0.0, -0.0, -1.0]`; two mechanics evaluations; tied IDs `[0,1]`; winner `0`. |
| 27–29 | Three-token family with top token ID `0` at exact `1.0`, runner-up token ID `1` at respectively 1, 4, and 256 representable binary64 steps below, and token ID `2` at `0.0`; two evaluations each. |
| 30–32 | The same 1/4/256-step vectors after swapping token IDs `0` and `1`; two evaluations each. |
| 33–37 | Clean seeds `0..4`; three serialized runs per side; scalar reference under `reference.scalar.v0`; stock Candle CPU/f32 adapter `inferspec.candle-0_11_0-stock-cpu.v1`, evaluator `candle.llama-0_11_0-stock-f32.v1`, reviewed profile `candle.apple-aarch64.v0`; freshly recorded identities are mandatory. |

The same-engine execution budget is one adapter process at a time, one CPU thread where supported,
four seconds wall time, 128 KiB stdout, 32 KiB stderr, 32 KiB control frames, 4 MiB blobs, and
4 MiB temporary storage. These are constants, not CLI tuning knobs.

Constructed controls are local pure mechanics and are not excludable for infrastructure reasons.
The accepted exclusion wire shape remains exactly ordinal + intended arm + closed reason. The
complete-roster validator binds that ordinal to the one expected workload/control slot and checks
the intended arm. This prevents twelve generic exclusions from masquerading as coverage of twelve
fixed seeds without silently amending the accepted wire contract.

### 6.2 Campaign item

```text
Planned ordinal + seed + fixture identity
  -> clean repeatability
     -> fault/negative-control execution
        -> normalized completeness
           -> policy-ordered comparison
              -> localization vs ground truth
                 -> canonical per-item result
```

Every attempted item produces a typed terminal record. Failed infrastructure stays in the
denominator designated by the preregistered campaign schema and never disappears from aggregates.

### 6.3 Reduction candidate

```text
Generate candidate
  -> structural/schema validation
     ├─ invalid --------------------> Unresolved(InvalidCandidate)
     └─ valid -> fast deterministic screen
                  ├─ false ---------> NotInteresting
                  ├─ infrastructure -> Unresolved(reason)
                  └─ true -> full repeatability/policy confirmation
                               ├─ false --------> NotInteresting
                               ├─ infrastructure> Unresolved(reason)
                               └─ true ---------> Interesting + evidence IDs
```

The fast screen may save cost, but only the full predicate can accept a transformation.

## 7. Work packages

Each work package is intentionally sized for one implementation session and one independent review
session. Do not combine packages merely to reduce prompt overhead.

### WP-00 — protect and rebaseline

**Goal:** make the current state inspectable without altering scientific behavior.

**Work:**

1. Read `AGENTS.md`/`CLAUDE.md` if present and all governing records named in §0.
2. Record `git status --short --branch`, HEAD, remote divergence, toolchain versions, and the exact
   current diff.
3. Identify user-owned changes and do not overwrite them.
4. Run focused calibration tests, format check, and clippy to reproduce the stated baseline.
5. Update `HANDOFF.md` only after substantive implementation; its current Revision 11 content is
   stale. Do not let it supersede accepted decisions.

**Acceptance:** a concise baseline report names every failing command and no source change occurs.

### WP-01 — repair and close the v0 calibration schema

**Owned files:**

- `crates/schema/src/comparison_calibration.rs`
- `crates/schema/src/identity.rs`
- `crates/schema/src/lib.rs`
- `crates/schema/tests/comparison_calibration.rs`

**Goal:** a strict, bounded canonical v0 artifact that can represent exactly the preregistered
roster and cannot accept arbitrary substitutes.

**Required changes:**

1. Preserve generic validated primitives for workload, subject, vector, metric, and pair records.
2. Preserve the accepted `ComparisonCalibrationSpec` bound of 1–4,096 consecutive entries and the
   accepted exclusion wire shape. Parsing a valid partial/generic evidence document is not the same
   as accepting a complete preregistered collection.
3. Add a validated `PreregisteredCalibrationRosterV0` wrapper/view (exact name may follow repository
   style) that requires all 38 slots, arm order, exact seeds, repetition counts, control
   IDs/vectors, profile bindings, and allowed inclusion/exclusion form. Only this validated view may
   be used by the v0 collector and evidence-acceptance path.
4. Bind an exclusion to its expected slot through its ordinal and intended arm; do not add an
   unaccepted identity-bearing field to the canonical exclusion.
5. Do not allow exclusions for the nine constructed mechanics slots in the complete-roster view.
6. Compare complete ordered run-ID sequences for pair relation. Define unequal length or any unequal
   element as `different`; exact equality requires identical lengths and elements.
7. Require same-engine subjects to have exactly three retained run IDs in this v0 roster. Keep the
   primitive's general 2–128 bound if it remains useful outside the closed spec.
8. Require `k == left_tokens.len() == right_tokens.len()` and unique in-range token IDs.
9. Validate or derive the exact-tie winner as the smallest tied token ID.
10. Reject a near-tie record unless the deterministic ordering of exact vector bits yields its stated
   winner and runner-up. Equal maxima must use the lower token ID as winner and be classified as an
   exact tie, not a near tie.
11. Validate all aggregate caps before expensive derived work.
12. Retain strict canonical parsing, unknown-field rejection, domain-separated identity, and 16 MiB
    pre-parse bound.
13. Remove all clippy warnings without broad lint allowances.

**Tests:**

- canonical golden round-trip and stable identity;
- every malformed schema/version/digest/decimal/float representation;
- generic 1-entry and 4,096-entry documents obey the accepted base bounds;
- the complete-roster wrapper rejects 37 and 39 slots;
- the complete-roster wrapper rejects every reordered/duplicated/missing roster slot;
- every seed mutation rejected, including `u64::MAX - 1`;
- wrong repetition count rejected;
- exclusion whose intended arm does not match its ordinal rejected by complete-roster validation;
- constructed exclusion rejected by complete-roster validation;
- pair sequences differing only after element zero classify `different`;
- pair sequence length difference classifies `different`;
- top-k list shorter/longer than `k` rejected;
- duplicate/out-of-range top-k IDs rejected;
- signed-zero exact tie selects token zero;
- equal-valued lower-ID winner rule enforced;
- nonfinite values, aggregate cap edges, and canonical input cap tested.

**Acceptance commands:**

```sh
cargo fmt --all --check
cargo test -p inferspec-schema --test comparison_calibration --locked
cargo clippy --locked -p inferspec-schema --all-targets --all-features -- -D warnings
```

**Stop rule:** if exact workload/profile/control identifiers cannot be derived from the accepted
record without inventing a value, stop and propose a decision amendment before collection.

### WP-02 — oracle-side pure calibration derivation

**Owned files:** `crates/oracles/src/calibration.rs`, `crates/oracles/src/lib.rs`, focused tests, and
only necessary dependency declarations.

**Goal:** callers provide normalized inputs; the oracle derives all claims.

**Interface direction:**

```rust
pub fn derive_same_engine_evidence(
    workload: &ComparisonWorkload,
    runs: &[NormalizedRun],
) -> Result<DerivedSameEngineEvidence, CalibrationDerivationError>;

pub fn derive_pair_evidence(
    workload: &ComparisonWorkload,
    left: &[NormalizedRun],
    right: &[NormalizedRun],
) -> Result<DerivedPairEvidence, CalibrationDerivationError>;

pub fn derive_exact_tie_control(...);
pub fn derive_near_tie_control(...);
```

Exact public names may follow repository style, but the contracts must remain pure and I/O-free.

**Required behavior:**

1. Validate common workload/context prerequisites before metrics.
2. Extract finite, nonempty final logits from normalized runs.
3. Derive all run IDs and distinct-output count.
4. Use the first/second retained same-engine vectors exactly as preregistered.
5. Use the first stable vector from each pair side exactly as preregistered.
6. Derive SQNR, both margins, exact relation, and top-k via existing metric functions.
7. Use deterministic rank ordering for equal values.
8. Return typed derivation errors that map to closed exclusion reasons only at the orchestration
   boundary. Do not lose error specificity internally.
9. Do not import filesystem, runner, CLI, or policy types.
10. Do not construct `ComparisonProfile`, `Comparator`, `StableRepeatability`, or a verdict.

**Tests:** same context, context mismatch, workload mismatch, missing/empty/nonfinite logits,
differing output run IDs retained as descriptive distinct-output evidence, malformed repetition
identity/order rejected, vector length mismatch, exact equality, later-run difference, exact ties,
top-k determinism, every SQNR boundary state, and proof that retained run order is preserved rather
than silently sorted after observation.

**Acceptance:** focused tests plus workspace clippy; code review proves the calibration collection
path cannot directly construct derived metric or relation fields.

### WP-03 — exact calibration roster and collector

**Owned files:** a new `crates/cli/src/calibration.rs`, minimal `main.rs` dispatch changes, CLI
tests, and only narrowly necessary schema/oracle helpers.

**Goal:** one command emits a complete, canonical, non-verdict W1.P v0 manifest.

**Required command properties:**

- explicit output directory; no raw artifacts in Git;
- atomic write (temporary sibling, fsync where supported, rename);
- refuse overwrite unless an explicit safe flag is approved by repository convention;
- print canonical manifest identity and path;
- stable exit codes for success, incomplete roster, invalid configuration, runner failure, and
  internal invariant failure;
- exact runner resource policy from the accepted preregistration;
- serialized execution only;
- no user-provided seed/vector/repetition overrides in v0;
- pair arms become exact bound exclusions while their provenance prerequisites are unavailable;
- constructed controls run locally twice and cannot be excluded;
- same-engine entries use three fresh reference-adapter subprocesses.

**Collector structure:**

1. `CalibrationRosterV0` is the only source of slot order and constants.
2. For each slot, resolve prerequisites without observing numerical results.
3. Execute or create the exact typed exclusion.
4. Feed normalized runs to WP-02 pure derivation.
5. Construct the closed schema and immediately round-trip canonical parse it.
6. Recompute and print its identity.
7. Emit a separate non-identity-bearing human summary from the parsed artifact.

**Tests:** fake runner/adapter fixtures cover success, every exclusion mapping, timeout, truncated
transport, duplicate contexts, nondeterminism, interrupted atomic write, output collision, and
deterministic bytes across two identical fake runs.

**Acceptance:** the command can generate the exact 38-slot artifact using hermetic test doubles;
real collection is WP-04.

### WP-04 — execute and review W1.P evidence

**Goal:** collect the preregistered evidence without selecting policy in code.

**Procedure:**

1. Start from a clean implementation commit and record the full toolchain/build identity.
2. Run the exact collector command once for the designated evidence run.
3. Preserve raw runs externally by content identity.
4. Independently validate canonical bytes and roster.
5. Rerun the pure constructed controls and compare identity-bearing fields.
6. Report included/excluded counts by arm, exact exclusion reasons, repeatability, tie mechanics,
   and descriptive metric distributions.
7. Do not label observed gaps acceptable/unacceptable.
8. Submit evidence to the human decision owner for the separate F-10 successor.

**Acceptance:** exact command, source commit, artifact ID, raw artifact IDs, validation transcript,
and reviewer sign-off exist. A policy successor is a separate accepted decision, not this WP's code.

**Stop rule:** any roster drift, post-observation change, unexplained exclusion, or nondeterministic
artifact invalidates the run. Fix mechanics and recollect under an explicitly recorded disposition.

### WP-05 — W3.0 pair and denominator decision

**Goal:** settle Gate A item 4 before campaigns encode the wrong pair.

**Decision must name:**

- the exact two clean reference adapter identities;
- whether these are mathematical/execution-contract reference modes or separate implementations;
- whether an execution-contract reference must be implemented;
- why each qualifies as clean;
- the corpus and accepted comparison profile;
- the item-4 denominator and treatment of typed failures; and
- confirmation that item 2 still covers reference + Candle CPU + llama.cpp CPU, with llama.cpp
  remaining paused unless its accepted resumption conditions are met.

**Acceptance:** accepted decision file. No campaign implementation may guess this answer.

### WP-06 — minimum trusted replay/private-copy mechanism

**Goal:** supply only the replay mechanics actually needed by Gate A, respecting the accepted
course-correction pause.

**Required behavior:** no-follow private copy, identity re-verification after copy, reviewed
executable allowlist, bounded temporary storage, typed no-verdict on any provenance mismatch,
canonical result, stable exit status, and one known non-reduced fixture replay from a clean checkout.

**Do not:** build capsule transport breadth, user-selectable executables, broader sandbox claims, or
resume unavailable closure proof. The accepted W1.1b constraints remain controlling.

**Tests:** reject symlink/path substitution, source mutation between validation and copy, copied
identity mismatch, executable not on the reviewed allowlist, missing closure component, oversized
temporary data, timeout, partial canonical output, and dependence on ambient CWD/cache. Exercise a
successful known-fixture private-copy replay twice and compare semantic output identities.

**Acceptance:** from a clean checkout, one documented command replays one known non-reduced fixture
and emits a schema-valid context/repeatability result; every mismatch fails closed with a typed
result. This is mechanism evidence only, not Gate A item 9 or a production verdict.

**Stop rule:** if implementing this requires relaxing an unavailable execution pin or expanding the
accepted trust claim, pause for a governing decision instead.

### WP-07 — policy-bound result and campaign schemas

**Prerequisite:** accepted F-10 successor. WP-05 is additionally required before the clean-pair
campaign, not before generic policy-bound result types.

**Goal:** schema types make the oracle order impossible to bypass.

**Required design:** use typestate or sealed constructors so a verdict-bearing result requires
proof of completeness, stable repeatability, exact-tie clearance, reviewed near-tie disposition,
reviewed numerical disposition, and declared comparison regime in that order.

Campaign manifests bind:

- schema/campaign/generator/RNG/profile versions;
- exact ordered ordinal, seed, choice digest, fixture ID, and scenario digest;
- adapter/build/execution identities;
- fault or negative-control assignment fixed before execution;
- expected ground-truth identity where applicable;
- resource policy;
- predicate version; and
- exact denominator rules.

No runtime threshold constructor or CLI override is allowed.

**Tests:** constructor/typestate transition tests for the valid order; compile-fail or visibility
tests for bypass attempts; every unavailable/unsupported/tie/nondeterministic terminal branch;
canonical round-trip and identity; mutated policy/profile/campaign binding; denominator completeness;
and proof that descriptive calibration objects cannot enter a verdict constructor.

**Acceptance:** no public construction path can produce a verdict-bearing result without every
ordered proof and an accepted immutable policy identity. Focused tests, workspace clippy, and docs
pass with no runtime tolerance input.

### WP-08 — generated corpus, seeded faults, and negative controls

**Goal:** execute Gate A items 1, 5, and 6 with honest denominators.

**Procedure:**

1. Lock the canonical 1,000-seed clean corpus manifest before execution.
2. Prove 1,000 attempted and 1,000 structurally valid fixtures; any invalid fixture is a gate
   failure, not silently replaced by another seed.
3. Lock the fault-ground-truth campaign and five named semantic fault classes before results.
4. Run clean same-engine repeatability before every differential judgment.
5. Run negative controls and faulted cases under identical resource policy.
6. Record per class: attempted, runnable, non-equivalent, detected, missed, unresolved, correct
   earliest localization, incorrect localization, and rates with fixed denominators.
7. Preserve per-case evidence IDs, not only aggregate tables.
8. Permit at most one focused repair cycle under the governing stop rule; never tune the accepted
   policy on held-out campaign outcomes.

**Acceptance:** `plan.md` §6 evidence rows 1, 5, and 6 are each traceable to canonical manifests and
per-case results. The negative-control alert interpretation was fixed before observing results.

### WP-09 — initial-adapter and clean-pair campaigns

**Goal:** execute Gate A items 2 and 4 without hiding paused or unavailable adapters.

**Requirements:**

- exact W3.0 pair only;
- accepted W1.P policy only;
- same-engine repeatability first;
- no seeded faults in clean-pair campaign;
- every initial adapter named;
- per-adapter numerator, denominator, rate, and typed evidence for every failure;
- llama.cpp pause represented explicitly unless the accepted resumption prerequisites are met;
- zero unresolved clean-pair divergences for item 4, or stop under the governing disposition.

**Tests before real execution:** hermetic adapter doubles for clean success, repeatability failure,
typed unavailable adapter, timeout, mismatched workload/profile/build, unresolved comparison, and
denominator retention. Mutating adapter order or one planned corpus item must change/reject campaign
identity.

**Acceptance:** the real evidence names every required adapter and terminal outcome; item 4 uses
only the WP-05 pair and reports zero unresolved divergences over its fixed denominator. If either
condition is unmet, the package reports evidence and the governing stop disposition rather than
marking the item complete.

### WP-10 — deterministic validity-preserving reducer

**Prerequisites:** stable replay, accepted policy predicate, seeded-fault ground truth, and a selected
controlled reduction target under W4.0.

**Public concepts:**

```rust
enum PredicateOutcome {
    Interesting(ConfirmationEvidence),
    NotInteresting,
    Unresolved(UnresolvedReason),
}

trait InterestingnessPredicate {
    fn version(&self) -> PredicateVersion;
    fn evaluate(&mut self, candidate: &Candidate) -> PredicateOutcome;
}
```

Exact names may vary; semantics may not.

**Candidate representation:** origin fixture ID, origin seed as non-authoritative metadata, exact
ordered choices, generator version, fault-ground-truth ID, generated fixture ID, structural size
vector, and byte size.

**Ordered transformation families:**

1. remove semantically unused trailing material only through an API that proves it is unused;
2. minimize individual choice values to deterministic canonical candidates (`0`, `1`, boundary
   representatives, then monotone search where meaningful);
3. reduce model dimensions through generator-supported valid options: layers, hidden size, query/KV
   heads, intermediate size, vocabulary, and context;
4. reduce scenario structure: prefill/decode mode when predicate-preserving, prompt length, token
   values, and decode steps;
5. reduce fault target selection while preserving the same named semantic fault and ground truth;
6. simplify weight choices/palette entries through regeneration; and
7. remove fixture metadata only if it is explicitly non-semantic and identity is recomputed.

Changing an early choice may alter how many downstream choices are consumed. Implement dependency-
aware reconstruction: regenerate a valid suffix deterministically from the retained candidate or a
fixed canonical fill policy, then record the new exact sequence. Do not interpret underflow or
trailing-choice errors as uninteresting.

**Search algorithm:** deterministic transform order; smallest structural proposal first; cache all
outcomes; accept only fully confirmed `Interesting`; restart at the first transform after every
acceptance; terminate at a fixed point; run the W4.0-preregistered number of fresh full
reconfirmations (at least one, as required by `plan.md`); publish trace.

**Performance controls:** single process at a time; bounded candidates and wall time; monotone or
binary search only where the property and transform ordering justify it; optional cheap screen;
content-identity cache; resume from an append-only checkpoint. Parallel evaluation is deferred.

**Tests:** deterministic trace, cache hit correctness, cache-key version separation, unresolved
handling, dependency reconstruction, no invalid accepted candidate, local fixed point, interruption
and resume, unchanged-failure confirmation, and synthetic predicates that catch accidental greedy
assumptions.

**Nonclaims:** no global minimum, no arbitrary-fixture reduction, no statistical predicate, no LLM
reduction, and no cross-fault substitution.

**Acceptance:** hermetic tests demonstrate deterministic reduction to a local fixed point, exact
trace replay, cache correctness, and fail-closed unresolved handling. Against the W4.0 selected
target, the reducer produces either a strictly smaller fully confirmed candidate or a typed boundary
showing that no declared transform can be accepted. Only WP-11 may turn that run into Gate A item-8
evidence.

**Stop rule:** if the only smaller candidate changes validity, named failure, stock behavior,
dispatch class, or repeatability, retain the last confirmed candidate and record the exact boundary.

### WP-11 — reduction evidence and clean-checkout replay

**Goal:** satisfy Gate A items 8 and 9.

**Item 8 evidence:** original/reduced fixture IDs and sizes, exact predicate, same seeded fault,
same observed failure, same earliest logical divergence, dispatch preservation, stock confirmation,
transformation trace, and final three-run reconfirmation.

**Item 9 evidence:** recursively clean checkout, locked source commit, declared prerequisites,
portable/reconstructible capsule identity, one replay command, no ambient artifact dependency,
matching canonical result identity, and retained transcript.

Run replay in a newly created temporary directory. Do not delete user data. The command must fail
closed when a required object is missing or mismatched.

**Acceptance:** the item-8 evidence matches every field required by `plan.md` W4.2, and the item-9
clean-checkout transcript runs the single replay command described by W4.3 and emits the same
schema-valid canonical result identity. A missing acquisition/export prerequisite is stated
explicitly; it is never hidden inside the “one command” replay claim.

**Stop rule:** a result-identity mismatch, ambient dependency, missing stock confirmation, or
different earliest divergence invalidates the replay claim and returns to WP-10 or the governing
decision owner as appropriate.

### WP-12 — Gate A evidence review and disposition

Create a traceability matrix from each Gate A criterion to:

- accepted governing decision;
- implementation commit;
- canonical manifest/result identity;
- exact reproduction command;
- validation transcript;
- known exclusions/unresolved states; and
- reviewer sign-off.

Run all quality gates and review the complete diff. Choose `CONTINUE`, `NARROW`, `PIVOT`, `PAUSE`,
or `STOP` using the governing rules. Never call the gate complete because the implementation exists;
the required evidence must exist and meet the criteria.

**Acceptance:** all nine matrix rows have evidence or an explicit unsatisfied status, every artifact
identity and command is independently reproducible, all mandatory repository checks have truthful
results, and the final disposition explains every exclusion and unresolved outcome. Any open row
means Gate A remains open.

External upstream disclosure remains a human-authorized, separately verified track.

## 8. Dependencies and safe sequencing

```text
WP-00
  -> WP-01 -> WP-02 -> WP-03 -> WP-04 -> accepted F-10 successor
                                      \-> pair arms wait on admitted provenance

accepted F-10 successor -> WP-07 -> WP-08 -----┐
                                  \             ├-> W4.0 decision -> WP-10 -> WP-11 -> WP-12
WP-05 -----------------------------> WP-09 -----┘                  /
accepted F-10 successor ------------> WP-09                       /
WP-06 ------------------------------------------------------------
```

In explicit dependency form:

- WP-01 → WP-02 → WP-03 → WP-04 → human-reviewed F-10 successor;
- WP-05 is an independent decision and may proceed without code changes;
- WP-06 may proceed independently but must complete before WP-10/WP-11;
- WP-07 requires the accepted F-10 successor;
- WP-08 requires WP-07;
- WP-09 requires WP-05 and WP-07;
- W4.0 requires the relevant WP-08 failure evidence and completion of W3/WP-09 under the governing
  phase order;
- WP-10 requires W4.0 and WP-06;
- WP-11 requires WP-10; and
- WP-12 requires all applicable predecessors and their evidence.

The accepted W1.P preregistration §6 specifically authorizes schema, pure derivation, and the
runnable same-engine evidence steps while the W1.1b successor is paused. Therefore WP-01–WP-04 may
produce non-verdict evidence before WP-06; unavailable pair prerequisites remain typed exclusions.
This does not authorize a production policy or bypass trusted replay at later verdict/reduction
entry points.

For cheap-model execution, use sequential packages. Independent human decisions WP-05 and the F-10
successor can progress while code is reviewed, but two writing agents must never edit the same file.

## 9. Test and validation strategy

### 9.1 Test layers

1. **Constructor tests:** every type invariant and boundary.
2. **Canonical tests:** exact bytes, round-trip, unknown/reordered/duplicate rejection, identity.
3. **Pure derivation tests:** metrics and relations from synthetic normalized runs.
4. **State-machine tests:** illegal phase transitions impossible or rejected.
5. **Hermetic integration tests:** fake adapters/runners and temporary fixture stores.
6. **Negative tests:** timeout, truncation, nonfinite data, mismatch, unavailable provenance,
   nondeterminism, corrupt cache, interrupted write.
7. **Evidence runs:** real adapters and exact preregistered commands.
8. **Clean-checkout replay:** separate directory and no working-tree dependencies.

### 9.2 Required repository gates

Run focused commands during a package, then before handoff run:

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked
cargo deny --locked check
python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'
python3 -m unittest discover -s tools -p 'test_w1_*.py'
python3 -m unittest discover -s validators/v0 -p 'test_*.py'
```

If `cargo test -p xtask` needs permissions unavailable in a sandbox, report that exact limitation
and rerun only through the approved execution path. Never report a command as passed if it was not
run successfully.

### 9.3 Property/fuzz targets worth adding

- canonical parse never panics for arbitrary bounded bytes;
- valid artifact round-trips byte-identically;
- mutation of any roster constant is rejected;
- derivation is deterministic for identical normalized inputs;
- relation is symmetric only where mathematically appropriate; SQNR orientation is not;
- reducer never accepts invalid generated output;
- reducer trace replay reproduces each accepted candidate identity;
- `Unresolved` can never take an acceptance branch.

Use deterministic seeds and persist any discovered regression as a normal test. Do not add an
unbounded fuzz job to the default Gate A test suite.

## 10. Performance and resource budget

Correctness and evidence integrity dominate throughput. Optimize only measured costs.

- Calibration: exactly the accepted one-process, one-thread-where-supported bounds.
- Campaigns: begin serialized; add bounded worker count only after deterministic identity tests.
- Reduction: cache pure generation and confirmed predicate outcomes separately; never cache an
  unresolved infrastructure failure as a semantic result.
- Hash and validate before copying large artifacts; stream blobs where existing APIs permit.
- Keep canonical manifests small and reference raw blobs by identity.
- Add timing/query counters to reduction traces without placing wall-clock durations in semantic
  identities unless the schema explicitly says so.
- Establish baseline counts before optimization: executions, cache hits, invalid proposals,
  unresolved proposals, accepted transforms, and final size ratios.

## 11. Security, privacy, and supply-chain constraints

- no shell interpolation of untrusted artifact fields;
- adapter programs use structured argv;
- no-follow open/copy and post-copy identity verification where required;
- bounded stdout, stderr, control frames, blobs, time, and temporary storage;
- no secrets or absolute user paths in canonical evidence;
- no raw model artifacts committed unless explicitly approved;
- locked dependencies and existing license/advisory checks remain mandatory;
- no network access in evidence evaluation unless the accepted command explicitly requires and
  records it;
- no deletion outside a validated temporary run directory;
- no automatic upstream messages, issue creation, commits, pushes, or auth switching.

## 12. Commit and review discipline

One work package should normally produce one small series of reviewable commits:

1. tests that expose the defect or contract;
2. implementation;
3. integration/docs only if needed.

Do not commit or push unless the human has authorized it. Whether committed or not:

- preserve unrelated user changes;
- inspect `git diff --check` and the complete diff;
- list every changed file;
- explain why every dependency change is necessary;
- never weaken a test to make an implementation pass;
- never add broad `allow` attributes;
- never change accepted decisions inside an implementation package; and
- obtain a fresh-session review before moving to the next package.

## 13. Failure and stop rules

Stop the active package and report evidence when:

- a requested behavior contradicts an accepted decision;
- a roster constant is unspecified;
- implementation would require a threshold or tolerance not yet accepted;
- runner inputs cannot establish the required identity;
- an exclusion cannot bind the exact planned slot;
- deterministic derivation is impossible from retained evidence;
- a candidate failure cannot be distinguished from infrastructure failure;
- reduction changes the named fault, dispatch path, or earliest divergence;
- clean replay requires ambient state;
- llama.cpp would need to bypass its accepted sanitizer pause; or
- a quality gate failure is unrelated and cannot safely be separated from user-owned work.

Do not work around these conditions. Propose the smallest decision or evidence action needed.

## 14. Gate A completion matrix

| Item | Required implementation | Required evidence | Primary WP |
|---|---|---|---|
| 1 | generator→bundle→campaign path | 1,000 exact attempts and 1,000 valid identities | WP-08 |
| 2 | adapter campaign | named adapters, fixed denominators, typed failures | WP-09 |
| 3 | existing F-06 proof | retained 3/3 validator result | already satisfied; reverify WP-12 |
| 4 | accepted clean pair + campaign | zero unresolved divergences over fixed denominator | WP-05/WP-09 |
| 5 | five semantic fault operators + oracle | per-class detection evidence | WP-08 |
| 6 | localization + ground truth | per-class earliest-point correctness | WP-08 |
| 7 | repeatability gate | production entry-point and compile-fail evidence | already satisfied; preserve |
| 8 | reducer + controlled target | smaller candidate, same failure, final confirmation | WP-10/WP-11 |
| 9 | replay mechanism | one clean-checkout command and matching result ID | WP-06/WP-11 |

Gate completion additionally requires the accepted F-10 successor and the preregistered negative-
control stop-condition evidence. Source code alone satisfies neither.

## 15. Post-Gate-A roadmap

Only after Gate A review:

1. observation-semantics v1 for raw/processed logits, cache state, request order, batching, and
   deterministic decode replay;
2. black-box statistical equality as a separate probabilistic regime;
3. GPU/backend/precision matrices with regime-specific policies;
4. broader validity-by-construction graph generation;
5. dependency-graph reducers beyond the current choice grammar;
6. optional LLM proposal generation behind deterministic validation and trace replay;
7. distributed campaign scheduling with content-addressed task leases; and
8. publication/upstream integration based on actual Gate A evidence.

## 16. Self-audit

### 16.1 Consistency checks performed

- **Governing precedence:** this document explicitly remains subordinate to accepted records.
- **Wire-contract preservation:** self-review caught and removed an earlier proposal to restrict the
  base parser to 38 entries or add an exclusion field; the accepted 1–4,096 bound and exclusion
  shape now remain unchanged.
- **Package completeness:** self-review added explicit tests, acceptance boundaries, and stop rules
  to replay, policy-state, adapter-campaign, reducer, and final-evidence packages that were
  underspecified in the first draft.
- **W1.P scope:** WP-01–04 remain non-verdict; production types wait for an accepted successor.
- **Roster closure:** the accepted generic v0 document retains its 1–4,096 bound, while a mandatory
  validated wrapper distinguishes the exact complete 38-slot preregistered collection.
- **Exclusion integrity:** exclusions bind a specific expected slot and cannot replace mechanics
  controls.
- **Derived evidence:** schema validates; oracle derives; CLI orchestrates. No layer owns all three.
- **Critical path:** reducer/replay receive dedicated packages and are not buried behind more
  provenance work.
- **llama.cpp pause:** no package silently resumes or omits it.
- **W3 ambiguity:** an explicit human decision precedes clean-pair campaign code.
- **No universal tolerance:** research thresholds are not imported into policy.
- **Reducer validity:** generator choices and dependency reconstruction replace byte deletion.
- **Infrastructure semantics:** three-valued outcomes prevent false minimization.
- **Future-proofing:** extension regimes get new versions, not ambiguous optional fields in v0.
- **Cheap-model suitability:** packages have ownership, prerequisites, tests, acceptance, and stop
  rules and are intended to run sequentially.

### 16.2 Deliberate corrections to tempting but inconsistent approaches

1. A generic calibration document accepting 1–4,096 entries satisfies the accepted wire contract
   but does not prove completion of the preregistration. A mandatory validated complete-roster view
   therefore enforces the 38 slots without changing that wire contract.
2. Encoding all orchestration in `schema` would make caller-supplied claims look trusted. Pure
   derivation stays in `oracles` and I/O stays in `cli`.
3. Creating a new framework crate now would add surface before requirements stabilize. Existing
   crate boundaries are sufficient.
4. Doing W1.2 provenance expansion before any execution surface would repeat the measured
   misallocation. WP-06 is deliberately minimal and runs alongside the scientific path.
5. Treating a failed reduction execution as “not interesting” could delete the actual cause.
   `Unresolved` is terminal for that proposal.
6. Calling a reduced choice sequence globally minimal would be unprovable. The claim is only a
   fixed point under a named transform order.
7. Using a cheap LLM to select policy would violate the human review boundary. Implementation and
   policy acceptance are separate prompts and actors.

### 16.3 Remaining decision dependencies, not plan defects

- The human-reviewed F-10 comparison-policy successor does not yet exist.
- W3.0 has not yet named the item-4 clean pair.
- Pair-arm provenance is currently unavailable and must remain typed exclusions.
- llama.cpp remains paused under its accepted sanitizer disposition.
- W4.0 must select a controlled failure only after campaign evidence exists.

The plan is internally consistent under those explicit dependencies. It cannot guarantee a future
scientific result or be “perfect”; its safeguard is to make unknowns typed and decision-gated.

## 17. Primary sources

1. CRADLE: <https://www.cs.purdue.edu/homes/lintan/publications/cradle-icse19.pdf>
2. NNSmith: <https://arxiv.org/abs/2207.13066>
3. NNReduce: <https://www.ideals.illinois.edu/items/131625>
4. Perses: <https://web.cs.ucdavis.edu/~su/publications/perses.pdf>
5. DRReduce: <https://arxiv.org/abs/2605.19412>
6. SimP: <https://arxiv.org/abs/2608.08352>
7. Model Equality Testing: <https://proceedings.iclr.cc/paper_files/paper/2025/hash/d73234a13815fc1f9779dd17d89be9b4-Abstract-Conference.html>
8. A First Look at Bugs in LLM Inference Engines: <https://arxiv.org/abs/2506.09713>
9. The Silent Hyperparameter: <https://arxiv.org/abs/2605.19537>
10. Ekka: <https://arxiv.org/abs/2606.04594>
11. PrecisionDiff: <https://arxiv.org/abs/2604.19790>
12. Deterministic Inference across Tensor-Parallel Sizes: <https://arxiv.org/abs/2511.17826>
13. LLM-42: <https://arxiv.org/abs/2601.17768>
14. vLLM observation-semantics RFC: <https://github.com/vllm-project/vllm/issues/42259>
15. vLLM concurrency/prefix-cache report: <https://github.com/vllm-project/vllm/issues/37076>
16. llama.cpp backend operator tests: <https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp>
17. llama.cpp whole-model gap report: <https://github.com/ggml-org/llama.cpp/issues/17438>
18. llama.cpp intermediate-comparison discussion: <https://github.com/ggml-org/llama.cpp/discussions/10253>
19. llama.cpp numerical-threshold discussion: <https://github.com/ggml-org/llama.cpp/issues/11972>
20. PyTorch numerical accuracy notes: <https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html>
21. TorchAO quantization tests: <https://github.com/pytorch/ao/blob/main/test/quantization/test_quant_api.py>
