# Gate A course correction: execution surface over provenance depth

- **Status:** ACCEPTED for execution on 2026-08-24 under the owner's delegated architect
  authority. This accepts the sequencing correction and WI-1 through WI-3; it does not authorize
  external disclosure without the separate channel and current-upstream checks in P2/WI-4.
- **Disposition:** **NARROW**, with an embedded **PAUSE** on the W1.1b successor chain.
  Per `plan.md` §7 and the governing plan §4.5, this record preserves the thesis and removes
  low-value surface area from the current gate. It is not a PIVOT: no engine, oracle, profile, or
  implementation approach changes. It is not a STOP: no evidence says the project is not worth
  further investment.
- **Task:** Gate A sequencing correction
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 11. The governing plan remains normative. This record
  proposes no change to any mathematical semantic, Gate A criterion, comparison policy,
  security isolation claim, or phase boundary.
- **Decision owner:** InferSpec architect (delegated authority exercised 2026-08-24)
- **Date:** 2026-08-23
- **Audit:** Adversarially audited 2026-08-23. Every quantitative claim in §2 was independently
  re-derived from the repository at `38fde59` and reproduced exactly. Findings are incorporated.

---

## 1. Summary

Four weeks of W1.1b work (2026-07-26 to 2026-08-23, 21 commits) touched `crates/provenance`,
`crates/closure`, `crates/schema`, `crates/fixture`, `tools/`, `decisions/`, and `plan.md`. It
touched **no line** of `crates/reference`, `crates/normalize`, `crates/oracles`, `crates/gen`, or
`crates/reduce`. It produced high-quality, correct, well-reviewed work. It moved zero Gate A
items.

Gate A has seven open items. None of the seven can be executed today, because the execution
surface they require does not exist: there is no campaign driver, `crates/reduce` is empty,
`crates/gen` has no path into the fixture bundle, and `corpus/` and `campaigns/` are empty
directories.

This record proposes: pause the W1.1b successor chain at its current green state, build the
minimum execution surface, and run the one external validation that tests the only verified asset
the project has.

It proposes no weakening of any oracle, tolerance, invariant, or acceptance criterion.

---

## 2. Repository state (measured 2026-08-23 at `38fde59`)

### 2.1 Quality gates: all green

| Gate | Result |
|---|---|
| `cargo fmt --all --check` | clean |
| `cargo clippy --locked --workspace --all-targets --all-features -- -D warnings` | clean |
| `cargo test --workspace --all-features --locked` | 186 passed, 1 ignored, 41 suites |
| `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked` | clean |
| `cargo deny --locked check` | advisories, bans, licenses, sources ok |
| `python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'` | 34 passed |
| `python3 -m unittest discover -s tools -p 'test_w1_*.py'` | 54 passed |
| `python3 -m unittest discover -s validators/v0 -p 'test_*.py'` | 11 passed |

Engineering discipline is not the problem. `unsafe_code = "forbid"`, workspace-wide pedantic
clippy, `todo` and `unimplemented` denied at lint level, zero TODO markers in tree.

### 2.2 Effort allocation

Counting method for the W1.1b span: case-insensitive `w1.1b` match on the commit subject between
2026-07-26 and 2026-08-23 yields **21** commits. A strict `W1.1b:` subject-prefix match yields
**20**; the difference is `f99c5e8`, the Revision 11 plan record. Both counts support the same
conclusion.

Provenance and build-integrity subsystem:

| Component | Lines |
|---|---|
| `crates/provenance` | 4,057 |
| `crates/closure` | 1,433 |
| `crates/schema/src/execution_provenance.rs` | 901 |
| `tools/w1_1b_controlled_build.py` (+ tests) | 2,172 |
| `tools/w1_1a_rust_isa_evidence.py` (+ tests) | 1,343 |
| **Total** | **9,906** |

Scientific core:

| Component | Lines |
|---|---|
| `crates/reference` | 2,245 |
| `crates/normalize` | 2,229 |
| `crates/oracles` | 1,137 |
| `crates/gen` | 648 |
| `crates/reduce` | **1** |
| **Total** | **6,260** |

**This is not a governing-plan §4.2 violation, and this record does not claim it is.** The
70/20/10 rule partitions effort into current-gate, reliability/DX, and exploration. W1.1b is
inside Gate A's blocking-decision chain (`plan.md` §3), so essentially all measured effort went to
the current gate and is compliant with §4.2 as written.

The problem is **intra-gate misallocation across Gate A's seven open items**, which §4.2 does not
govern and therefore cannot catch. That is the actual diagnosis, developed in §4.

### 2.3 Execution surface: absent

- `crates/cli/src/main.rs` is five lines printing `"InferSpec proof phase: no conformance claims
  are available yet"`. No campaign entry point exists.
- `crates/reduce/src/lib.rs` is a single doc comment. Gate A items 8 and 9 have zero
  implementation.
- **`crates/gen` has no path into `crates/fixture`.** It contains zero references to
  `FixtureStore`, `FixtureSources`, `publish`, or `safetensors`. It produces `ModelSpec`,
  `ScenarioSpec`, and raw little-endian f32 weight bytes, and stops. See §2.5.
- `corpus/` and `campaigns/` contain no files.
- `spec/invariants/` and `spec/schemas/` contain only `.gitkeep`. The versioned specification
  boundary is one 173-byte file, `spec/profiles/v0-comparison-policy.json`, whose `near_tie` and
  `numeric` policies are both `unavailable`.
- `decisions/prior-art-numerics-tooling.md` (workstream R1) was never written.

### 2.4 Gate A status

Open: **1, 2, 4, 5, 6, 8, 9.** Satisfied by focused evidence: **3, 7.**

| Item | Blocker | Distance |
|---|---|---|
| 1 | Campaign driver **and** the generator-to-bundle bridge (§2.5) | 2 to 4 days |
| 2 | Campaign driver, plus the llama.cpp `PAUSE` (external, W3.1) | blocked on W3.1 |
| 4 | Campaign driver, plus W3.0 pair identification | ~1 week after driver |
| 5 | Campaign driver plus five semantic operators and ground truth. Later audit confirmed the existing `FaultKind` paths were only provisionally named source-weight perturbations; see `w2-fault-ground-truth.md`. | open after first semantic operator |
| 6 | Campaign driver plus W2.1 localization metrics (not started) | ~2 weeks after driver |
| 8 | `crates/reduce` is empty; W4.0 target decision not made | largest remaining |
| 9 | W1.2 replay mechanics; depends on item 8 | after 8 |

**Items 8 and 9 are the true critical path and have received no implementation effort.** This
matters for §5: item 9 is the only Gate A item the provenance chain gates, and it is blocked
behind item 8 regardless of admission state.

### 2.5 The generator-to-bundle gap

`plan.md` §6 requires **corpus identity** as item-1 evidence, which implies published
content-addressed bundles rather than in-memory structural validation alone. Publication requires
`FixtureSources::new`, which takes:

- a model safetensors path,
- a `config.json` path,
- a `tokenizer.json` path,
- canonical scenario bytes,
- a source-weights path,
- canonical provenance bytes.

`crates/gen` emits none of these. Two mitigating facts, both verified:

1. `validate_control_documents` (`crates/fixture/src/lib.rs:458`) treats the safetensors file as
   an **opaque blob**. It parses only the canonical scenario and provenance documents, and
   requires `config.json` and `tokenizer.json` to be ordinary valid JSON. Publication therefore
   does not strictly require a safetensors serializer.
2. `crates/reference` already depends on `safetensors 0.8.0` and owns a `SourceWeights` type, so
   emitting real safetensors is available and is the honest option.

The `ExecutionProvenance` document must also be constructed per fixture. Its shape has eight
required fields (`crates/fixture/tests/bundle.rs:40-56`), several of which are legitimately
`unavailable` / `not_audited` for a generation-only campaign.

This gap is why §2.4 estimates 2 to 4 days for item 1 rather than one day.

---

## 3. External evidence

A three-agent research pass was run on 2026-08-23 against live web sources.

**Verification status is load-bearing.** Every citation in §3.1 and §3.2 was reported by a
research agent and has **not** been independently verified against the primary source. Per the
project's standing rule that a negative finding from one search pass is not a fact, the same
applies to positive findings. **No citation below may be used in external outreach, a publication,
or a disclosure until it is fetched and confirmed directly.** They are leads, not evidence.

### 3.1 Leads that support the premise

1. **vLLM engineering blog (reported 2026-07-16, "Keeping vLLM Production Quality")** reportedly
   states that nightly accuracy evaluation across 58+ runner queues and 1000+ architectures uses
   absolute accuracy thresholds per model and hardware pair, with no differential comparison
   against a reference implementation, and that "accuracy issues are quiet: the model returns a
   valid response, but the answer is wrong."
2. **arXiv:2605.19537, "The Silent Hyperparameter" (reported May 2026)** reportedly measures up
   to 16 percentage points of benchmark movement attributable to inference backend choice alone,
   with weights, prompts, decoding parameters, and hardware held constant, across a survey
   reporting that inference-stack configuration is rarely specified in ~35,000 ML papers.
3. **No standards body has a behavioral conformance specification for inference numerics.**
   IEEE P3109 and OCP Microscaling standardize number formats, not operator or sampling behavior.
4. **The funded evaluation and observability companies operate at a different layer** (Braintrust,
   Galileo, Arize, Patronus). No funded competitor doing engine-level numerical conformance was
   located. Absence of search results is not confirmed absence.
5. **arXiv:2506.09713 (TOSEM 2026), "A First Look at Bugs in LLM Inference Engines"** reportedly
   catalogues 929 real bugs across llama.cpp, vLLM, DeepSpeed, MLC-LLM and TensorRT-LLM. It is a
   mining and taxonomy study, not a tool, and reportedly omits Candle and SGLang.

### 3.2 Leads that threaten the framing

1. **llama.cpp already maintains `test-backend-ops`**, an in-tree cross-backend operator
   correctness harness that contributors modifying ggml operators are required to extend. Scope
   qualification: operator-level, tolerance-based, confined to backends within ggml. It does not
   do cross-engine comparison, whole-model differential testing, or reduction. The conclusion is
   not "the problem is solved" but **"maintainers build the narrow thing they need in-tree and do
   not adopt external frameworks."**
2. **Parts of the thesis were independently published in 2026.** arXiv:2604.19790 "PrecisionDiff"
   (reported April 2026) reportedly performs automated differential testing across bf16, fp16,
   int16 and int8. Overlap is partial: cross-precision rather than cross-engine, and reportedly
   without reduction or build provenance.
3. **The field's 2025-2026 investment went to nondeterminism-under-load, not conformance**,
   driven by reinforcement-learning rollout reproducibility, which has an urgent commercial buyer.
4. **vLLM issue #22191**, a user report of cross-version output divergence at fixed seed, was
   reportedly closed as "not planned" without maintainer engagement.
5. **Byte-level compiler and ISA proof is required by no established process.** POPL 2026 and the
   SOSP/OSDI artifact-evaluation consortium reportedly accept a container image or VM, and handle
   hardware-sensitive claims by reusing the same physical machine.
6. **Regulatory pull is real but not yet operational.** EU AI Act GPAI transparency obligations
   reportedly took effect 2026-08-02; Annex III high-risk obligations were reportedly deferred to
   2027-12-02. US banking guidance SR 26-2 (reported April 2026) reportedly excludes generative AI
   from formal scope.

### 3.3 Synthesis

**The argument for P1 is internal and does not depend on any §3 citation.**

Item 9 is the only Gate A item the provenance chain gates. Item 9 is blocked behind item 8
(`plan.md` §W4.3, and §2.4 above). Item 8 has zero implementation. Therefore further closure-side
or admission-side work cannot advance any Gate A item until item 8 exists, regardless of what any
external source says. Pausing it costs nothing that is currently reachable.

The §3 leads corroborate but do not establish this. Read as corroboration only:

Lead 3.1.2, if confirmed, would justify recording **configuration** provenance: engine identity,
version, build flags, target features, batch and micro-batch shape, thread count and affinity,
dispatch path, seed. That work is high value and is substantially already built in
`crates/schema/src/execution_provenance.rs` and `tools/w1_1a_rust_isa_evidence.py`.

Lead 3.2.5, if confirmed, would indicate that byte-level dyld shared-cache component identity
exceeds the bar any established reproducibility process applies. Nothing located in the research
pass indicates that untrustworthy reproducers are what blocks maintainers; the reported blocker is
not noticing drift at all.

The compact statement, which stands on §2.3 and §2.4 alone: **the project has built
chain-of-custody for reproducers it cannot yet produce.**

One critique from the research pass is **rejected**: the suggestion to replace the provenance
crate with in-toto attestations signed via Sigstore or cosign misreads the requirement. InferSpec
needs local, self-contained verification at replay time, not third-party distributable trust
anchored in a transparency log. The adjacent critique, that the controlled-build launchers overlap
`repro-env` and Nix build sandboxing, is **not** rejected and is recorded as an open question in
§10.

---

## 4. Diagnosis

1. **Sequencing inversion.** The provenance chain is a prerequisite for item 9 alone. It has
   consumed the effort budget of the whole gate. This is intra-gate misallocation, which §4.2 of
   the governing plan does not partition and therefore cannot detect.
2. **Successor cascade without an exit condition.** W1.1b produced four accepted successor
   decision records, and trusted admission remains fail-closed. Each successor was individually
   correct and locally well-scoped. The cascade has no termination criterion, so local correctness
   at each step did not produce aggregate progress. **This is the direct consequence of item 3:**
   R1 is the plan's designed circuit-breaker for exactly this failure mode, and it was bypassed,
   which is precisely how "individually correct" and "no aggregate progress" were able to coexist
   for four weeks without any gate catching it.
3. **R1 was skipped.** Only one file in the repository mentions SLSA, in-toto, Sigstore, Nix, or
   reproducible-builds, and it is the newest decision record
   (`w1-1b-shared-cache-identity.md`, 2026-08-23). The prior-art survey that would have bounded
   the provenance investment arrived, partially, after the investment was made.
4. **The one verified asset is unshipped.** The llama.cpp b10107 UBSan finding is real, reproduced,
   and recorded in `decisions/llama-cpp-b10107-ubsan-retest.md`. It has not been disclosed
   upstream. It is the only externally legible output the project has.

---

## 5. Proposal

### P1. Pause the W1.1b successor chain at its current state

Freeze `crates/provenance`, `crates/closure`, and `tools/w1_1b_controlled_build.py` at `38fde59`.

The previous status notes named **three** next steps. Their disposition under this proposal:

| Previous next step | Disposition |
|---|---|
| 1. Shared-cache component identity successor | **Already complete** at `38fde59`. `admission.rs` accepts `ClosureStatus::CacheResident`. Keep as-is. |
| 2. Candle native-component proof design (`NativeToolchain` / `NativeIsa`) | **PAUSED.** Do not begin. |
| 3. W1.2 replay mechanics (verified-private-copy launch binding, typed no-verdicts, canonical JSON output) | **PAUSED**, and explicitly named as paused. W1.2 is not closure work; it is a separate `plan.md` workstream. It is neither authorized nor silently in-scope under this record. It becomes reachable only after item 8 exists. |

Trusted admission stays fail-closed on macOS. That is honest, already documented, and blocks no
Gate A item other than 9, which is blocked behind item 8 regardless.

**Pausing is verified free.** `plan.md` Revision 11 describes `38fde59` as completing both real
profiles "as complete sets," not a mid-flight state, and no code downstream of
`crates/provenance` or `crates/closure` depends on further successors. WI-1 in particular does
not.

**This is a pause, not a reversal, and not a judgement on the quality of the work.**

### P2. Disclose the llama.cpp UBSan finding

This is the demand test. Estimated **2 to 3 days of preparation and sending.** Response time is
not estimated and is not under the project's control; the record stays open until a response or a
stated silence interval elapses.

Prepare and send an upstream report of the b10107 graph-size undefined behaviour at
`ggml/src/ggml.c:7305` (non-zero offset applied to null pointer, exit 134 under unsuppressed
halt-on-first-error UBSan).

Constraints, following from `decisions/` and the project's disclosure rules:

- **Choose the channel before writing.** This is memory-unsafety-adjacent undefined behaviour
  reachable at runtime. Check whether the upstream project publishes a `SECURITY.md` or a private
  vulnerability-reporting channel, and use it if the defect qualifies. A public issue is the
  default only if no such channel applies.
- **Re-verify at current upstream HEAD**, not at b10107 only, before sending.
- **If it does not reproduce at current HEAD, that is the recorded P2 result**, not a reason to
  drop P2. Under the project's run-validity policy, a non-reproduction from a valid execution is a
  result and must be preserved and explained. A build failure or harness error is not; repair and
  rerun.
- **Check whether it is already reported.** One negative search pass is not a fact.
- **Offer the fix through the project's own machinery.**
  `adapters/llama-cpp/patches/ggml-graph-size-defined-arithmetic.patch` already exists. If a test
  is warranted, extend `test-backend-ops` rather than proposing an external framework.
- **Do not pitch InferSpec.** The report is the artifact. Framework advocacy in a first bug report
  is the fastest way to be ignored.
- Asynchronous only.

**Success criterion is not a merge.** It is a measured maintainer response: engagement, silence,
or rejection. All three are results.

### P3. Build the campaign driver and close Gate A item 1

Estimated **2 to 4 days**, including the generator-to-bundle bridge in §2.5. See WI-1 and WI-2.

This remains the highest ratio of Gate A progress to effort available in the project.

### P4. Write the R1 prior-art record

Estimated **1 to 2 days**, not an afternoon: WI-3's own acceptance bar requires fetching and
confirming roughly 15 to 19 primary sources.

### P5. Correct the external framing

Do not position InferSpec as a conformance authority. A proof-phase project with zero conformance
claims cannot be one, and conformance to a specification the project itself authored is circular.

The defensible claim: **cross-engine differential testing with path-preserving reduction and
replayable reproducers, complementary to the determinism work rather than competing with it,
covering Candle and llama.cpp.**

This changes documentation and outreach language only. It changes no code and no acceptance
criterion. Whether it requires a governing-plan amendment is an open question (§10).

---

## 6. Governing-plan conflicts

Consolidated per the convention in `gate-a-scope-premise-audit.md` and `f10-scientific-controls.md`.

### 6.1 Sequencing: WI-1 versus `plan.md` §5

**Apparent conflict.** §5's critical path places W2.4/W2.5, which deliver item 1, downstream of
W1.2, W2.1, and W2.2. Building the driver now reorders that diagram.

**Why it is not a violation.**

1. Item 1's acceptance evidence (`plan.md` §6: corpus identity, exact generator and RNG versions
   and seeds, 1,000 attempted, 1,000 structurally valid) has no substantive dependency on replay,
   verdict, or fault machinery.
2. §5's explicit prohibitions are narrower than the diagram: no verdict work before W1.P, no W3
   campaign that hides the llama.cpp pause, no W4 reduction before stable replay and ground truth.
   WI-1 violates none of them, because it emits no verdict and no comparison.
3. **Direct precedent exists on record.** `plan.md` Revision 9 (2026-08-21) already accepted the
   W2.4 capped-generator groundwork "as exploration committed ahead of W2.1/W2.2," on the explicit
   grounds that "it makes no Gate A claim and changes no normative semantics." WI-1 invokes the
   same grounds for the same workstream.

**Verdict: not a sequencing violation.** It is the same accepted move as Revision 9, one step
further.

### 6.2 Accepted risk: WI-1's schema surface

Revision 9 also recorded the cost of that move: "When W2.2 lands, the schema owns fault-operator
identity types and the generator consumes them — generators produce, schemas name."

The same applies here. WI-1 adds a campaign-summary type ahead of W2.3's policy-bound campaign
result types, which `plan.md` sequences downstream of W1.P. **That type will likely need revision
when W2.3 lands.** This is named, bounded, and accepted, not overlooked. Mitigation: WI-1 keeps
the summary type minimal and strictly descriptive, so that W2.3 extends rather than replaces it.
Naming this risk explicitly is what §4 item 2 says the W1.1b cascade failed to do.

### 6.3 Invariants

All ten invariants in `plan.md` §2 stand unchanged:

- `StableRepeatability` keeps no public constructor and remains required by `Comparator::prepare`.
- F-10 ordering stays strict; `PolicyUnavailable(NearTie)` continues to be returned where
  applicable until the W1.P successor is accepted.
- Canonical JSON stays primary. One bundle format. `crates/fixture` is extended, never bypassed.
- Trusted proof scope, stock/instrumented identity separation, and the no-committed-artifacts rule
  are untouched.
- Generator RNG stays pinned to `rand_chacha::ChaCha8Rng`.
- No Phase B work enters Gate A.

WI-1 adds no verdict surface, no replay surface, and no tolerance.

### 6.4 Stop and pivot rules

No `plan.md` §7 stop condition is triggered by this record, and this record proposes triggering
none. The disposition is NARROW (§ header).

---

## 7. Work items

### WI-1. Generator-to-bundle bridge and campaign driver

**Status:** COMPLETE at `f6e1046` on 2026-08-24. The bridge emits real safetensors and honest
generation-only provenance; the bounded CLI emits a strict-canonical descriptive summary.

**Delivers:** the execution surface Gate A items 1, 4, 5 and 6 all require.

Two parts.

**Part A: the bridge.** A path from `inferspec_gen::GeneratedFixture` to
`inferspec_fixture::FixtureSources`. It must emit, per fixture:

1. a model artifact at a safetensors path (real safetensors preferred; `crates/reference` already
   depends on `safetensors 0.8.0`),
2. a `config.json` containing ordinary valid JSON describing the `ModelSpec`,
3. a `tokenizer.json` containing ordinary valid JSON,
4. canonical scenario bytes from the `ScenarioSpec` via `inferspec_schema::canonical_json::to_vec`,
5. the source weights file from `GeneratedFixture::weights()`,
6. a canonical `ExecutionProvenance` document. Fields not established by a generation-only
   campaign must be `unavailable` with an honest reason, never fabricated as `recorded`.

**Part B: the driver.** A subcommand in `crates/cli` that generates N fixtures, validates each,
publishes each via `FixtureStore::publish`, and emits a canonical-JSON campaign summary.

Requirements:

1. Fixture count, RNG base seed, and store root are explicit arguments. No defaults that could
   silently change a denominator.
2. Output is canonical JSON produced through `crates/schema`. Human-readable output is derived,
   never primary.
3. The summary records: generator version, RNG algorithm string, base seed, per-fixture seed
   derivation, attempted count, structurally-valid count, published corpus identity, and every
   failure **typed rather than counted**.
4. No generated fixture, weight, scenario, or campaign artifact is committed. The store root is
   outside the repository.
5. It emits **no verdict, no comparison, and no conformance claim.** Generation, validation, and
   publication only. Anything touching comparison policy is out of scope and blocked behind W1.P.
6. The existing proof-phase notice remains the behaviour of the bare command with no subcommand.
7. The campaign-summary type stays minimal and strictly descriptive, per §6.2.

**Acceptance:** `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --workspace`,
`cargo doc -D warnings`, and `cargo deny` all pass. A focused test asserts that the same seed and
count produce byte-identical canonical summaries across two runs.

### WI-2. Gate A item 1 evidence run

**Status:** COMPLETE on 2026-08-24. The exact 1,000/1,000 result and corpus identity are retained
in [`gate-a-item-1-evidence.md`](gate-a-item-1-evidence.md).

**Delivers:** Gate A item 1.

Run WI-1 with N = 1000 against a pinned seed. Record, per `plan.md` §6: corpus identity, exact
generator and RNG version strings, the seed, 1,000 attempted, and the structurally-valid count.

If the valid count is not 1,000, that is a **result**, not a harness failure. Preserve and explain
it; do not rerun until the number is clean. If the run dies from disk exhaustion, a permission
denial, or a tool crash, that is a harness failure: repair it and rerun the full campaign.

**Acceptance:** the evidence record is committed to `decisions/`. The artifacts are not.

### WI-3. R1 prior-art record

**Status:** COMPLETE on 2026-08-24 in `prior-art-numerics-tooling.md`.

**Delivers:** `decisions/prior-art-numerics-tooling.md`, workstream R1.

Per `plan.md` §R1, extended with the §3 leads: `test-backend-ops`, the TOSEM 2026 bug taxonomy,
PrecisionDiff, The Silent Hyperparameter, batch-invariant kernel work, and on the build side SLSA,
in-toto, `repro-env`, and Nix sandboxing.

Every citation must be fetched and confirmed against its primary source before being written down
as fact. A lead that cannot be confirmed is recorded as unconfirmed, not dropped and not asserted.

**Acceptance:** the record states, for each entry, what it covers, what it does not cover, and
which idea InferSpec deliberately deferred because of it. It makes no product-value claim.

### WI-4. Upstream disclosure package

**Delivers:** P2.

Not a code change to this repository. The deliverable is the sent report plus a record in
`decisions/` of the channel chosen and why, what was sent, when, to whom, and what response was
received, including silence after a stated interval.

---

## 8. Nonclaims

- This is not a claim that the provenance work was wrong, low quality, or wasted. It is a claim
  about sequencing and remaining budget.
- This is not a claim that governing-plan §4.2 was violated. §2.2 explicitly disclaims that.
- This is not a Gate A acceptance and satisfies no criterion by itself.
- This is not a product-value claim. Product value remains `UNVALIDATED`.
- The §3 citations are unverified leads, not evidence, until fetched from primary sources.
- P2 makes no prediction about maintainer response.

---

## 9. Revisit triggers

- A maintainer response to P2 requesting a broader testing capability. That would be direct
  evidence for the conformance framing and would justify reprioritising toward it.
- Confirmation that any §3 lead is materially wrong. Note that §3.3's conclusion is derived
  internally and does **not** fall if a citation fails; only the corroboration weakens.
- Gate A item 8 proving unreachable with seeded faults under the current phase order, which
  `plan.md` §W4.0 already names as a stop condition.
- An external party publishing the cross-engine differential-testing-with-reduction result before
  InferSpec does.
- W2.3 landing and requiring more than an extension of WI-1's summary type (§6.2).

---

## 10. Open questions for the architect

1. **Item 8 target.** W4.0 requires selecting a seeded-fault reduction target whose failure
   survives the stock observation path. This is the largest unstarted piece of Gate A and has no
   decision record. Should W4.0 be pulled forward ahead of W2.5?
2. **Controlled-build launcher overlap.** The research pass argues `tools/w1_1b_controlled_build.py`
   substantially overlaps `repro-env` and Nix build sandboxing, while the `RUSTC_WRAPPER`
   ambient-override rejection in `tools/w1_1a_rust_isa_evidence.py` has no off-the-shelf
   equivalent. Worth evaluating a migration after Gate A, or is the macOS sandboxing gap
   disqualifying?
3. **Successor termination criterion.** What condition ends a successor chain? Without one, §4.2
   is unenforceable in practice against intra-gate misallocation, as §4 items 1 and 2 show.
4. **Does the P5 framing correction require a governing-plan amendment**, or is it a presentation
   change only?
5. **Safetensors fidelity in WI-1.** Is an opaque placeholder model artifact acceptable for a
   generation-only corpus, given `crates/fixture` never parses it, or must WI-1 emit real
   safetensors from the outset?

---

## Owner and date

Owner: InferSpec architect

Date: 2026-08-23
