# InferSpec execution plan — Gate A completion

- **Status:** Revision 17 accepted for execution. The execution-surface course correction is
  active, WI-1/WI-2, W2.1, and R1 are complete, and Gate A item 1 is satisfied by a single
  predeclared 1,000/1,000 structural-validity campaign. W2.2 is complete with canonical
  replay-derived ground truth for all five mathematical reference fault operators and a bounded
  aggregate campaign/corpus manifest plus a bounded read-only verifier. W2.4's generator can now
  consume retained or reducer-mutated choice sequences with typed exact-consumption failures.
  Items 3 and 7 retain their focused evidence.
  Items 2, 4, 5, 6, 8, and 9 remain open. This status authorizes no product claim or trusted replay.
- **Approval date:** 2026-08-24
- **Evidence snapshot:** 2026-08-24
- **Revision:** 17 — latest execution plan. See §10.
- **Owner:** InferSpec architect
- **Governing source:** [`inferspec_final_flexible_plan.md`](inferspec_final_flexible_plan.md).
  That document remains normative. If this plan conflicts with it, the governing plan wins.
- **Required evidence records:**
  [`decisions/gate-a-scope-premise-audit.md`](decisions/gate-a-scope-premise-audit.md),
  [`decisions/gate-a-scope-premise-audit-addendum.md`](decisions/gate-a-scope-premise-audit-addendum.md),
  [`decisions/llama-cpp-b10107-ubsan-retest.md`](decisions/llama-cpp-b10107-ubsan-retest.md),
  [`decisions/f08-runner-containment.md`](decisions/f08-runner-containment.md),
  [`decisions/f08-trusted-replay-scope.md`](decisions/f08-trusted-replay-scope.md),
  [`decisions/candle-stock-spike-aarch64-fp16-amendment.md`](decisions/candle-stock-spike-aarch64-fp16-amendment.md),
  [`decisions/w1-1b-verified-execution-provenance.md`](decisions/w1-1b-verified-execution-provenance.md),
  [`decisions/gate-a-course-correction.md`](decisions/gate-a-course-correction.md),
  [`decisions/gate-a-item-1-evidence.md`](decisions/gate-a-item-1-evidence.md),
  [`decisions/prior-art-numerics-tooling.md`](decisions/prior-art-numerics-tooling.md),
  [`decisions/w2-fault-ground-truth.md`](decisions/w2-fault-ground-truth.md),
  [`decisions/w2-generation-ground-truth-binding.md`](decisions/w2-generation-ground-truth-binding.md),
  and
  [`decisions/f10-scientific-controls.md`](decisions/f10-scientific-controls.md).
- **Corrected remaining scope:** complete Gate A items **2, 4, 5, 6, 8, and 9**. Preserve items
  **1, 3, and 7** with regression evidence. Item 8 is part of Gate A and must precede item 9.

This revision records the accepted execution-surface course correction and exact Gate A item 1
evidence. It changes no mathematical semantics, Gate A criterion, accepted comparison policy,
security isolation claim, or phase ordering. Where new semantics are required, it schedules an
explicit architect-reviewed successor decision before production code.

---

## 1. Evidence baseline and design conclusions

### 1.1 Gate A baseline

The blocking audit replaced Revision 4's scope premise with evidence:

| Gate A item | Current status | Consequence for this plan |
|---|---|---|
| 1. 1,000 generated fixtures are structurally valid | **Satisfied by exact campaign evidence** | Preserve `decisions/gate-a-item-1-evidence.md` and the deterministic campaign tests |
| 2. At least 99% load on all initial adapters, or every failure is typed and explained | **Open** | W3 must run a per-adapter campaign; the paused llama.cpp path is blocking |
| 3. Reference and independent validator agree | **Satisfied by focused evidence** | Preserve the three-test F-06 result as a regression gate |
| 4. Two clean reference adapters produce zero unresolved divergences | **Open** | W3 must first identify the exact pair, then run and report the campaign |
| 5. Five named seeded-fault classes are detected | **Open** | W2 owes execution evidence and per-class detection rates |
| 6. Earliest observable divergence is correct for seeded faults | **Open** | W1 supplies the mechanism; W2 supplies ground-truth campaigns |
| 7. Repeatability precedes differential judgment | **Satisfied by control evidence** | Preserve the opaque `StableRepeatability` boundary and focused tests |
| 8. Reducer produces a smaller still-failing path-preserving stock-build reproducer | **Open** | W4 is now in scope |
| 9. A clean checkout replays that reproducer with one command | **Open** | W4 can claim it only after item 8 exists |

Gate A is incomplete. No workstream may convert a mechanism into an acceptance claim without the
campaign or artifact named by the governing criterion.

### 1.2 W0 result

W0 is complete. Stock llama.cpp b10107 at `c0bc8591` still executes the known graph-size undefined
behavior under unsuppressed, halt-on-first-error UBSan. The result is recorded in
`decisions/llama-cpp-b10107-ubsan-retest.md`.

Consequences:

- the llama.cpp stock path remains `PAUSE`;
- recency is not evidence of sanitizer closure;
- no suppression, silent re-pin, or patched-as-stock identity is allowed;
- the old W4 historical demonstration cannot proceed and, independently, belongs to Phase B.

### 1.3 Research conclusions carried forward from the earlier planning review

The 2026-07-25 planning review and its adversarial audits produced useful constraints that survive
the scope correction:

1. **Exact-match boundary.** Token exactness is a legitimate verdict only when two runs share a
   compute path. Across genuinely different implementations, a reviewed tolerance policy is the
   honest regime. TorchAO's `kernel_preference` tests use the same split: exact equality within one
   pinned implementation, SQNR across different kernels.
2. **Checkpoint precedent, with a corrected maintenance claim.** An earlier revision described
   TorchAO's historical `test/integration/test_load_and_run_checkpoint.py` as a maintained
   bit-exact cross-release harness. The Revision 13 primary-source audit could not find that path
   or an equivalent cross-release corpus in the current test tree. The nearest verified current
   precedent is an exact same-checkout safetensors/state-dict round trip. Preserve the useful
   exact-round-trip design lesson, but do not assert maintained cross-release coverage without a
   pinned historical source and an explicit multi-release run.
3. **Pin a small verified context.** Batch/ubatch shape, thread count and affinity, build ISA,
   runtime dispatch, FMA policy, attention path, seed, compiler, and backend options are
   load-bearing. Record only descriptive fields separately; fail closed on unverifiable required
   pins.
4. **Reuse the fixture bundle.** `crates/fixture` already owns the canonical content-addressed
   bundle. Replay and reduction extend it; they do not create parallel formats.
5. **Cap generation.** Gate A needs deterministic validity-by-construction generation and the five
   named fault classes, not a research fuzzer.
6. **Reduction needs a stable predicate.** Validity, failure identity, uninstrumented/stock
   confirmation, and dispatch class must survive each accepted shrink.

External maintainer comments and public incidents motivated the investigation but are not Gate A
evidence or DV-01 product validation.

---

## 2. Invariants no workstream may weaken

1. **Repeatability remains unforgeable.** `StableRepeatability` keeps no public constructor and
   remains required by `Comparator::prepare`. Do not add a bypass, feature flag, or test-only type
   to production.
2. **F-10 ordering is strict:** same-engine repeatability, exact-tie classification, reviewed
   near-tie policy, reviewed numerical policy. The first failure or unavailable stage is terminal.
3. **The exact-match boundary constrains the F-10 successor; it does not override current F-10.**
   Until the successor is accepted, production must continue returning
   `PolicyUnavailable(NearTie)` where applicable.
4. **Canonical JSON is primary.** Replay results, divergence reports, campaign summaries, and
   reducer evidence use `crates/schema`; human-readable views are derived.
5. **One bundle format.** Extend `crates/fixture` and its existing manifest, safetensors,
   provenance, scenario, and BLAKE3 identity model.
6. **Trusted proof scope only.** Until a stronger sandbox is separately accepted, run only reviewed,
   locally built adapters and InferSpec-generated, digest-verified artifacts. Never inherit
   credentials or ambient adapter environments.
7. **Stock and instrumented identities remain distinct.** Instrumentation may localize; an
   instrumented-only failure cannot satisfy item 8.
8. **No generated fixture, run output, engine output, model artifact, or reducer result is committed.**
   Commit schemas, code, commands, and evidence records; store campaign artifacts outside Git by
   content identity.
9. **Generator RNG is portable and pinned exactly.** Use `rand_chacha` or `rand_pcg`; never
   `StdRng`, `SmallRng`, or `usize` sampling.
10. **No Phase B work before Gate A review.** Historical llama.cpp reproductions are Phase B
    candidates, not Gate A demonstrations.

---

## 3. Blocking decisions

Revision 8 accepts a typed provenance and local build-attestation boundary without mistaking the
immutable fixture's canonical provenance file for authority to run a future local executable.

### W1.0 — F-08 trusted replay scope (S, decision only; complete)

Write a successor or scoped companion record before replay code:

- Gate A replay is restricted to reviewed source identities, locally built adapter executables,
  and InferSpec-generated digest-verified fixture bundles.
- A clean checkout may build and run those trusted identities through the existing runner.
- Arbitrary downloaded executables, arbitrary external model artifacts, shells, ambient `PATH`,
  credentials, and parent environments remain excluded.
- Portable capsule export is data export, not authorization to execute an untrusted engine.

The recommended disposition is this narrow trusted scope, not a rushed general-purpose sandbox.
If Gate A truly requires arbitrary third-party executables or artifacts, stop and write the
stronger-sandbox decision anticipated by F-08. The accepted scoped companion is
`decisions/f08-trusted-replay-scope.md`.

### W1.1a — Candle AArch64 FP16 build amendment (accepted)

The accepted scoped amendment
[`candle-stock-spike-aarch64-fp16-amendment.md`](decisions/candle-stock-spike-aarch64-fp16-amendment.md)
qualifies only the prior Candle “no target flags” and Revision 6 universal no-`target-feature`
statements. It authorizes a launcher-owned `+fp16` only for the fixed, explicit-target, locked
Candle request when both host and target are `aarch64-apple-darwin`, the exact checked-in Candle
lockfile bytes match, and the local Apple FP16 capability probe is positive. Root and every other
context remain exactly generic and feature-free. W1.1b is separately governed by the accepted
companion below.

### W1.1b — verified execution provenance (accepted, W1.1b only)

The accepted scoped companion
[`w1-1b-verified-execution-provenance.md`](decisions/w1-1b-verified-execution-provenance.md)
authorizes only the strict execution-requirements schema, existing-fixture provenance access,
source-controlled reviewed-profile registry, canonical local build-attestation types, and focused
build/contract evidence. It resolves the immutable-fixture boundary: fixture provenance contains
predeclared requirements and a bounded profile identifier; machine-local executable/native/loader
closure attestation remains outside the fixture and capsule.

Every required pin is recorded, pin-specifically not applicable, or unavailable; unavailable never
matches unavailable and is a typed no-verdict. Current affinity is the required recorded policy
`not_pinned`, never a fixed-core claim. FMA/fast-math and any unverifiable closure component remain required
unavailable, preventing real trusted admission until a later auditable proof. The only initial
candidates are the real reference adapter and local Apple AArch64 Candle; llama.cpp remains
unsupported while `PAUSE` persists.

W1.1b must not alter `Runner`, `AdapterProgram`, or `RunFailure`; it must not add a replay CLI,
capsule transport, pre-spawn launcher, user-supplied executable selection, comparison verdict, tolerance,
or W1.2 claim. W1.2 alone may later implement no-follow verified-private-copy launch binding.

### W1.P — F-10 comparison-policy successor (S-M, evidence then decision)

Revision 4's W2.2-W2.3 threshold/verdict proposal is absorbed here. In Revision 5, production
verdict work in W1.3, W2.3, and W2.5 is blocked until this completes.

1. Collect a preregistered, non-verdict calibration set from normalized observations:
   same-engine repetitions, same-compute-path build/control comparisons, exact ties, constructed
   near ties, and clean cross-implementation controls. Current production behavior remains
   terminal while this evidence is gathered.
2. Define a reviewed workload/comparability identity. `ExecutionContextId` is not silently reused
   as a cross-engine identity.
3. Publish a new exact canonical comparison artifact and loader path that preserves repeatability
   and exact-tie gates.
4. Encode two explicit regimes:
   - **shared compute path:** exact observation/token equality is permitted after the gates;
   - **different implementations:** only the reviewed near-tie and numerical policy may issue a
     verdict.
5. State inclusivity, finite-value behavior, unsupported cases, and how top-token margins interact
   with token-level claims. Do not infer a tolerance from TorchAO's tables.

Metric computation may be implemented earlier only as descriptive evidence that cannot issue a
production verdict, ratify a threshold, or bypass F-10.

### W3.0 — initial-adapter and item-4 interpretation record (S, decision only)

Before the W3 campaigns, record:

- whether Gate A item 4's “two clean reference adapters” means the mathematical and
  execution-contract reference modes described by the governing plan, or an explicitly named pair
  of clean adapter implementations;
- the exact two identities and why they qualify as clean;
- whether an execution-contract reference must be implemented for the v0 relations;
- confirmation that D8 still means reference + Candle CPU + llama.cpp CPU for item 2.

Do not silently count Candle or llama.cpp as a “reference adapter.” If the governing wording cannot
be satisfied by existing implementations, add the missing reference mode or obtain an explicit
governing amendment.

### W3.1 — llama.cpp initial-adapter disposition

The initial-adapter campaign cannot silently omit llama.cpp while it is sanitizer-red. Prefer
resumption, but respect item 2's explicit alternative for typed, explained failures. Resume only if:

1. upstream replaces the graph-size null-pointer arithmetic and the trait-function-cast family with
   reviewed defined behavior, or the architect explicitly changes D8 through the governing process;
2. a new commit, tree, source inventory, license, and build identity is locked;
3. source/build checks, graph signatures, repeatability, stock/instrumented parity, ASan,
   unsuppressed UBSan, clean-checkout, and portability evidence all pass;
4. no tolerance, semantic, observation, or capability rule is weakened.

The existing non-stock b9986 correction remains sanitizer-red on Linux x86_64 and cannot be called
a clean initial adapter. b10107 is also red. If no qualifying source exists, W3.0 must decide
whether the recorded source-level `PAUSE` is a typed, explained unavailable-adapter cause under item
2. If accepted, W3.2 still includes llama.cpp in its denominator and reports no load-rate success
for it; if not accepted, Gate A remains `PAUSE`. Never omit the adapter or imply it loaded.

---

## 4. Workstreams

Sizes are coarse: **S** = days, **M** = one to three weeks, **L** = more than a month.

### W1 — deterministic context, replay mechanism, and policy-governed report (M-L)

**Delivers:** replay and localization mechanisms. It does **not** by itself satisfy item 6 or item
9.

#### W1.0 — containment decision

Complete the F-08 scoped decision in §3 before replay execution.

#### W1.1a — evidence-only Rust ISA baseline and witness (S)

Cargo configuration alone is not an enforcement boundary. On the pinned toolchain, Cargo 1.94.0
(`85eff7c80`, 2026-01-15) compiled with `-C target-cpu=native` when either hostile
`RUSTFLAGS` or hostile `CARGO_ENCODED_RUSTFLAGS` was present, despite a command-line
`build.rustflags = ["-C", "target-cpu=generic"]` configuration. This follows Cargo's documented
extra-flag precedence and is the reason a config-only W1.1a was rejected.

Revision 6's first generic-only evidence attempt also disproved a second premise: the fresh locked
root request passed with 131 accepted generic compilation invocations, while the fresh locked
Candle request reached 175 accepted generic invocations and then hit 11 `gemm-f16` AArch64 inline
assembly diagnostics requiring `fullfp16`. The amendment in §3 therefore authorizes the following
sole exception; it does not make the generic default portable Candle evidence.

Land one standalone W1.1a commit containing all of the following and nothing from W1.1b:

- `.cargo/config.toml` sets the explicit default Rust baseline
  `-C target-cpu=generic`; it contains no `target-cpu=native`. Root and all non-exception contexts
  must retain exactly this one target CPU and no target-feature control.
- A source-controlled, pre-Cargo **evidence launcher** runs fixed, `--locked` root-workspace and
  Candle evidence test requests. The Candle request must include exactly
  `--target aarch64-apple-darwin`. It must be runnable before any Cargo-built helper and accept no
  arbitrary Cargo arguments, `--config`, or `cargo rustc --` passthrough.
- Before it starts Cargo, the launcher fails closed on caller-supplied Rust flag, compiler, or
  compiler-wrapper overrides: `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`,
  `CARGO_BUILD_RUSTFLAGS`, every `CARGO_TARGET_*_RUSTFLAGS`, `RUSTC`,
  `CARGO_BUILD_RUSTC`, `RUSTC_WRAPPER`, `RUSTC_WORKSPACE_WRAPPER`,
  `CARGO_BUILD_RUSTC_WRAPPER`, `CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER`, and
  `CARGO_BUILD_TARGET`. It must then launch Cargo with its own controlled target,
  compiler/wrapper settings. This admission check is deliberately stricter than an allowlist of
  seemingly harmless caller flags.
- The launcher may add `-C target-feature=+fp16` only to its fixed Candle request, only when both
  effective target and local host are `aarch64-apple-darwin`, the exact
  `adapters/candle/Cargo.lock` bytes accepted by the amendment match, and
  `hw.optional.arm.FEAT_FP16=1` is recorded. It must otherwise issue no Candle ISA evidence rather
  than fall back, broaden a CPU, enable another feature, or skip the request.
- A launcher-controlled effective-`rustc`-argv witness records every compiler invocation. Root and
  non-exception compilations require exactly one `target-cpu=generic` and no target feature. The
  admitted Candle Apple target compilation requires exactly one `target-cpu=generic` and exactly
  one `target-feature=+fp16`. Its host-support compilations, which Cargo builds without target
  rustflags for an explicit `--target`, must receive and witness launcher-owned generic/no-feature
  effective argv. All other, absent, duplicate, or response-file controls fail closed. Cargo
  compiler-probe queries are recorded but are not compilation invocations for this predicate. The
  evidence records raw and effective compiler argv, fixed build request, exact policy branch,
  lockfile-byte digest, compiler/host and target queries, and hardware-capability result so W1.1b
  can later bind the relevant fields to provenance.
- Positive root and Candle evidence builds retain the existing in-scope build and repeatability
  regression checks, without changing comparison regimes or verdict semantics. Candle's run must
  include the existing three fresh same-engine subprocesses and stable repeatability. Hostile tests
  retain pre-Cargo rejection of each named environment channel. For the
  `CARGO_TARGET_*_RUSTFLAGS` family, a table-driven matcher covers the full name pattern,
  including a valid current-target spelling and a non-match, and one hostile end-to-end
  representative proves rejection before Cargo. Native, host, extra-feature, missing-feature,
  duplicate-feature, wrong-request, wrong-target, and `CARGO_BUILD_TARGET` controls must reach the
  appropriate admission or witness failure. Root Apple evidence must remain generic and
  feature-free.

The evidence report is transient and must not be committed. W1.1a does not establish toolchain or
binary provenance, hermetic caches/sources/network, linker or native-code closure, C/C++ ISA,
runtime dispatch, FMA/fast-math policy, model or KV dtype, replay admission, cross-engine
exactness, or whole-binary determinism. Those remain W1.1b or later.

#### W1.1b — verified execution context and build provenance (M)

W1.1a's transient witness is not provenance or replay eligibility. Implement the accepted
companion's three-plane contract without a second fixture format:

1. `crates/schema` owns strict canonical execution requirements with closed required,
   pin-specific-not-applicable, unavailable, and advisory states. Missing/null/unknown fields fail
   closed; unavailable never matches unavailable.
2. `crates/fixture` continues to own `provenance.canonical.json`, whose immutable bytes contain
   generator identity, predeclared required contract, and bounded reviewed-profile identifier only.
   It must reject executable payload/digest, path, command, URL, credential, and ambient
   environment data. Structural bundle opening remains distinct from admission.
3. A source-controlled reviewed-profile registry and canonical local build attestation bind a
   fresh controlled local source/recipe/compiler/build/executable/native/runtime/loader closure to
   that fixture contract. The attestation is launcher-owned local trust data, not fixture/capsule
   content, and uses opaque identities/digests instead of paths or commands.

The required contract covers batch/ubatch, prefill/decode threads and affinity, requested/effective
Rust ISA, native/C++ ISA and runtime dispatch, FMA/fast-math, attention path, greedy/seed,
compiler/source/flags/backend/binary/closure, and dispatch identity. Root is supporting build
evidence only. Reference and Apple Candle are initial candidates; Candle re-establishes its W1.1a
generic/`+fp16` target and generic host-support policy in a fresh controlled build. llama.cpp is
typed unsupported while paused.

Return typed no-verdicts for malformed/unsupported provenance, required-field unavailable or
mismatch, build-attestation unavailable or mismatch, closure missing/changed/symlinked/
unverifiable, unsupported profile, capability unavailable, and unavailable future launch binding.
Do not change F-09 identity semantics: W1.1b may supply verified aggregate environment/dispatch
digests to its existing seam, but a new identity schema needs a successor decision.

W1.1b does not add W1.2's replay CLI, capsule transport, no-follow private-copy launch binding,
or execution of any selected program. It does not issue a verdict or weaken repeatability, the
exact-match boundary, or F-10's terminal unavailable policy. Required unavailable FMA/fast-math or
closure fields therefore make current trusted admission unavailable rather than advisory.

#### W1.2 — trusted `inferspec replay <bundle>` mechanism (M)

- Extend `crates/fixture`; do not create another replay-bundle format.
- Keep local weights content-addressed by BLAKE3. A separately exported portable capsule may embed
  bytes after explicit human export review.
- Build/run only identities allowed by W1.0.
- Reverify the fixture identity after the runner copies it into the private run directory.
- On context, capability, or provenance mismatch, emit a typed no-verdict result.
- Make the primary output canonical JSON with a stable exit status.

The W1.2 exit check is deliberately weaker than Gate A item 9: from a clean checkout, one command
can execute a known non-reduced fixture and emit a schema-valid context/repeatability result. It is
mechanism evidence only.

#### W1.P — comparison-policy evidence and successor

Complete §3's calibration and accepted F-10 successor before W1.3 can issue a production
differential verdict.

#### W1.3 — policy-ordered divergence report (S-M)

The canonical report follows the full oracle order:

1. fixture/capability/run completeness;
2. same-engine repeatability and distinct-output count;
3. exact-tie classification;
4. near-tie-policy result;
5. numerical-policy result and declared comparison regime;
6. only then, a permitted token or tolerance-based differential verdict;
7. earliest divergent token, if token comparison is permitted;
8. earliest available logical observation crossing the reviewed rule;
9. dispatch and stock/instrumented confirmation.

Human-readable rendering is derived from the canonical artifact. An unavailable policy, context
mismatch, nondeterminism, exact tie, unsupported case, or instrumentation sensitivity never becomes
an engine accusation.

**W1 exit:** trusted clean-checkout replay mechanics, verified pins, accepted F-10 successor, and a
schema-valid report whose verdict boundary is impossible to bypass.

---

### W2 — metrics, deterministic generation, seeded faults, and localization (L)

**Delivers:** items **1, 5, and 6**, plus the seeded-fault and negative-control evidence needed by
the Gate A stop condition.

#### W2.1 — descriptive localization metrics (S)

**Status:** COMPLETE in Revision 13. The exported metrics remain descriptive and policy-inert.

Implement SQNR in `crates/oracles` using
`20 * log10(||x|| / ||x - y||)`, with source attribution and boundary tests. Add margin-to-flip and
top-k rank agreement as complementary localization signals.

Before W1.P is accepted, these values are descriptive only. Aggregate SQNR must never suppress a
token change or act as an undeclared threshold.

#### W2.2 — fault and ground-truth schema (S-M)

**Status:** COMPLETE. Revision 16 accepts a separate canonical artifact and replay-derived
binding for all five opt-in mathematical reference faults: `RoPE` position, Q-weight transposition,
KV-key position advance at the original cache slot, MLP output-contribution omission, and self-only
attention eligibility. The artifact binds the clean control, generator instance, earliest possible
boundary, actual first difference for eligible cases, visibility boundary, and explicit
exclusions. A second strict manifest binds one to 1,000 consecutive seeds, ordered fixture
identities, one common choice-sequence digest and evaluated-position count per entry, all five exact
artifact digests and classifications per entry, and separate corpus and campaign identities under
an enforced target policy. A bounded read-only CLI verifies the exact detached tree inventory and
artifact bindings without replaying fixtures. It contains no candidate or verdict fields.

Define canonical identities for:

- generator version and exact RNG algorithm/version;
- seed and architecture/scenario choice sequence;
- one of the five fault operators;
- injected location and earliest expected observable;
- clean negative-control counterpart;
- expected stock/instrumented visibility;
- campaign and corpus identity.

Equivalent or non-triggered fault instances are classified explicitly and excluded from detection
rate denominators with recorded reasons.

#### W2.3 — policy-bound campaign result types (S)

Add schema/result types that can report:

- structural validity and adapter load outcomes;
- repeatability and policy-gate outcomes;
- per-fault detection and localization;
- unresolved negative controls;
- denominators and typed exclusions.

The types consume the accepted W1.P profile. They do not add a tolerance constructor, runtime
override, or escape hatch.

#### W2.4 — capped `crates/gen` v0 (L)

**Status:** COMPLETE as a bounded generation mechanism in Revision 17. Seeded and supplied-choice
paths share one implementation; recorded clean and provisional-fault sequences regenerate exact
fixtures, while underflow and trailing candidates fail with typed errors. Supplied candidates are
borrowed, so an unused overlong tail is not copied. This is reducer plumbing, not W4 execution or
evidence.

Implement validity-by-construction generation over a seeded choice sequence:

- dense Llama-like GQA/RMSNorm/RoPE/gated-MLP, fp32 CPU, greedy decode, no batching;
- exact-pinned `rand_chacha` or `rand_pcg`;
- fixed-width sampled integers, never `usize`;
- deterministic model, tokenizer, weights, and scenario generation;
- one fault per faulted fixture;
- enough constrained variation to exercise RoPE position, masking, transposition, KV advance, and
  tensor omission;
- a choice sequence that a future reducer can shrink without generating invalid states.

Do not add swarm testing, NNSmith-style saturation avoidance, coverage-guided fuzzing, LibAFL, or a
research mutator framework.

#### W2.5 — Gate A generation and seeded-fault campaigns (M)

Run and record, without committing artifacts:

1. **Complete:** exactly 1,000 generated in-profile fixtures through schema and `FixtureBundle`
   structural validation, recorded in `decisions/gate-a-item-1-evidence.md`;
2. clean same-engine repeatability before every differential judgment;
3. each of the five fault classes against its clean counterpart;
4. correct earliest-observable localization against W2.2 ground truth;
5. a clean negative-control corpus with its unresolved alert rate;
6. per-class detection/localization rates, equivalent-instance exclusions, corpus identity, exact
   seeds, and commands.

Item 5 is not satisfied unless every named class is actually exercised and its rate is reported.
Item 6 is not satisfied by W1's mechanism alone.

**W2 exit:** item 1 now passes 1,000/1,000 structural validation. Exit remains open until items 5
and 6 have reproducible per-class evidence and the negative-control alert rate is low enough for
the Gate A stop condition.

---

### W3 — initial-adapter qualification and clean controls (M-L, externally blocked)

**Delivers:** items **2 and 4**.

#### W3.0 — interpretation and identity decision

Complete the item-4 and D8 record in §3. No campaign starts with unnamed or ambiguously “clean”
adapters.

#### W3.1 — resolve the llama.cpp initial-adapter disposition

Complete §3's resumption path or ratify the typed, explained unavailable-adapter treatment permitted
by item 2. This may run in parallel with W1/W2 research and local work. A governing D8 amendment is
required only if llama.cpp is removed or replaced, not merely reported as unavailable.

#### W3.2 — all-initial-adapter load campaign

Use the exact W2 corpus identity. For each initial adapter:

- report attempted, loaded, unsupported, incomplete, and failed counts;
- report the load rate with an explicit numerator and denominator;
- require at least 99%, or provide a typed, evidence-backed cause for every failure;
- distinguish capability rejection, invalid fixture, source/build failure, timeout, malformed
  protocol, and engine load error;
- do not hide a paused adapter by removing it from the denominator.

#### W3.3 — two-clean-reference negative-control campaign

Run the exact pair approved in W3.0 through the accepted W1.P comparison profile:

- same corpus and comparability identity;
- same-engine repeatability first;
- no seeded faults;
- exact unresolved-divergence denominator and result;
- zero unresolved divergences required by item 4.

Any nonzero unresolved result returns to oracle/reference repair. It does not justify loosening the
policy.

**W3 exit:** item 2 has per-adapter evidence and item 4 has a named-pair zero-unresolved result.

---

### W4 — path-preserving reducer and final replay (L)

**Delivers:** items **8 and 9**. This workstream is now inside Gate A.

#### W4.0 — select the controlled Gate A reduction target (S, decision)

Choose a seeded-fault failure from W2 whose failure is visible in a separately identified
uninstrumented execution mode. Instrumented observations may establish localization, but the
failure must also survive the stock/ordinary observation path.

The record must state what “stock-build” means for this controlled fault. It must not describe an
intentionally faulty reference or candidate build as an unmodified upstream engine. If the
architect concludes that Gate A item 8 requires an unmodified-upstream natural defect, stop:
obtaining that before Phase B conflicts with the current phase boundary and requires a governing
clarification rather than a historical demonstration smuggled into Gate A.

#### W4.1 — `crates/reduce` v0

Reduce the generator choice sequence and referenced fixture data through `crates/fixture`.
An accepted candidate must:

1. remain structurally valid;
2. preserve the same policy-authorized failure identity;
3. reproduce in the approved uninstrumented/stock mode;
4. preserve the relevant dispatch class, or stop at and record the path boundary;
5. remain repeatable;
6. be strictly smaller under a preregistered size tuple.

Cache oracle results by canonical candidate identity. Require reconfirmation before accepting the
final result. Speculative parallel reduction and general swarm/minifier research remain deferred.

#### W4.2 — reducer evidence

Record:

- original and reduced canonical identities;
- size tuple before and after;
- exact failure and earliest-observable identity;
- stock/instrumented and dispatch evidence;
- oracle-call count, cache hits, and reconfirmation count;
- the boundary where further shrinking changes validity, failure, or dispatch path.

Generated reducer artifacts remain outside Git.

#### W4.3 — item-9 clean-checkout replay

From a recursive clean checkout:

1. build the reviewed trusted adapter and InferSpec CLI;
2. stage the exact exported reduced capsule by content identity;
3. run one documented `inferspec replay <bundle>` command;
4. reproduce the same failure, stock/dispatch identity, and earliest observable;
5. emit the same schema-valid canonical result.

“One command” refers to replay after the capsule is supplied; acquisition/export must be explicit
and digest-verified. No ambient cache, untracked source, credentials, or machine-local path may be
required.

**W4 exit:** the reducer produces a strictly smaller path-preserving stock-confirmed reproducer,
and a clean checkout replays that exact reducer output with one command. Only now may items 8 and 9
be marked satisfied.

---

### R1 — prior-art record (S, nonblocking)

**Status:** COMPLETE in Revision 13 through
`decisions/prior-art-numerics-tooling.md`; revisit on the triggers recorded there.

Add `decisions/prior-art-numerics-tooling.md` before external positioning, recording:

- TorchAO `quant_logger`, `compute_error`, `kernel_preference` tests, and the nearest verified
  exact checkpoint round-trip precedent; the prior claim of a maintained cross-release harness
  was investigated and explicitly corrected as unverified;
- PyTorch numeric suite/minifiers, vLLM `check_logprobs_close`, and evaluation harnesses;
- Ekka, ddmin, C-Reduce, HDD/Perses, Shrinkray, halfempty, swarm testing, NNSmith, and Tzer;
- what each covers, what it does not, and which ideas were deliberately deferred.

This record does not block Gate A code and makes no product-value claim.

---

## 5. Sequencing

The corrected critical path is:

```text
Completed:
  scope audit ──> PAUSE recorded
  W0 b10107 UBSan retest ──> still red

After delegated architect acceptance of Revision 8:

W1.0 F-08 trusted-scope decision (complete)
  │
  └──> W1.1a generic baseline + Candle Apple `+fp16` argv witness (complete)
         │
         └──> W1.1b typed provenance + local build attestation
                │
                └──> W1.2 replay/private-copy launch mechanics
                       │
                       ├──> W1.P F-10 evidence + canonical successor
                       │       │
                       │       ├──> W1.3 policy-ordered report
                       │       └──> W2.3 policy-bound result types
                       │
                       └──> W2.1 metrics + W2.2 fault/ground-truth schema
                               │
                               └──> W2.4 generator
                                      │
                                      └──> W2.5 items 1/5/6 campaigns

In parallel after W1.0:
  W3.0 item-4/D8 interpretation
  W3.1 reviewed llama.cpp resumption ──┐
                                      ├──> W3.2/W3.3 items 2/4 campaigns
  W2.5 exact corpus identity ──────────┘

After W1 + W2 + W3:
  W4.0 controlled reduction-target decision
    └──> W4.1 reducer
           └──> W4.2 reducer evidence ──> item 8
                  └──> W4.3 clean replay ──> item 9
                         └──> Gate A review
```

R1 may run at any time without displacing the critical path.

No W1.3 or W2.2-W2.3 production verdict work precedes W1.P. No W3 campaign hides the llama.cpp
pause. No W4 reduction starts before stable replay, seeded-fault ground truth, and clean controls.

---

## 6. Acceptance evidence required at handoff

| Item | Minimum acceptable evidence |
|---|---|
| 1 | Corpus identity; exact generator/RNG versions and seeds; 1,000 attempted; 1,000 structurally valid |
| 2 | Each initial adapter named; per-adapter numerator/denominator and rate; typed evidence for every failure |
| 3 | F-06 golden/validator command and 3/3 result retained |
| 4 | Architect-approved pair; corpus/profile identities; repeatability first; zero unresolved divergences with denominator |
| 5 | All five fault classes executed; per-class attempted, non-equivalent, detected, missed, and rate |
| 6 | Ground-truth earliest point and observed earliest point per fault; per-class correct-localization rate |
| 7 | Opaque repeatability proof required at every production entry point; focused and compile-fail tests retained |
| 8 | Original/reduced identities and sizes; same failure; stock confirmation; dispatch preservation; final reconfirmation |
| 9 | Recursive clean-checkout transcript; exact capsule identity; one replay command; matching result identity |

Gate A also requires the stop-condition evidence: reliable seeded-fault detection and a very low
unresolved negative-control alert rate. “Very low” must be interpreted in the accepted comparison
policy/campaign record before results are seen, not after.

---

## 7. Stop and pivot rules

Stop rather than work around the evidence if:

- W1.0 cannot keep Gate A within trusted proof scope and no stronger sandbox is approved;
- W1.P cannot establish a reviewed near-tie/numerical policy without arbitrary post-hoc tuning;
- required execution pins cannot be verified at replay time;
- the generator cannot reach the five fault classes while keeping fixtures valid;
- seeded-fault detection and negative-control quietness cannot both be achieved after one focused
  repair cycle;
- item 4's pair cannot be identified without changing the governing semantics;
- llama.cpp cannot obtain a sanitizer-clean reviewed identity and its source-level pause is not
  accepted as the typed, explained alternative in item 2;
- reduction changes the failure or dispatch path before producing a smaller candidate;
- item 8's stock-build interpretation requires Phase B evidence under the current phase order;
- clean-checkout replay depends on ambient state or produces a different identity.

Possible dispositions are the governing `CONTINUE`, `NARROW`, `PIVOT`, `PAUSE`, or `STOP`. A newer
dependency, a green subset, or a persuasive historical anecdote is never a substitute for a gate.

---

## 8. Deferred until after Gate A

| Deferred | Reason |
|---|---|
| Historical llama.cpp demonstrations (graph-size UB per `decisions/llama-cpp-b10107-ubsan-retest.md`; cross-release embedding drift upstream #14848, fixed via #14927; repack thread-count garbling upstream #16942) | Phase B work. b10107 is also UBSan-red |
| Five-to-ten historical-bug corpus | Gate B acceptance, not Gate A |
| Swarm testing and NNSmith saturation avoidance | Useful future generator research; not required for the capped v0 |
| Speculative parallel reduction | Optimize only after the serial reducer and stable predicate are evidenced |
| GPU paths and quantization | Governing plan places them after Gate A |
| Batch-invariant kernel implementation | Different project; InferSpec pins and tests the environment it controls |
| Dashboard, hosted service, proxy, badges, certification | Unearned product surface |
| Public product or maintainer-adoption claim | Product value remains `UNVALIDATED` |

The two historical llama.cpp cases remain useful Phase B candidates because they are same-compute-
path comparisons where exactness is defensible. They are not allowed to close Gate A.

---

## 9. Repository and validation discipline

- Atomic, workstream-tagged commits; no co-author or agent references.
- Never hand-edit `Cargo.lock`; regenerate it with Cargo.
- Never commit generated fixtures, capsules, model weights, run artifacts, or engine outputs.
- Never re-enable GitHub Actions merely to compensate for the owner's exhausted quota.
- Do not push or open a pull request.

Before any workstream is declared complete, run:

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked
cargo deny --locked check
python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'
python3 research/product-validation/tools/dv01_validator.py check-templates \
  research/product-validation/templates
python3 research/product-validation/tools/dv01_validator.py check-policy \
  research/product-validation/policy/dv01-v0-draft.json
```

Run focused nested-adapter gates for every adapter touched. Final Gate A evidence must also include a
recursive clean-checkout replay, not only the working tree.

For W1.1a specifically, also run the launcher's root and Candle positive evidence builds, its
generic-only Candle failure control, Apple FP16-capability check, pre-Cargo hostile-environment
tests, and hostile Cargo-configuration/effective-argv witness tests for both policy branches.
Record transient reports outside Git. A green direct Cargo build is not a substitute.

For W1.1b specifically, retain fresh controlled-build attestations outside Git; test strict
canonical requirements, every required-state/mismatch case, advisory non-authority, source/build/
closure tamper, and the retained W1.1a Candle controls. A structurally valid bundle, matching
digest, or unavailable required field is not trusted admission.

---

## 10. Revision history

**Revision 17 (2026-08-24)** — closes the generator's retained-choice execution gap and adds a
detached campaign consumer. `crates/gen` can regenerate clean or provisionally perturbed fixtures
from an exact caller-supplied `u64` sequence through the same validity-by-construction path used by
the pinned RNG. It rejects underflow and unused trailing choices with typed positions/counts,
borrows supplied input, and documents the origin seed as non-authoritative for mutated sequences.
The CLI can now verify a persisted ground-truth tree with fixed inventory, symlink/type rejection,
bounded reads, strict parsing, and exact artifact-to-manifest binding before emitting the original
canonical manifest bytes. Neither mechanism supplies trusted replay, a reduction oracle, candidate
execution, comparison policy, or Gate A item-5/6/8/9 evidence.

**Revision 16 (2026-08-24)** — completes W2.2's aggregate identity boundary. The strict
`inferspec.fault-ground-truth-campaign` manifest binds contiguous ordinals and seeds, unique fixture
identities, the reviewed generator/RNG identity, one common choice-sequence digest per entry,
exactly five semantic artifact references per entry, complete descriptive classifications, and
domain-separated corpus and campaign digests.
Its enforced layer-zero target uses position one when evaluated and position zero otherwise,
retaining the self-only-mask empty-prior equivalent control. Campaign derivation reuses one verified
fixture replay and one clean reference run across the five independent fault evaluations. A bounded
CLI surface atomically persists the manifest and all referenced canonical artifacts outside the
workspace, then emits the same manifest bytes. Detached artifacts have an exact verification API.
This is ground-truth identity only: W1.P, W2.3, W2.5, candidate visibility,
detection/localization rates, negative-control alerts, and Gate A items 5/6 remain open.

**Revision 15 (2026-08-24)** — completes the five mathematical reference fault semantics without
reinterpreting the generator's provisional source-weight labels. It adds key-only position advance
at the original cache slot, omission of an already-computed MLP residual contribution, and a
self-only attention-eligibility fault whose raw finite scores stay unchanged and whose first
possible difference is probabilities. The schema now records an eligible instance's actual first
bit-differing closed observation, covering the valid `RoPE` case where query bits stay equal but key
bits differ. `inferspec-ground-truth` replays and republishes the seed in bounded temporary storage,
requires exact fixture identity and reviewed family provenance, runs clean/faulted references, and
derives classification rather than trusting the caller. Physical cache-slot movement and missing
tensor artifacts remain separate questions. Campaign/corpus identity, candidate visibility,
detection/localization evidence, comparison policy, and Gate A items 5/6 remain open.

**Revision 14 (2026-08-24)** — corrects the WI-1 materializer's generator identity: immutable
execution provenance now uses the source-controlled reviewed-profile family identity, while full
seed and exact ordered choices move to the separate `inferspec.fault-ground-truth` artifact. The
generator retains those choices for replay/reduction, and the artifact uses full-range decimal
strings, a closed `ChaCha8Rng` 0.9.0 identity, same-fixture clean control, earliest possible
observation, observation-surface availability, and explicit eligible/equivalent/non-triggered
classification. W2.2 now has two mathematical operators, `RoPE` position offset and true Q-matrix
transposition. Attention masking is deliberately deferred because exact eligibility suppression
conflicts with the current finite-only score-observation ABI. The historical item-1 evidence stays
pinned to `f6e1046`; future corrected bundles necessarily have different content identities. No
admission rule, candidate visibility, campaign verdict, comparison policy, or Gate A item 5/6
status changes.

**Revision 13 (2026-08-24)** — completes R1's primary-source prior-art record and W2.1's
policy-inert SQNR, margin, and top-k localization metrics. R1 also supersedes Revision 4's current
maintenance claim: TorchAO's present tree verifies exact same-checkout checkpoint round trips, but
the named cross-release harness was not found and is no longer asserted as maintained. It corrects
Revision 9's characterization
of the generator's five labels: the existing code performed provisional source-weight
perturbations, not the named runtime fault semantics, and same-seed clean/perturbed generation did
not preserve one base-weight stream. The pairing bug and documentation are corrected. The accepted
`decisions/w2-fault-ground-truth.md` also adds the first bounded semantic operator: an opt-in
mathematical reference `RoPE` position offset whose earliest possible affected observation is the
selected layer's `q_post_rope`; observationally invariant fixtures still require explicit
equivalent/non-triggered classification. W2.2 remains incomplete, and Gate A items 5 and 6 remain
open; there is still
no candidate injection, detection/localization campaign, comparison-policy change, or product
claim.

**Revision 12 (2026-08-24)** — accepts the execution-surface course correction in
`decisions/gate-a-course-correction.md`, completes WI-1's generator-to-bundle bridge and bounded
canonical campaign CLI, and records WI-2's single predeclared seed-0 campaign in
`decisions/gate-a-item-1-evidence.md`. The campaign attempted, structurally validated, published,
and uniquely identified 1,000 of 1,000 fixtures with zero typed failures. Gate A item 1 is now
satisfied. Items 2, 4, 5, 6, 8, and 9 remain open; no verdict, replay, adapter, reduction,
localization, or conformance claim changes.

**Revision 11 (2026-08-22)** — accepts and implements the two W1.1b successors:
`decisions/w1-1b-candle-closure-contract.md` (bin-target closure subject, dedicated witnessed
`cargo build --bin` lane, four-slot `AppleDyldV0` contract, explicit shared-cache consequence)
and `decisions/w1-1b-source-compiler-probes.md` (`SourceTree` reclassified as an inherently
fresh `MustBeRecorded` observation after the archive-digest design was found self-referential;
`RustCompiler` bound to the reviewed version+host identity `rustc-version-host-v0`). Both real
profiles now flip as complete sets: recorded FMA/fast-math expectations, measured four-component
closure contracts, reviewed compiler identity. The collector records the fresh archive identity,
compiler identity, and resolves the Candle bin closure through a resolver binary built from the
same archived source. Trusted admission on macOS remains unreachable by design until a successor
defines shared-cache component identity (both contracts record system libraries as honestly
missing); Candle additionally remains blocked by its native-toolchain fact. No verdict,
tolerance, replay surface, or Gate A claim changes.

**Revision 10 (2026-08-21)** — records the auditable-proofs implementation as complete mechanism
for the reference profile, with no new normative semantics beyond the accepted successor. The
three probe planes (FMA contraction classification v0, fast-math absence v0, capability-vector
dispatch v0), the bounded `AppleDyldV0` closure resolver (`crates/closure`), and the witnessed
collector probe steps landed and were exercised end-to-end in a fresh controlled-build evidence
run on real hardware (55/195/176 witnessed compilations across reference/Candle/control lanes;
probes measured per lane; generic-only negative control still fails on the expected gemm-f16
fullfp16 diagnostic). `reference.scalar.v0` flipped as one set: recorded FMA/fast-math probe
expectations derived from readable reviewed measurement constants through the tested digest
vocabulary, plus its measured four-component closure contract (executable, two shared-cache
system libraries recorded honestly as missing, dynamic loader). Candle deliberately remains
fully closed — its probe measurements exist but its closure contract (which binary a `cargo
test` build attests) needs a successor design step; a profile flips every gate as one set or
not at all. `availability()` now scans every fact canonically instead of hardcoding FMA/fast-math.
Admission remains blocked for both candidates by the still-unaudited source-tree and compiler
identities and W1.2's future launch binding; no verdict, tolerance, or Gate A claim changes.

**Revision 9 (2026-08-21)** — records two accepted out-of-order items and one record correction.
First, the W2.4 capped-generator groundwork (pinned ChaCha8 choice sequence, dense-Llama
validity-by-construction generation, five fault operators) is accepted as exploration committed
ahead of W2.1/W2.2; it makes no Gate A claim and changes no normative semantics. When W2.2 lands,
the schema owns fault-operator identity types and the generator consumes them — generators
produce, schemas name. Second, the W1.1b contract, reviewed-profile registry, sealed capture
path, retained-evidence parser, and controlled collector (including the retained generic-only
Candle control and three-run repeatability evidence) are recorded as complete mechanism; real
candidate profiles remain capture-blocked and admission-blocked until the auditable-proofs
successor decision accepts closure and FMA/fast-math evidence semantics. Third, the historical
llama.cpp references are corrected: the graph-size UB is identified by its reproduced evidence
record rather than an upstream number; upstream #16942 is the repack thread-count garbling case
and #14848 is cross-release embedding drift fixed via #14927.

**Revision 8 (2026-07-26)** — accepts the scoped F-08 companion
`w1-1b-verified-execution-provenance.md` after independent fixture/schema and runtime/closure
audits. It authorizes W1.1b's one-bundle execution-requirements contract, source-controlled
profile registry, and external local build attestation only. It resolves the immutable-fixture
boundary by keeping machine-local executable/native/loader closure facts out of fixtures and
capsules. Required unavailable FMA/fast-math and closure fields fail closed; affinity is recorded
as `not_pinned`, not a fixed-core claim. It leaves Runner, launch binding, replay CLI, capsule
transport, F-10, and all verdict work to later gated workstreams.

**Revision 7 (2026-07-26)** — accepts the scoped amendment to A3 Candle stock proof spike after
Revision 6's actual generic-only evidence attempt: 131 root compiler invocations passed under the
generic baseline; 175 Candle invocations also passed the witness, but `gemm-f16` emitted 11
AArch64 diagnostics requiring `fullfp16`. Retains generic/no-feature as the default and authorizes
only the fixed, locked Candle `aarch64-apple-darwin` evidence request to use launcher-owned Rust
`+fp16`, after exact lockfile-byte and hardware-capability checks. Requires request/target-aware argv
evidence, full Candle repeatability, and retained hostile controls. It adds no native, C/C++,
linker, runtime-dispatch, FMA, provenance, replay, portability, or cross-engine-exactness claim.
Accepted under the user's delegated architect authority on 2026-07-26, authorizing the amended
W1.1a only.

**Revision 6 (2026-07-26)** — corrects W1.1a after the pinned Cargo 1.94.0 hostile-override
experiment disproved the config-only enforcement premise: both `RUSTFLAGS` and
`CARGO_ENCODED_RUSTFLAGS` caused the effective compiler argv to use `target-cpu=native` despite
the requested generic build configuration. Retains the checked-in generic default but requires a
source-controlled pre-Cargo evidence launcher, fail-closed override admission, and an
effective-`rustc`-argv witness for root and Candle evidence builds. Direct Cargo is explicitly
non-evidence. Defers toolchain/binary provenance, hermeticity, native/linker closure, runtime
dispatch, FMA policy, and replay admission to W1.1b or later. Accepted under the user's delegated
architect authority on 2026-07-26, authorizing W1.1a after the completed W1.0 decision.

**Revision 5 (2026-07-26)** — scope and sequencing correction after the blocking repository audit
and W0 retest. Replaces the false “items 5, 6, and 9 remain” premise with the evidenced open set
1, 2, 4, 5, 6, 8, and 9. Brings `crates/reduce`/item 8 into Gate A before item 9. Preserves items 3
and 7 as existing focused evidence. Adds explicit F-08, F-10, item-4 interpretation, and llama.cpp
resumption decisions; prevents W1/W2 verdict work from bypassing F-10; makes adapter campaigns
executable; moves historical demonstrations to Phase B; and records b10107's reproduced UBSan
failure. Corrects the header revision and orders W1.0 before W1.1a. Accepted by the architect on
2026-07-26, authorizing W1.0 as the next work item.

**Revision 4 (2026-07-25)** — corrected the claim that TorchAO had no cross-release regression
harness. Recorded `test/integration/test_load_and_run_checkpoint.py`, its exact-output assertion,
maintenance history, and coverage/skip limitations.

**Revision 3 (2026-07-25)** — added the exact-match boundary after TorchAO
`kernel_preference` research: exactness within one compute path, reviewed tolerance across genuinely
different implementations.

**Revision 2 (2026-07-25)** — incorporated two audits: completed the repository inventory,
identified the unverified scope premise, added W0 and F-08 containment work, reused
`crates/fixture`, split ISA pinning from provenance verification, required canonical JSON, capped
the generator, and corrected several factual claims.

**Revision 1 (2026-07-25)** — initial research-derived execution draft.
