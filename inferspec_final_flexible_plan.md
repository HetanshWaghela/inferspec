# InferSpec — Final Flexible Execution Plan

### An adaptive, evidence-gated conformance and differential-testing system for LLM inference engines

**Plan version:** 2.0 — adaptive build plan  
**Status:** ready to begin the proof phase  
**Primary machine:** Apple Silicon MacBook; Linux/CUDA added only after the local thesis is proven  
**Primary language:** Rust; thin engine-specific bridges only where unavoidable  
**Human role:** architect, scientific decision-maker, disclosure owner  
**Builder role:** low-cost coding agents executing machine-verifiable tasks  
**North-star outcome:** one previously unknown, maintainer-confirmed inference-engine bug, reduced to a small stock-build reproducer by a reusable system that has a demonstrably low negative-control alert rate

---

## 1. The governing idea

InferSpec should become an executable answer to this question:

> **What exactly does an inference engine mean when it claims to support a model architecture, numerical mode, cache behavior, or execution feature?**

The project is ambitious about quality and conservative about commitments.

It may pivot on:

- engines;
- implementation order;
- transports;
- fixture formats;
- architecture families;
- business model;
- presentation layer;
- campaign strategy.

It may **not** pivot away from:

- reproducibility;
- honest uncertainty;
- explicit equivalence relations;
- path-aware minimization;
- independently checkable evidence;
- human-reviewed disclosure;
- the ability to indict its own reference and oracle.

> **Flexible scope. Fixed scientific standards.**

---

## 2. What success means

Success is earned in layers. The project must not claim a later layer before proving the earlier one.

| Level | Earned result | Meaning |
|---|---|---|
| **L0 — Mechanically sound** | Typed fixtures, deterministic artifacts, isolated adapters, repeatable runs | The machine itself is trustworthy enough to experiment with |
| **L1 — Scientifically discriminating** | Seeded faults are detected while negative controls remain quiet | The oracle can distinguish signal from expected variation |
| **L2 — Historically relevant** | Previously fixed real bugs are reproduced | The test space overlaps real engine failure modes |
| **L3 — Novel and actionable** | A new maintainer-confirmed bug is minimized and accepted | The thesis is proven |
| **L4 — Repeatedly useful** | Multiple engines or bug families produce accepted findings | InferSpec is infrastructure, not a one-off demo |
| **L5 — Conformance platform** | Versioned profiles, external adapters, public evidence, governance | Standardization work is justified |
| **L6 — Commercial service** | Users pay for continuous/private/hardware conformance | A business is justified by demonstrated trust |

The only committed target at project start is **L3**. Everything above L3 is an option earned by evidence.

---

## 3. Non-goals until the thesis is proven

The following are intentionally **not** early commitments:

- supporting every LLM architecture;
- replacing engine test suites;
- proving arbitrary floating-point implementations bit-equivalent;
- certifying performance;
- building a universal model format;
- building a hosted dashboard;
- issuing badges;
- forming neutral governance;
- supporting every quantization format;
- fully testing distributed serving;
- generating public issues automatically;
- promising a company before maintainers trust the findings.

These may become valuable. They are not prerequisites for the first true result.

---

## 4. Operating system for flexibility

### 4.1 Commitment horizons

Work is planned in three horizons.

| Horizon | Maximum commitment | Rule |
|---|---:|---|
| **Now** | 1–2 weeks of tasks | Fully specified, acceptance-tested, assignable |
| **Next** | One evidence gate beyond Now | Designed, but not scheduled as a promise |
| **Later** | Possibility backlog | Kept as options with trigger conditions |

No task enters **Now** unless:

1. it supports the current gate;
2. its result changes a decision or unlocks an essential dependency;
3. its acceptance condition is executable;
4. the cheapest credible version has been chosen.

### 4.2 The 70/20/10 capacity rule

During active implementation:

- **70%** of effort goes to the current gate;
- **20%** goes to reliability, reduction, and developer experience;
- **10%** may explore a high-upside alternative.

Exploration never blocks the current gate. Promising experiments graduate only after producing evidence.

### 4.3 Evidence before expansion

A new engine, architecture, oracle family, or product surface is added only when it improves one of:

- defect-detection power;
- false-alert control;
- execution-path coverage;
- reduction quality;
- maintainer actionability;
- external adoption.

“Interesting,” “popular,” and “future-proof” are not sufficient reasons.

### 4.4 Reversible defaults

Most early architectural choices are **provisional defaults**, not permanent doctrine.

Every important decision records:

```text
Decision
Current default
Why now
Evidence supporting it
Revisit trigger
Migration boundary
Owner
Date
```

A choice is allowed to change without shame when its revisit trigger fires. Silent drift is forbidden.

### 4.5 Pivot cadence

At the end of every gate, the architect conducts a short decision review:

- What did we learn?
- Which assumptions survived?
- Which assumptions failed?
- What is the highest-value next uncertainty?
- Should we continue, narrow, change path, pause, or stop?

The output is one of five explicit decisions:

| Decision | Meaning |
|---|---|
| **CONTINUE** | The current thesis is gaining evidence |
| **NARROW** | Preserve the thesis; remove low-value surface area |
| **PIVOT** | Change engine, oracle, profile, or implementation approach |
| **PAUSE** | A prerequisite or external dependency is missing |
| **STOP** | Evidence says the project is not currently worth further investment |

Stopping a weak direction is a successful use of the plan.

---

## 5. The quality floor

No pivot may weaken these rules.

1. **No unrepeatable bug report.**
2. **No engine accusation from one unexplained disagreement.**
3. **No deterministic comparison before same-engine repeatability is measured.**
4. **No token-level bug report for tied or tolerance-near-tied logits.**
5. **No oracle consumes an engine’s raw tensor layout.**
6. **No reduction is accepted if the relevant execution path changed unnoticed.**
7. **No conformance claim for a profile the normative reference does not implement.**
8. **No instrumented-only failure is represented as a stock-build failure.**
9. **No security candidate is published automatically.**
10. **No badge, benchmark, or business claim without linked evidence.**

---

# Part I — The architecture that should remain stable

## 6. Stable seams, replaceable implementations

InferSpec should stabilize interfaces, not prematurely freeze internal implementations.

```text
Versioned profile
      │
      ▼
Typed model + scenario specification
      │
      ▼
Canonical fixture bundle ──► engine-specific exporter
      │
      ▼
Isolated adapter process
      │
      ▼
Canonical observation ABI + environment + dispatch signature
      │
      ▼
Oracle stack and triage classifier
      │
      ▼
Path-preserving reducer
      │
      ▼
Stock-build reproducer capsule
```

The stable seams are:

- fixture schema;
- adapter protocol;
- observation ABI;
- environment identity;
- dispatch signature;
- comparison profile;
- result and divergence schema;
- artifact identity.

Everything behind those seams may be replaced.

---

## 7. Repository shape

Begin as one repository for speed, while enforcing logical version boundaries from day one.

```text
inferspec/
├── Cargo.toml
├── rust-toolchain.toml
├── README.md
├── decisions/                      # ADRs and gate reviews
├── spec/
│   ├── VERSION
│   ├── profiles/
│   ├── invariants/
│   └── schemas/
├── crates/
│   ├── schema/
│   ├── gen/
│   ├── fixture/
│   ├── reference/
│   ├── protocol/
│   ├── runner/
│   ├── normalize/
│   ├── oracles/
│   ├── reduce/
│   └── cli/
├── adapters/
│   ├── reference/
│   ├── candle/
│   └── llama-cpp/
├── fixtures/
│   ├── seeds/
│   ├── negative-controls/
│   └── historical/
├── corpus/                         # only promoted, minimized findings
├── campaigns/
├── security/
├── xtask/
└── .github/workflows/
```

The tool must depend on a pinned `spec/VERSION`, even while both live in the same repository. A later repository split is therefore administrative, not architectural.

---

## 8. Canonical fixture bundle: simple first

Do **not** build a custom binary ISF container initially.

The canonical fixture is a directory or deterministic archive:

```text
fixture/
├── manifest.canonical.json
├── model.safetensors
├── config.json
├── tokenizer.json
├── scenario.canonical.json
├── source-weights.bin
└── provenance.canonical.json
```

Properties:

- canonical serialization;
- BLAKE3 content identity;
- immutable once addressed;
- source weights are the single truth;
- engine-specific files such as GGUF are derived artifacts;
- every export records the exporter version and mapping digest.

### Pivot trigger for a custom ISF

Create a binary container only when at least two of these become real problems:

- directory bundles create measurable campaign overhead;
- atomic transfer is unreliable;
- chunk deduplication materially reduces storage;
- a remote artifact store needs streaming access;
- schema evolution becomes hard to manage with ordinary files.

Until then, the filesystem is the format.

---

## 9. Adapter boundary

Every engine, including Candle and the reference during campaigns, runs behind a subprocess boundary.

### 9.1 Control plane

Use versioned, length-prefixed JSON over stdio for:

- handshake;
- capability predicates;
- load and execution commands;
- observation metadata;
- errors;
- lifecycle and cancellation events.

### 9.2 Data plane

Large tensors and state blobs do not travel as JSON arrays.

```text
BlobRef {
    digest,
    byte_length,
    dtype,
    shape,
    layout,
    storage_kind,
    path_or_handle
}
```

The runner owns a per-run blob area or CAS. Adapters return immutable references.

### 9.3 Public plugin model

An adapter is any executable plus a manifest that speaks the protocol. In-tree adapters are examples, not privileged implementations.

### 9.4 Capability predicates

Capabilities are constraints, not booleans.

```text
supports when {
    architecture = dense_gqa
    device in {cpu, metal}
    head_dim in {32, 64, 80, 96, 128}
    context_length <= 32768
    weight_dtype in {fp32, fp16}
    kv_dtype in {fp32, fp16}
    observable includes final_logits
}
```

A scenario outside the predicate returns `UNSUPPORTED_CAPABILITY`, never a failure.

---

## 10. Observation ABI

No oracle reads raw engine output.

Every adapter normalizes observations into a canonical coordinate system.

```text
Observation {
    logical_point,
    step_id,
    sequence_id,
    position_range,
    canonical_shape,
    canonical_dtype,
    blob_ref,
    semantic_metadata
}
```

Initial named observation points:

- `token_ids`;
- `embedding_out`;
- `block[i].attn_out`;
- `block[i].mlp_out`;
- `block[i].resid_out`;
- `final_norm_out`;
- `logits`;
- `filtered_logits`;
- `state_digest`.

The profile defines which points are required. An adapter that cannot expose a point reports it honestly.

---

## 11. Run identity and comparability

A result is meaningful only with its full execution context.

```text
RunIdentity {
    fixture_digest,
    scenario_digest,
    profile_version,
    adapter_protocol_version,
    engine_repo,
    engine_commit,
    binary_digest,
    build_flags,
    compiler,
    device,
    driver,
    thread_counts,
    relevant_environment,
    deterministic_controls,
    machine_identity,
    dispatch_signature
}
```

Two results are comparable only when the profile’s comparability predicate accepts their identities.

---

## 12. Dispatch signature: a first-class requirement

A small change in dimensions may move execution from a fused kernel to a fallback implementation. A reducer that ignores this can erase the bug it is trying to minimize.

```text
DispatchSignature {
    backend,
    graph_mode,
    attention_path,
    gemm_path,
    kv_layout,
    quantization_path,
    fallback_flags,
    engine_trace_digest
}
```

The initial signature may be coarse. It must still detect obvious path changes.

### Reducer rule

A reduction candidate is accepted only if:

1. the candidate remains valid;
2. the oracle still fails;
3. the stock build still fails;
4. the relevant dispatch class is unchanged, or the change is explicitly approved and recorded.

If a smaller fixture requires a different path, the reducer returns the smallest **path-preserving** reproducer and records the boundary.

---

## 13. Two reference modes plus an independent validator

### 13.1 Mathematical reference

Purpose: define the architecture’s mathematical semantics.

- transparent scalar implementation;
- f64 or higher accumulation where practical;
- observable intermediates;
- no performance optimization;
- explicit rules for RoPE, masking, normalization, softmax, and ties.

### 13.2 Execution-contract reference

Purpose: model a profile’s declared finite-precision behavior where needed.

- target storage dtype;
- explicit rounding points;
- explicit quantize/dequantize rules;
- defined accumulation assumptions when normative;
- profile-specific allowed reorderings.

This is added only for relations the mathematical reference cannot adjudicate fairly.

### 13.3 Independent validator

A tiny independent implementation—initially NumPy or PyTorch eager—checks selected fixtures and operators.

It is not normative. Its role is to stop a Rust reference defect from silently becoming the standard.

Any pattern where two independent engines agree and both references disagree is `SUSPECT_REFERENCE` and blocks publication.

---

## 14. Equivalence relation classes

Every invariant declares what kind of equality it expects.

| Class | Required judgment |
|---|---|
| `EXACT_SEMANTIC` | Bitwise or exact structural equality |
| `REAL_ARITHMETIC_EQUIVALENT` | Compare through an explicit numerical error model |
| `BOUNDED_DRIFT` | Error trajectory remains within a declared envelope |
| `DECISION_STABLE` | A separated decision such as argmax remains unchanged |
| `DISTRIBUTION_PRESERVING` | Repeated outcomes match statistically |
| `BEHAVIORAL_CONTINUATION` | Future externally visible behavior remains equivalent |

Examples:

- state digest after exact serialize/restore: `EXACT_SEMANTIC`;
- one-shot versus chunked FP32 prefill: usually `REAL_ARITHMETIC_EQUIVALENT`;
- FP16 cached decode versus recomputation: often `BOUNDED_DRIFT` or `DECISION_STABLE`;
- sampling across different RNG implementations: `DISTRIBUTION_PRESERVING`;
- engine-private state restore: `BEHAVIORAL_CONTINUATION`.

A builder may not invent or silently change an equivalence class.

---

## 15. Oracle stack

Judgment proceeds in order.

1. **Fixture validity** — did the intended model and scenario load?
2. **Capability check** — was this case supported under the declared constraints?
3. **Run completeness** — did the adapter return a complete framed result?
4. **Repeatability check** — what is the engine’s intrinsic self-noise?
5. **Tie classification** — is a token-level comparison meaningful?
6. **Reference comparison** — does each engine satisfy the normative profile?
7. **Metamorphic comparison** — does the engine satisfy internal relations?
8. **N-way consensus** — which implementation is the outlier?
9. **First-divergence localization** — where did the earliest meaningful deviation occur?
10. **Tolerance sensitivity** — does a small profile change erase the finding?
11. **Stock-build confirmation** — does the uninstrumented build reproduce?
12. **Security classification** — can the finding be reported normally?

Outcome classes:

```text
PASS
UNSUPPORTED
INCOMPLETE_RUN
NOISE
EXCLUDED_TIE
EXPECTED_NUMERICAL_VARIATION
SUSPECT_ENGINE
SUSPECT_REFERENCE
SUSPECT_MULTIPLE
INSTRUMENTATION_SENSITIVE
DISPATCH_CHANGED
SECURITY_CANDIDATE
UNRESOLVED
```

Only a human-reviewed `SUSPECT_ENGINE` may become an upstream correctness report.

---

## 16. Tolerance calibration

Tolerances are not guessed once and frozen forever.

For each profile and observable family:

1. collect same-engine repeatability data;
2. collect negative-control cross-path data;
3. inject known faults at several magnitudes;
4. measure detection versus alert trade-offs;
5. choose an envelope;
6. run sensitivity analysis;
7. version the profile immutably.

Tolerance may depend on:

```text
observable
× dtype
× operator family
× sequence position
× cache mode
× dispatch class
× quantization mode
```

Published metrics use precise names:

- negative-control alert rate;
- seeded-fault detection rate;
- historical-bug recall;
- unresolved alert rate;
- maintainer acceptance/rejection rate.

The phrase “false-positive rate” is used only where ground truth is defensible.

---

# Part II — The adaptive execution path

## 17. Phase A — Prove the machine is internally sound

### Objective

Create the smallest trustworthy local system that can generate a tiny decoder fixture, execute it through isolated adapters, normalize results, and detect controlled faults.

### Committed scope

- dense Llama-like decoder only;
- GQA;
- RMSNorm;
- RoPE;
- gated MLP;
- fp32 CPU first;
- greedy decoding;
- small generated byte-level BPE tokenizer;
- reference, Candle CPU, llama.cpp CPU;
- final logits first; intermediate observations added only as needed;
- deterministic directory fixture bundle;
- no custom ISF;
- no quantization;
- no batching;
- no MLX;
- no dashboard.

### Work packages

#### A1 — Foundations

- workspace and pinned toolchain;
- canonical JSON and BLAKE3 identity;
- typed `ModelSpec`, `ScenarioSpec`, `Profile`, `RunResult`;
- capability predicates;
- fixture bundle writer/reader;
- content-addressed local artifact layout.

#### A2 — Source of truth

- mathematical reference forward pass;
- incremental decode and KV state;
- tokenizer oracle;
- independent validator;
- golden hand-computed fixture;
- fault-injectable reference variants for tests.

#### A3 — Execution boundary

- versioned protocol;
- subprocess runner with time, memory, output, and temp limits;
- reference adapter;
- Candle CPU adapter;
- llama.cpp CPU adapter;
- run and environment identity capture;
- coarse dispatch-signature capture.

#### A4 — Scientific controls

- canonical observation normalizer;
- numerical comparator;
- repeatability probe;
- tie/near-tie generator and classifier;
- N-way triage;
- first-divergence ladder for the observations available;
- stock versus instrumented build distinction.

#### A5 — Actionability

- structure-aware, path-aware reducer;
- deterministic replay command;
- human-readable divergence report;
- reproducer bundle.

### Gate A acceptance

All must hold:

1. 1,000 generated in-profile fixtures are structurally valid.
2. At least 99% load on all initial adapters, or every failure has a typed, explained cause.
3. The reference and independent validator agree on the golden suite.
4. Two clean reference adapters produce zero unresolved divergences.
5. Seeded faults in RoPE position, masking, transposition, KV position advance, and tensor omission are detected.
6. The earliest observable divergence is localized correctly for seeded faults.
7. Same-engine repeatability is measured before differential judgment.
8. The reducer produces a smaller still-failing, path-preserving stock-build reproducer.
9. A clean checkout can replay that reproducer with one command.

### Gate A pivot table

| Evidence | Action |
|---|---|
| Reference and independent validator disagree frequently | **PAUSE** engine work; repair semantics and golden cases |
| Candle integration consumes disproportionate effort | **PIVOT** to a simpler second adapter; protocol remains unchanged |
| llama.cpp generated fixtures rarely hit meaningful paths | **PIVOT** generator dimensions/configs using dispatch coverage |
| FP32 clean fixtures generate many unexplained differences | **NARROW** observables and architecture; do not add engines |
| Protocol overhead dominates runtime | Keep control plane; optimize blob transport only |
| Fixture directory model is sufficient | Continue; do not build ISF |
| Seeded faults cannot be reduced without path changes | Prioritize dispatch instrumentation before campaigns |

### Gate A stop condition

Stop or redesign if, after a focused repair cycle, the project cannot achieve both:

- reliable seeded-fault detection;
- a very low unresolved negative-control alert rate.

A system that cannot separate those two is not ready to hunt real bugs.

---

## 18. Phase B — Prove relevance to real bugs

### Objective

Show that InferSpec’s test space overlaps failures maintainers have actually fixed.

### Scope chosen from evidence

Select **five to ten historical bugs** across at least three root-cause families, such as:

- RoPE or position indexing;
- attention masking/layout;
- KV advancement or cache reuse;
- tokenizer special-token behavior;
- conversion or missing tensors.

Do not cherry-pick only easy successes. Record misses.

### Work packages

- reconstruct the affected engine revision;
- encode each bug as a canonical fixture/scenario;
- confirm the fixed revision passes and the old revision fails;
- minimize while preserving dispatch path;
- measure which generator/mutator could have produced the case;
- convert each miss into a specific coverage gap.

### Gate B acceptance

- at least five historical bugs reproduced;
- at least three distinct root-cause families covered;
- every bug has a stock-build replay;
- historical recall denominator and exclusions are published internally;
- misses produce an actionable generator/oracle roadmap;
- no finding depends solely on an instrumented build.

### Gate B pivots

| Result | Action |
|---|---|
| Strong recall for semantic math bugs, weak recall for serving bugs | Split the serving profile; do not burden core execution yet |
| Strong tokenizer findings | Promote tokenizer conformance into its own profile |
| Most historical bugs require real model dimensions | Add constrained realistic micro-model families, not broad random growth |
| Generated models trigger fallback paths | Make dispatch coverage a generator fitness signal |
| Historical reconstruction is blocked by builds | Build engine-version containers/manifests before more bug work |
| Recall remains poor after targeted improvements | Reconsider the generator thesis or narrow to conversion/state testing |

### Gate B stop condition

If targeted generators and oracles cannot reproduce meaningful historical failures, do not proceed to large campaigns. Either pivot the project toward the bug families it can reliably cover or stop.

---

## 19. Phase C — Hunt one unplanted bug

### Objective

Produce the north-star result: a previously unknown, maintainer-confirmed defect.

### Campaign strategy

Start with targeted campaigns, not undirected volume.

Campaign families are chosen from Gate B’s strongest evidence:

1. boundary-focused RoPE and context positions;
2. chunked prefill and decode path differences;
3. cache continuation and state transitions;
4. tokenizer adversarial cases;
5. layout/transposition patterns;
6. exact and near quantization boundaries only if quantization has been deliberately admitted.

Each campaign has:

- a hypothesis;
- target dispatch classes;
- fixture budget;
- expected negative controls;
- stop condition;
- triage owner.

### Candidate pipeline

```text
candidate
→ repeat on same build
→ compare with self-noise
→ exclude ties
→ N-way triage
→ reference/validator check
→ stock-build confirmation
→ path-aware reduction
→ version bisection when economical
→ security classification
→ human report review
```

### Gate C acceptance

A finding counts only when:

- it reproduces on a stock engine build;
- the fixture and environment are fully identified;
- the relevant dispatch path is recorded;
- the reference and independent evidence support the claim;
- the reduced artifact still fails;
- the maintainer confirms, fixes, or clearly accepts it as a defect.

### Gate C pivots

| Observation | Action |
|---|---|
| Many candidates, low actionability | Stop campaigns; improve reduction and reports |
| Findings cluster in one engine-specific converter | Consider a conversion-focused product profile |
| Findings cluster in state transitions | Prioritize the state profile before new model architectures |
| No findings on CPU, historical evidence points to GPU kernels | Add Linux/CUDA now |
| Maintainers reject generated dimensions as unrealistic | Constrain the generator to path-realistic shape families |
| Reference uncertainty dominates triage | Expand independent validators/operator goldens, not campaign volume |
| One engine is consistently unsupported | Replace it; do not distort the profile around it |

### Gate C stop condition

After several focused campaigns, stop scaling if candidates remain dominated by:

- oracle ambiguity;
- unrealistic fixtures;
- path changes during reduction;
- unsupported engine surfaces;
- maintainer rejection.

Repair the weakest link before running more cases.

---

## 20. Phase D — Choose the strongest expansion branch

Only after Gate C succeeds, choose **one primary branch**. Other branches remain options.

### Branch D1 — Stateful runtime correctness

Choose when findings or historical recall show strength in:

- chunked prefill;
- KV continuation;
- save/restore;
- fork isolation;
- cache eviction;
- long-context position behavior.

Adds:

- `BEHAVIORAL_CONTINUATION` profiles;
- long-horizon drift tracking;
- state digest and continuation oracles;
- cancellation-safe state commit semantics where supported.

### Branch D2 — Conversion and quantization

Choose when converter/layout defects are the strongest signal.

Adds:

- GGUF exporter hardening;
- complete-tensor and duplicate-name checks;
- Q8 plus one widely used 4-bit format;
- mathematical and execution-contract dequant references;
- quantization-boundary generators;
- tensor-layout oracles.

Do not attempt every quantization format.

### Branch D3 — Serving isolation and scheduling

Choose when state leakage, cancellation, prefix caching, or scheduler defects dominate.

Adds:

- asynchronous protocol events;
- request IDs and event sequence numbers;
- cancellation acknowledgements;
- partial-result semantics;
- request-slot reuse scenarios;
- multi-request isolation;
- Linux sandboxing;
- vLLM or SGLang adapters.

This is a separate profile family, not an accidental extension of the core model profile.

### Branch D4 — Hardware and kernel diversity

Choose when CPU results plateau or evidence indicates backend-specific defects.

Adds:

- Linux/CUDA runner;
- one serving engine or compiler-generated engine;
- more precise dispatch tracing;
- graph/no-graph comparisons;
- FlashAttention or fused-kernel path families.

### Branch D5 — Ecosystem and standardization

Choose only when multiple external maintainers use or contribute to the system.

Adds:

- out-of-tree adapter SDK;
- immutable profile release process;
- conformance fixture packs;
- public evidence pages;
- governance proposal.

---

## 21. Phase E — Product and presentation, earned not assumed

The presentation layer begins only after repeated accepted findings.

### Earned sequence

1. machine-readable campaign report;
2. excellent CLI report;
3. static evidence page for confirmed bugs;
4. historical recall and negative-control metrics;
5. coverage explorer;
6. versioned conformance reports;
7. badges;
8. hosted/private service.

### Product pivot signals

| Signal | Best likely product |
|---|---|
| Engine vendors repeatedly ask for release checks | Continuous conformance and regression alerts |
| Enterprises have private runtimes/models | On-premise private conformance |
| Chip vendors ask for backend evidence | Hardware qualification |
| Maintainers value reduction and bisection most | Triage and patch-assistance tooling |
| Regulated users need durable proof | Signed reproducibility and audit reports |
| External adoption remains weak | Keep it a high-value open-source/research project |

A commercial entity is not a requirement for project success.

---

# Part III — Work design for human-supervised coding agents

## 22. Task contract

Every builder task must contain:

```text
ID
Purpose
Dependencies
Inputs
Single output
Acceptance command
Expected evidence
Do not list
Rollback path
Decision owner
```

A task is too large when its correctness cannot be closed by one primary executable check.

### Builder lifecycle

1. Read the task and all referenced decisions.
2. Write or activate the acceptance test first.
3. Implement the minimum change.
4. Run task tests, affected workspace tests, formatting, lint, and advisory checks.
5. Record evidence.
6. Stop at the task boundary.
7. Commit with the task ID.

### Builders may not

- choose tolerances;
- change normative semantics;
- weaken an oracle to make a test pass;
- broaden capability claims;
- change profile versions silently;
- publish findings;
- classify ambiguous security findings as ordinary bugs;
- add a major subsystem because it “will be useful later.”

---

## 23. Initial task queue — only the first commitment horizon

The first queue is intentionally short. Complete it before scheduling the rest.

### F-01 — Workspace and quality gates

**Output:** compiling Rust workspace with `fmt`, `clippy -D warnings`, tests, and dependency policy.  
**Acceptance:** clean CI on a fresh checkout.  
**Do not:** add engine logic.

### F-02 — Canonical identity

**Output:** canonical JSON, digest types, fixture/run/profile IDs.  
**Acceptance:** property tests prove stable digests across round trips.  
**Do not:** invent a custom hash.

### F-03 — Typed v0 model and scenario schemas

**Output:** valid dense-GQA/RMSNorm/RoPE/MLP model AST and prefill/decode scenario AST.  
**Acceptance:** 10,000 generated structures validate; illegal states cannot be constructed publicly.  
**Do not:** include Mamba, MoE, speculative decoding, batching, or quantization.

### F-04 — Canonical fixture bundle

**Output:** deterministic directory writer/reader with source weights, safetensors, config, tokenizer, scenario, and provenance.  
**Acceptance:** byte-stable round trip and digest verification.  
**Do not:** build ISF.

### F-05 — Mathematical reference kernel

**Output:** inspectable scalar forward pass for one tiny architecture.  
**Acceptance:** hand-authored golden outputs and intermediate points pass.  
**Do not:** optimize.

### F-06 — Independent validator

**Output:** small independent validator for golden fixtures.  
**Acceptance:** agrees with the reference on the golden suite and catches a deliberately broken reference.  
**Do not:** make it authoritative.

### F-07 — Protocol and reference subprocess

**Output:** framed control protocol, blob references, handshake, reference adapter.  
**Acceptance:** protocol execution matches in-process reference execution.  
**Do not:** add HTTP or gRPC.

### F-08 — Isolated runner

**Output:** resource-limited subprocess host and scenario executor.  
**Acceptance:** contains crash, hang, output flood, malformed frame, and partial result.  
**Do not:** inherit credentials or the full parent environment.

### F-09 — Observation ABI and normalizer

**Output:** canonical observation coordinates and normalizer.  
**Acceptance:** reference adapter observations normalize deterministically; raw tensors never reach oracles.  
**Do not:** define unavailable hidden-state hooks as required.

### F-10 — Repeatability, ties, and comparator skeleton

**Output:** self-noise measurement, tie classifier, profile loader, boundary-tested comparators.  
**Acceptance:** jittered mock is classified as noise/nondeterministic; tied cases never reach token-level accusation.  
**Do not:** hard-code unreviewed tolerances.

### First queue review

After F-10, the architect chooses whether to implement Candle first, llama.cpp first, or change the second engine based on integration friction and path visibility. No later engine task is considered committed before this review.

---

## 24. Decision register with provisional defaults

| ID | Decision | Provisional default | Revisit trigger |
|---|---|---|---|
| **D1** | Initial architecture | Dense Llama-like GQA only | Historical recall requires another family |
| **D2** | Initial dtype/backend | fp32 CPU | Clean controls stable and GPU-specific evidence is stronger |
| **D3** | Fixture format | Canonical directory bundle | Real transfer/storage costs justify ISF |
| **D4** | Adapter isolation | Subprocess for all engines | Developer-only fast mode is demonstrably safe/useful |
| **D5** | Protocol | Length-prefixed JSON control + blob refs | Profiling shows transport is the bottleneck |
| **D6** | Normative reference | Scalar mathematical Rust reference | A relation requires finite-precision execution semantics |
| **D7** | Independent check | NumPy/PyTorch validator | Dependency burden or semantic overlap becomes problematic |
| **D8** | Engines | Reference + Candle CPU + llama.cpp CPU | Integration cost or lack of meaningful paths |
| **D9** | Tokenizer | Generated byte-level BPE | Real bug evidence favors another family |
| **D10** | Profile evolution | Published versions immutable | Never; only successor versions change behavior |
| **D11** | Public findings | Human-reviewed only | Never |
| **D12** | Security default | Ambiguous means private security triage | Never |
| **D13** | Reduction | Preserve validity, failure, stock build, and dispatch class | Never; instrumentation may improve how it is measured |
| **D14** | Spec/repo topology | One repo, separately versioned boundaries | External governance/adoption justifies a split |
| **D15** | Campaign framework | Simple deterministic loop first | Campaign scale/feedback needs LibAFL |
| **D16** | Presentation | CLI and artifacts first | Repeated accepted findings justify public surfaces |

---

## 25. Metrics that guide pivots

Measure only metrics that change decisions.

### Reliability

- fixture validity rate;
- adapter completion rate;
- same-engine repeatability envelope;
- negative-control alert rate;
- unresolved alert rate;
- reference/validator disagreement rate.

### Detection quality

- seeded-fault detection rate;
- first-divergence localization accuracy;
- historical-bug recall;
- finding stability under tolerance perturbation;
- dispatch-path coverage.

### Actionability

- reduction ratio;
- reduction time;
- stock-build replay success;
- bisection success when used;
- maintainer acceptance rate;
- time from candidate to report-ready capsule.

### Cost

- fixtures per second;
- adapter startup overhead;
- peak memory;
- artifact-store growth;
- human triage minutes per candidate.

A campaign that increases fixture count but worsens human triage cost is not progress.

---

## 26. Risk register and response strategy

| Risk | Early signal | Response |
|---|---|---|
| Reference is wrong | Multiple engines agree against it | Halt publication; use validator and operator goldens |
| Tolerances hide defects | Findings vanish under small profile changes | Label unstable; recalibrate with injected faults |
| Tolerances create noise | Negative controls alert frequently | Narrow profile; model dispatch/position-specific envelopes |
| Fixtures are unrealistic | Maintainers reject shape/path relevance | Generate from real dispatch constraints and model configs |
| Reducer erases the path | Failure disappears after dimension shrink | Enforce dispatch signature preservation |
| Instrumentation changes behavior | Stock build passes, debug build fails | Mark instrumentation-sensitive; do not report as engine defect |
| Engine versions drift | Replays disagree with original campaign | Pin source, binary digest, compiler, flags, and environment |
| GPU expansion becomes expensive | Queue/cost dominates learning | Run targeted CUDA experiments, not blanket campaigns |
| Security finding leaks | Parser crash or cross-request data exposure | Stop automation; private coordinated disclosure |
| Agent-generated code expands scope | Large unrelated diffs | Reject task; split and reissue with stricter boundary |
| Project becomes dashboard-first | UI work exceeds oracle/reducer work | Freeze presentation until repeated accepted bugs |
| Standardization starts too early | Governance debates exceed usage | Return to implementation and evidence |

---

## 27. Definition of “best”

“The best” does not mean the most features or the largest plan.

For InferSpec, the best means:

- the strongest claim the evidence can honestly support;
- the smallest artifact that reproduces it;
- the clearest explanation of where behavior first diverged;
- the lowest avoidable alert burden;
- the easiest path for a maintainer to verify and fix it;
- an architecture that can expand without forcing expansion;
- the courage to delay impressive surfaces until the core is true.

---

# Part IV — The first gate review template

## 28. Gate review record

At each gate, create `decisions/gate-<name>-review.md`:

```text
Gate:
Date:
Evidence reviewed:

What worked:
What failed:
Unexpected findings:
Reference confidence:
Negative-control alert rate:
Seeded-fault detection rate:
Historical recall, if applicable:
Dispatch-path coverage:
Reduction quality:
Maintainer feedback, if applicable:

Decision: CONTINUE | NARROW | PIVOT | PAUSE | STOP

Scope entering Now:
Scope remaining Next:
Options returned to Later:
Decisions changed:
Risks accepted:
Owner:
```

No phase advances through optimism alone. The gate review is part of the artifact trail.

---

## 29. Immediate start sequence

1. Ratify the quality floor and provisional defaults D1–D16.
2. Execute F-01 through F-04.
3. Freeze the first profile’s exact mathematical semantics before F-05.
4. Build F-05 and F-06 together; do not proceed while they disagree.
5. Execute F-07 through F-10.
6. Hold the first queue review.
7. Choose the first external engine based on lowest integration risk and best path visibility.
8. Complete Gate A before adding MLX, quantization, serving, dashboards, badges, or certification.

---

# Final doctrine

InferSpec is not a promise to build everything in this document.

It is a system for repeatedly choosing the **highest-value next proof** while protecting a permanent scientific core.

The project should be ruthless about removing premature scope and equally ruthless about preserving quality. It should prefer one extraordinary, maintainer-confirmed reproducer over a million noisy tests; one honest `UNVERIFIED` over a cosmetic green badge; and one well-earned expansion over ten speculative subsystems.

> **Aim for the frontier. Commit only to the next proof. Let evidence decide the shape of the system.**
